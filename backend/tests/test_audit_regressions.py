import io
import os
import socket
import time
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import fitz
import pytest
from fastapi.testclient import TestClient
from qdrant_client.models import MatchAny, PointStruct, Range, SparseVector
from sqlalchemy import create_engine, text

import app.db.qdrant as qdrant_db
from app.api import chat as chat_api
from app.api import compare as compare_api
from app.api import papers as papers_api
from app.api import search as search_api
from app.config import Settings, settings
from app.db.qdrant import (
    get_qdrant_client as _real_get_qdrant_client,
    init_qdrant_collection,
    rehydrate_memory_qdrant_from_db,
    upsert_chunks_to_qdrant,
)
from app.db.session import _redact_database_url, enable_sqlite_foreign_keys
from app.main import app
from app.models.chunk import Chunk
from app.models.conversation import Conversation
from app.models.message import Message
from app.models.paper import Paper
from app.schemas.paper import PaperResponse
from app.services.chunker import SemanticChunker
from app.services.embedder import Embedder
from app.services.evaluator import RAGEvaluator
from app.services.gemini_helper import create_interaction_with_fallback
from app.services.generator import Generator
from app.services.pdf_parser import PDFParser
from app.services.reranker import Reranker
from app.services.retriever import HybridRetriever, RetrievalError
from app.services.sample_library import SAMPLE_PAPERS, render_sample_pdf
from app.utils.citation_parser import CitationParser
from tests.test_parser_chunker import create_sample_academic_pdf


def _create_blank_pdf_bytes() -> bytes:
    doc = fitz.open()
    doc.new_page(width=612, height=792)
    data = doc.tobytes()
    doc.close()
    return data


def _create_sample_pdf_bytes(tmp_path: Path, filename: str = "sample.pdf", title: str = "Sample Paper") -> bytes:
    pdf_path = str(tmp_path / filename)
    create_sample_academic_pdf(pdf_path, title=title)
    with open(pdf_path, "rb") as f:
        return f.read()


# ---------------------------------------------------------------------------
# IMP-002: Compare Endpoint Validation & Strict Grounding
# ---------------------------------------------------------------------------


def test_compare_duplicate_paper_ids_returns_400(db_session_local, auth_user, auth_headers):
    p1 = Paper(
        id="cmp-p1",
        owner_id=auth_user["id"],
        title="Paper One",
        authors=["A"],
        file_path="p1.pdf",
        status="ready",
    )
    db_session_local.add(p1)
    db_session_local.commit()

    with TestClient(app) as client:
        res = client.post(
            "/api/v1/compare",
            json={"paper_ids": ["cmp-p1", "cmp-p1"]},
            headers=auth_headers,
        )
        assert res.status_code == 400
        assert "Duplicate" in res.json()["detail"]


def test_compare_missing_paper_id_returns_404(db_session_local, auth_user, auth_headers):
    p1 = Paper(
        id="cmp-valid",
        owner_id=auth_user["id"],
        title="Valid Paper",
        authors=["A"],
        file_path="valid.pdf",
        status="ready",
    )
    db_session_local.add(p1)
    db_session_local.commit()

    with TestClient(app) as client:
        res = client.post(
            "/api/v1/compare",
            json={"paper_ids": ["cmp-valid", "cmp-missing"]},
            headers=auth_headers,
        )
        assert res.status_code == 404
        assert "cmp-missing" in res.json()["detail"]


def test_compare_zero_chunks_no_gemini_key_returns_honest_no_evidence(
    db_session_local, monkeypatch, auth_user, auth_headers
):
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "")
    p1 = Paper(
        id="cmp-empty-1",
        owner_id=auth_user["id"],
        title="Paper Alpha",
        authors=["A"],
        file_path="a.pdf",
        status="no_text",
    )
    p2 = Paper(
        id="cmp-empty-2",
        owner_id=auth_user["id"],
        title="Paper Beta",
        authors=["B"],
        file_path="b.pdf",
        status="no_text",
    )
    db_session_local.add_all([p1, p2])
    db_session_local.commit()

    with TestClient(app) as client:
        res = client.post(
            "/api/v1/compare",
            json={
                "paper_ids": ["cmp-empty-1", "cmp-empty-2"],
                "focus_aspects": ["architecture", "latency"],
            },
            headers=auth_headers,
        )
        assert res.status_code == 200
        data = res.json()
        assert data["focus_aspects"] == ["architecture", "latency"]
        assert data["comparison_mode"] == "provider_unavailable"
        assert len(data["table"]) == 2
        for row in data["table"]:
            assert row["evidence_status"] != "verified"
            assert row["evidence_status"] == "insufficient_evidence"
            for field_name in ("method", "dataset", "metric", "result"):
                assert "Chưa có bằng chứng" in row[field_name]
        assert "> 95%" not in res.text
        assert "PlantVillage" not in res.text


# ---------------------------------------------------------------------------
# IMP-003: Citation Parser & Generator Faithfulness
# ---------------------------------------------------------------------------


def test_citation_parser_no_citations_returns_empty():
    chunks = [
        {
            "id": "c1",
            "paper_id": "p1",
            "paper_title": "Deep Learning for Apple Disease",
            "section": "Introduction",
            "page_start": 1,
            "page_end": 1,
            "text": "Apple leaf disease dataset overview.",
        },
        {
            "id": "c2",
            "paper_id": "p2",
            "paper_title": "Deep Learning for Rice Disease",
            "section": "Results",
            "page_start": 9,
            "page_end": 9,
            "text": "Rice disease accuracy reached 94%.",
        },
    ]
    plain_answer = "The models performed well on leaf disease datasets."
    detailed = CitationParser.extract_citations_detailed(plain_answer, chunks)
    assert detailed["verified_citations"] == []
    assert detailed["unresolved_citations"] == []
    assert CitationParser.extract_citations(plain_answer, chunks) == []


def test_citation_parser_disambiguates_similar_titles_strictly():
    chunks = [
        {
            "id": "c-apple",
            "paper_id": "p-apple",
            "paper_title": "Deep Learning for Apple Disease",
            "section": "Introduction",
            "page_start": 1,
            "page_end": 2,
            "text": "Apple orchard imaging study.",
        },
        {
            "id": "c-rice",
            "paper_id": "p-rice",
            "paper_title": "Deep Learning for Rice Disease",
            "section": "Results",
            "page_start": 9,
            "page_end": 10,
            "text": "Rice leaf blight classification results.",
        },
    ]
    answer = "Rice blight detection achieved strong accuracy [Deep Learning for Rice Disease, Results, Page 9]."
    detailed = CitationParser.extract_citations_detailed(answer, chunks)

    assert detailed["unresolved_citations"] == []
    assert len(detailed["verified_citations"]) == 1
    cit = detailed["verified_citations"][0]
    assert cit["paper_id"] == "p-rice"
    assert cit["chunk_id"] == "c-rice"
    assert cit["page"] == 9
    assert cit["verified"] is True


def test_citation_parser_wrong_page_is_unresolved():
    chunks = [
        {
            "id": "c-rice",
            "paper_id": "p-rice",
            "paper_title": "Deep Learning for Rice Disease",
            "section": "Results",
            "page_start": 9,
            "page_end": 10,
            "text": "Rice leaf blight classification results.",
        }
    ]
    answer = "Rice blight detection achieved strong accuracy [Deep Learning for Rice Disease, Results, Page 99]."
    detailed = CitationParser.extract_citations_detailed(answer, chunks)

    assert detailed["verified_citations"] == []
    assert detailed["unresolved_citations"] == ["Deep Learning for Rice Disease, Results, Page 99"]


def test_generator_honest_faithfulness_and_retrieved_sources_separation():
    chunks = [
        {
            "id": "c-1",
            "paper_id": "p-1",
            "paper_title": "Deep Learning for Rice Disease",
            "section": "Results",
            "page_start": 9,
            "page_end": 9,
            "text": "DenseNet-121 achieved 96% accuracy on rice leaf images.",
            "rerank_score": 0.91,
        },
        {
            "id": "c-2",
            "paper_id": "p-2",
            "paper_title": "Deep Learning for Apple Disease",
            "section": "Introduction",
            "page_start": 1,
            "page_end": 1,
            "text": "Apple scab affects orchard yields.",
            "rerank_score": 0.42,
        },
    ]

    # 1. Extractive fallback (no Gemini key)
    gen_fallback = Generator()
    res_fb = gen_fallback.generate_answer("What is the rice accuracy?", chunks)
    assert res_fb["generation_mode"] == "extractive_fallback"
    assert res_fb["faithfulness"] == "Extractive Fallback"
    assert res_fb["faithfulness"] != "High"
    assert len(res_fb["retrieved_sources"]) == 2
    assert all(src["verified"] is False for src in res_fb["retrieved_sources"])
    assert len(res_fb["citations"]) >= 1
    assert all(cit["verified"] is True for cit in res_fb["citations"])

    # 2. Gemini Interactions API returns uncited answer -> Unverified
    gen_mock = Generator()
    assert gen_mock.model_name == "gemini-3.8-flash"
    mock_client = MagicMock()
    mock_client.interactions.create.return_value = SimpleNamespace(
        output_text="DenseNet-121 achieved 96% accuracy."
    )
    gen_mock._client = mock_client
    res_unverified = gen_mock.generate_answer("What is the rice accuracy?", chunks)
    assert res_unverified["generation_mode"] == "gemini"
    assert res_unverified["faithfulness"] == "Unverified"
    assert res_unverified["citations"] == []
    assert len(res_unverified["retrieved_sources"]) == 2
    call_kwargs = mock_client.interactions.create.call_args.kwargs
    assert call_kwargs["model"] == "gemini-3.8-flash"
    assert call_kwargs["store"] is False
    assert "temperature" not in call_kwargs

    # 3. Gemini Interactions API returns abstention -> Abstained
    mock_client.interactions.create.return_value = SimpleNamespace(
        output_text="Dựa trên các tài liệu hiện có, tôi không tìm thấy thông tin về câu hỏi này."
    )
    res_abstained = gen_mock.generate_answer("Unrelated question?", chunks)
    assert res_abstained["faithfulness"] == "Abstained"
    assert res_abstained["citations"] == []

    # 4. Gemini Interactions API returns properly cited answer -> Grounded
    mock_client.interactions.create.return_value = SimpleNamespace(
        output_text="DenseNet-121 đạt 96% [Deep Learning for Rice Disease, Results, Page 9]."
    )
    res_grounded = gen_mock.generate_answer("What is the rice accuracy?", chunks)
    assert res_grounded["faithfulness"] == "Grounded"
    assert len(res_grounded["citations"]) == 1
    assert res_grounded["citations"][0]["paper_id"] == "p-1"


# ---------------------------------------------------------------------------
# IMP-004: Ingestion, Deletion & SQLite FK Enforcement
# ---------------------------------------------------------------------------


def test_sqlite_foreign_keys_cascade_on_sql_delete(db_session_local, auth_user):
    fk_status = db_session_local.execute(text("PRAGMA foreign_keys")).scalar()
    assert fk_status == 1

    paper = Paper(
        id="fk-paper-1",
        owner_id=auth_user["id"],
        title="FK Paper",
        authors=[],
        file_path="fk.pdf",
        status="ready",
    )
    chunk = Chunk(
        id="fk-chunk-1",
        paper_id="fk-paper-1",
        chunk_index=0,
        section="Intro",
        page_start=1,
        page_end=1,
        text="Sample text",
        token_count=2,
        qdrant_id="fk-chunk-1",
    )
    conv = Conversation(id="fk-conv-1", owner_id=auth_user["id"], title="FK Conv")
    msg = Message(id="fk-msg-1", conversation_id="fk-conv-1", role="user", content="Hello")
    db_session_local.add_all([paper, chunk, conv, msg])
    db_session_local.commit()

    # Raw SQL DELETE tests SQLite ON DELETE CASCADE directly (bypassing Python ORM cascade)
    db_session_local.execute(text("DELETE FROM papers WHERE id = :id"), {"id": "fk-paper-1"})
    db_session_local.execute(text("DELETE FROM conversations WHERE id = :id"), {"id": "fk-conv-1"})
    db_session_local.commit()

    assert db_session_local.query(Chunk).filter(Chunk.paper_id == "fk-paper-1").count() == 0
    assert db_session_local.query(Message).filter(Message.conversation_id == "fk-conv-1").count() == 0


def test_upload_oversize_returns_413(monkeypatch, auth_headers):
    monkeypatch.setattr(settings, "MAX_UPLOAD_SIZE_MB", 1)
    oversized_bytes = b"%PDF-1.4\n" + (b"A" * (1024 * 1024 + 128))

    with TestClient(app) as client:
        res = client.post(
            "/api/v1/papers/upload",
            files={"file": ("big.pdf", io.BytesIO(oversized_bytes), "application/pdf")},
            headers=auth_headers,
        )
        assert res.status_code == 413


def test_upload_non_pdf_magic_bytes_returns_400(auth_headers):
    with TestClient(app) as client:
        res = client.post(
            "/api/v1/papers/upload",
            files={"file": ("fake.pdf", io.BytesIO(b"NOT_A_PDF_MAGIC_HEADER"), "application/pdf")},
            headers=auth_headers,
        )
        assert res.status_code == 400
        assert "Invalid PDF file header" in res.json()["detail"]


def test_upload_parse_failure_cleans_up_file_and_returns_422(monkeypatch, auth_headers):
    def _boom(_path: str):
        raise RuntimeError("Simulated parse failure")

    monkeypatch.setattr(papers_api.parser, "parse", _boom)

    with TestClient(app) as client:
        res = client.post(
            "/api/v1/papers/upload",
            files={"file": ("broken.pdf", io.BytesIO(b"%PDF-1.4\ncorrupted"), "application/pdf")},
            headers=auth_headers,
        )
        assert res.status_code == 422
        assert list(Path(settings.UPLOAD_DIR).iterdir()) == []


def test_upload_empty_no_text_pdf_marks_no_text(auth_headers):
    blank_pdf = _create_blank_pdf_bytes()
    with TestClient(app) as client:
        res = client.post(
            "/api/v1/papers/upload",
            files={"file": ("blank.pdf", io.BytesIO(blank_pdf), "application/pdf")},
            headers=auth_headers,
        )
        assert res.status_code == 200
        data = res.json()
        assert data["status"] == "no_text"
        chunks = client.get(f"/api/v1/papers/{data['id']}/chunks", headers=auth_headers).json()
        assert chunks == []


def test_upload_qdrant_failure_marks_failed_and_recovers(
    tmp_path, monkeypatch, db_session_local, auth_headers
):
    pdf_bytes_1 = _create_sample_pdf_bytes(tmp_path, "recover1.pdf", title="Recovery Paper One")
    pdf_bytes_2 = _create_sample_pdf_bytes(tmp_path, "recover2.pdf", title="Recovery Paper Two")

    original_upsert = papers_api.upsert_chunks_to_qdrant

    def _failing_upsert(*args, **kwargs):
        raise RuntimeError("Simulated Qdrant outage")

    with TestClient(app) as client:
        # 1. Fail upload -> 502 and status == "failed" -> recover via /reindex
        monkeypatch.setattr(papers_api, "upsert_chunks_to_qdrant", _failing_upsert)
        res_fail_1 = client.post(
            "/api/v1/papers/upload",
            files={"file": ("recover1.pdf", io.BytesIO(pdf_bytes_1), "application/pdf")},
            headers=auth_headers,
        )
        assert res_fail_1.status_code == 502

        failed_paper_1 = db_session_local.query(Paper).filter(Paper.title.contains("Recovery Paper One")).first()
        assert failed_paper_1 is not None
        assert failed_paper_1.status == "failed"

        monkeypatch.setattr(papers_api, "upsert_chunks_to_qdrant", original_upsert)
        res_reindex = client.post(f"/api/v1/papers/{failed_paper_1.id}/reindex", headers=auth_headers)
        assert res_reindex.status_code == 200
        assert res_reindex.json()["status"] == "ready"

        # 2. Fail upload -> recover via re-uploading same file hash
        monkeypatch.setattr(papers_api, "upsert_chunks_to_qdrant", _failing_upsert)
        res_fail_2 = client.post(
            "/api/v1/papers/upload",
            files={"file": ("recover2.pdf", io.BytesIO(pdf_bytes_2), "application/pdf")},
            headers=auth_headers,
        )
        assert res_fail_2.status_code == 502

        failed_paper_2 = db_session_local.query(Paper).filter(Paper.title.contains("Recovery Paper Two")).first()
        assert failed_paper_2 is not None
        assert failed_paper_2.status == "failed"

        monkeypatch.setattr(papers_api, "upsert_chunks_to_qdrant", original_upsert)
        res_reupload = client.post(
            "/api/v1/papers/upload",
            files={"file": ("recover2.pdf", io.BytesIO(pdf_bytes_2), "application/pdf")},
            headers=auth_headers,
        )
        assert res_reupload.status_code == 200
        recovered_data = res_reupload.json()
        assert recovered_data["id"] == failed_paper_2.id
        assert recovered_data["status"] == "ready"


def test_delete_paper_qdrant_failure_returns_502_and_preserves_sql_paper(
    tmp_path, monkeypatch, auth_headers
):
    pdf_bytes = _create_sample_pdf_bytes(tmp_path, "nodelete.pdf", title="Protected Delete Paper")

    with TestClient(app) as client:
        res_up = client.post(
            "/api/v1/papers/upload",
            files={"file": ("nodelete.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
            headers=auth_headers,
        )
        assert res_up.status_code == 200
        paper_id = res_up.json()["id"]

        def _fail_delete(*args, **kwargs):
            raise RuntimeError("Qdrant delete failed")

        monkeypatch.setattr(papers_api, "delete_paper_vectors", _fail_delete)
        res_del = client.delete(f"/api/v1/papers/{paper_id}", headers=auth_headers)
        assert res_del.status_code == 502

        res_get = client.get(f"/api/v1/papers/{paper_id}", headers=auth_headers)
        assert res_get.status_code == 200
        assert res_get.json()["id"] == paper_id


def test_paper_response_excludes_file_path(tmp_path, auth_headers):
    assert "file_path" not in PaperResponse.model_fields
    pdf_bytes = _create_sample_pdf_bytes(tmp_path, "privacy.pdf", title="No Path Leak Paper")

    with TestClient(app) as client:
        up = client.post(
            "/api/v1/papers/upload",
            files={"file": ("privacy.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
            headers=auth_headers,
        )
        assert up.status_code == 200
        up_json = up.json()
        assert "file_path" not in up_json

        get_res = client.get(f"/api/v1/papers/{up_json['id']}", headers=auth_headers)
        assert get_res.status_code == 200
        assert "file_path" not in get_res.json()


# ---------------------------------------------------------------------------
# IMP-006: Security Hygiene & Readiness Probes
# ---------------------------------------------------------------------------


def test_dsn_credential_redaction_and_cors_defaults():
    redacted = _redact_database_url("postgresql://admin:super_secret_pw@db.example.com:5432/research_db")
    assert "super_secret_pw" not in redacted
    assert "admin" in redacted
    assert "db.example.com" in redacted

    malformed_redacted = _redact_database_url("postgresql://user:s3cr3t_pass@host:5432/db[bad")
    assert "s3cr3t_pass" not in malformed_redacted

    default_settings = Settings()
    assert "*" not in default_settings.CORS_ORIGINS


def test_health_and_ready_endpoints_report_status_and_503_on_failure(monkeypatch):
    with TestClient(app) as client:
        # Healthy / Degraded fallback state in dev/test
        health_ok = client.get("/health")
        assert health_ok.status_code == 200
        h_data = health_ok.json()
        assert h_data["database"]["ok"] is True
        assert h_data["qdrant"]["ok"] is True

        ready_ok = client.get("/ready")
        assert ready_ok.status_code == 200
        assert ready_ok.json()["status"] == "ready"

        # DB failure -> /health unhealthy, /ready 503
        monkeypatch.setattr(
            "app.main.check_db_health",
            lambda: {"ok": False, "backend": "sqlite_fallback", "is_fallback": True, "error": "db down"},
        )
        assert client.get("/health").json()["status"] == "unhealthy"
        ready_db_fail = client.get("/ready")
        assert ready_db_fail.status_code == 503
        assert ready_db_fail.json()["status"] == "not_ready"

    # Qdrant failure -> /ready 503
    with TestClient(app) as client:
        monkeypatch.setattr(
            "app.main.check_qdrant_health",
            lambda: {"ok": False, "backend": "memory_fallback", "is_fallback": True, "error": "qdrant down"},
        )
        ready_q_fail = client.get("/ready")
        assert ready_q_fail.status_code == 503
        assert ready_q_fail.json()["status"] == "not_ready"

    # Disallowed fallback -> /ready 503 even if in-memory stores are ok
    with TestClient(app) as client:
        monkeypatch.setattr(settings, "ALLOW_LOCAL_FALLBACK", False)
        ready_fallback_disallowed = client.get("/ready")
        assert ready_fallback_disallowed.status_code == 503
        assert ready_fallback_disallowed.json()["local_fallback_active"] is True


# ---------------------------------------------------------------------------
# IMP-008: Reranker & RAGEvaluator
# ---------------------------------------------------------------------------


def test_reranker_calls_model_with_small_pool_and_handles_exception(monkeypatch):
    reranker = Reranker()
    candidates = [
        {"id": "c1", "text": "Low relevance candidate"},
        {"id": "c2", "text": "High relevance candidate"},
    ]

    mock_model = MagicMock()
    mock_model.predict.return_value = [0.15, 0.92]
    monkeypatch.setattr(reranker, "_model", mock_model)

    ranked = reranker.rerank(query="relevant query", candidates=candidates, top_k=5)
    mock_model.predict.assert_called_once()
    assert len(ranked) == 2
    assert ranked[0]["id"] == "c2"
    assert ranked[0]["rerank_applied"] is True
    assert ranked[1]["rerank_applied"] is True
    assert ranked[0]["rerank_score"] == pytest.approx(0.92)

    failing_model = MagicMock()
    failing_model.predict.side_effect = RuntimeError("CrossEncoder OOM")
    monkeypatch.setattr(reranker, "_model", failing_model)

    fallback = reranker.rerank(query="relevant query", candidates=candidates, top_k=5)
    assert [c["id"] for c in fallback] == ["c1", "c2"]
    assert all(c["rerank_applied"] is False for c in fallback)


def test_rag_evaluator_hit_rate_and_empty_ground_truth():
    assert RAGEvaluator.hit_rate_at_k(["doc-1", "doc-2"], ["doc-9", "doc-2", "doc-8"], k=3) == 1.0
    assert RAGEvaluator.hit_rate_at_k(["doc-1"], ["doc-9", "doc-8", "doc-7"], k=3) == 0.0
    assert RAGEvaluator.hit_rate_at_k([], ["doc-1"], k=3) == 0.0
    assert RAGEvaluator.recall_at_k([], ["doc-1", "doc-2"], k=5) == 0.0
    assert RAGEvaluator.abstention_accuracy(True, True) == 1.0
    assert RAGEvaluator.abstention_accuracy(True, False) == 0.0


# ---------------------------------------------------------------------------
# IMP-009 / IMP-010: Chunker Bounds, Chat History Window, Filters, RetrievalError
# ---------------------------------------------------------------------------


def test_chunker_enforces_max_word_size_on_long_single_sentence():
    long_sentence = " ".join(f"token{i}" for i in range(1100))
    chunker = SemanticChunker(target_word_size=400, overlap_word_size=50)
    parsed = {
        "title": "Long Sentence Paper",
        "authors": ["Tester"],
        "year": 2024,
        "sections": [
            {
                "section_title": "Body",
                "page_start": 1,
                "page_end": 2,
                "content": long_sentence,
            }
        ],
    }

    chunks = chunker.chunk_paper(parsed, paper_id="long-sent-1")
    assert len(chunks) >= 3
    assert all(len(c["text"].split()) <= 400 for c in chunks)


def test_chat_passes_latest_6_messages_to_generator(db_session_local, monkeypatch, auth_user, auth_headers):
    conv = Conversation(id="hist-conv-1", owner_id=auth_user["id"], title="History Order Check")
    db_session_local.add(conv)
    base_time = datetime(2026, 1, 1, 12, 0, 0, tzinfo=timezone.utc)
    for i in range(1, 9):
        db_session_local.add(
            Message(
                id=f"hist-msg-{i}",
                conversation_id=conv.id,
                role="user" if i % 2 == 1 else "assistant",
                content=f"msg-{i}",
                created_at=base_time + timedelta(seconds=i),
            )
        )
    db_session_local.commit()

    captured = {}

    def _spy_generate_answer(query, retrieved_chunks, conversation_history=None):
        captured["history"] = conversation_history
        return {
            "answer": "Spy answer",
            "citations": [],
            "retrieved_sources": [],
            "unresolved_citations": [],
            "faithfulness": "Not Applicable",
            "generation_mode": "no_context",
        }

    monkeypatch.setattr(chat_api.retriever, "retrieve", lambda **kwargs: [])
    monkeypatch.setattr(chat_api.generator, "generate_answer", _spy_generate_answer)

    with TestClient(app) as client:
        res = client.post(
            "/api/v1/chat",
            json={"conversation_id": "hist-conv-1", "query": "Latest question"},
            headers=auth_headers,
        )
        assert res.status_code == 200

    assert [m["content"] for m in captured["history"]] == [
        "msg-3",
        "msg-4",
        "msg-5",
        "msg-6",
        "msg-7",
        "msg-8",
    ]


def test_hybrid_retriever_build_filter_supports_all_criteria():
    retriever = HybridRetriever()
    q_filter = retriever.build_filter(
        {
            "paper_ids": ["p1", "p2"],
            "year_min": 2018,
            "year_max": 2024,
            "fields": ["CV", "NLP"],
            "authors": ["Alice", "Bob"],
        }
    )
    assert q_filter is not None
    assert len(q_filter.must) == 4

    by_key = {cond.key: cond for cond in q_filter.must}
    assert isinstance(by_key["paper_id"].match, MatchAny)
    assert by_key["paper_id"].match.any == ["p1", "p2"]
    assert isinstance(by_key["year"].range, Range)
    assert by_key["year"].range.gte == 2018
    assert by_key["year"].range.lte == 2024
    assert isinstance(by_key["field"].match, MatchAny)
    assert by_key["field"].match.any == ["CV", "NLP"]
    assert isinstance(by_key["authors"].match, MatchAny)
    assert by_key["authors"].match.any == ["Alice", "Bob"]

    # Also verify end-to-end filtering in isolated Qdrant
    init_qdrant_collection(retriever.client)
    embedder = Embedder()
    chunks = [
        {
            "id": "f1111111-1111-1111-1111-111111111111",
            "paper_id": "p1",
            "paper_title": "Paper One",
            "authors": ["Alice"],
            "year": 2021,
            "field": "CV",
            "section": "Method",
            "page_start": 1,
            "page_end": 1,
            "text": "Convolutional neural networks for leaf disease detection.",
            "token_count": 8,
        },
        {
            "id": "f2222222-2222-2222-2222-222222222222",
            "paper_id": "p2",
            "paper_title": "Paper Two",
            "authors": ["Charlie"],
            "year": 2015,
            "field": "Bio",
            "section": "Method",
            "page_start": 1,
            "page_end": 1,
            "text": "Convolutional neural networks for leaf disease detection.",
            "token_count": 8,
        },
    ]
    embs = embedder.embed_texts([c["text"] for c in chunks])
    upsert_chunks_to_qdrant(chunks, embs, client=retriever.client)

    results = retriever.retrieve(
        query="leaf disease detection",
        filters={"fields": ["CV"], "authors": ["Alice"], "year_min": 2020},
        limit=5,
        apply_rerank=False,
    )
    assert len(results) == 1
    assert results[0]["paper_id"] == "p1"


def test_retrieval_error_returns_503_on_search_and_chat(monkeypatch, auth_headers):
    def _fail_query_points(*args, **kwargs):
        raise RuntimeError("Qdrant connection refused")

    retriever = HybridRetriever()
    monkeypatch.setattr(retriever.client, "query_points", _fail_query_points)

    with pytest.raises(RetrievalError):
        retriever.retrieve("test query", apply_rerank=False)

    monkeypatch.setattr(search_api.retriever.client, "query_points", _fail_query_points)
    monkeypatch.setattr(chat_api.retriever.client, "query_points", _fail_query_points)

    with TestClient(app) as client:
        res_search = client.post(
            "/api/v1/search",
            json={"query": "ResNet", "use_multi_query": False},
            headers=auth_headers,
        )
        assert res_search.status_code == 503

        res_multi = client.post(
            "/api/v1/search",
            json={"query": "ResNet architectures", "use_multi_query": True},
            headers=auth_headers,
        )
        assert res_multi.status_code == 503

        res_chat = client.post(
            "/api/v1/chat",
            json={"query": "ResNet"},
            headers=auth_headers,
        )
        assert res_chat.status_code == 503


def test_citation_parser_same_section_multi_chunk_resolves_and_cross_paper_tie_stays_unresolved():
    same_section_chunks = [
        {
            "id": "chunk-0",
            "paper_id": "p-method",
            "paper_title": "Attention Is All You Need",
            "section": "2. Methodology",
            "page_start": 3,
            "page_end": 4,
            "text": "First half of the 650-word methodology section.",
            "rerank_score": 0.94,
        },
        {
            "id": "chunk-1",
            "paper_id": "p-method",
            "paper_title": "Attention Is All You Need",
            "section": "2. Methodology",
            "page_start": 3,
            "page_end": 4,
            "text": "Second half of the 650-word methodology section.",
            "rerank_score": 0.88,
        },
    ]
    answer = "Multi-head attention projects queries and keys [Attention Is All You Need, 2. Methodology, Page 3]."
    detailed = CitationParser.extract_citations_detailed(answer, same_section_chunks)
    assert detailed["unresolved_citations"] == []
    assert len(detailed["verified_citations"]) == 1
    assert detailed["verified_citations"][0]["chunk_id"] == "chunk-0"
    assert detailed["verified_citations"][0]["paper_id"] == "p-method"

    cross_paper_tie_chunks = [
        {
            "id": "tie-a",
            "paper_id": "p-a",
            "paper_title": "Shared Survey Paper",
            "section": "Results",
            "page_start": 4,
            "page_end": 4,
            "text": "Paper A results.",
        },
        {
            "id": "tie-b",
            "paper_id": "p-b",
            "paper_title": "Shared Survey Paper",
            "section": "Results",
            "page_start": 4,
            "page_end": 4,
            "text": "Paper B results.",
        },
    ]
    tie_answer = "Ambiguous claim [Shared Survey Paper, Results, Page 4]."
    tie_detailed = CitationParser.extract_citations_detailed(tie_answer, cross_paper_tie_chunks)
    assert tie_detailed["verified_citations"] == []
    assert tie_detailed["unresolved_citations"] == ["Shared Survey Paper, Results, Page 4"]


def test_stopword_and_punctuation_query_qdrant_outage_raises_retrieval_error_and_503(
    monkeypatch, auth_headers
):
    def _fail_query_points(*args, **kwargs):
        raise RuntimeError("Qdrant connection refused")

    retriever = HybridRetriever()
    monkeypatch.setattr(retriever.client, "query_points", _fail_query_points)
    monkeypatch.setattr(search_api.retriever.client, "query_points", _fail_query_points)

    for edge_query in ("the of and", "???"):
        embedded = retriever.embedder.embed_query(edge_query)
        assert embedded["sparse"]["indices"] == []

        with pytest.raises(RetrievalError):
            retriever.retrieve(edge_query, apply_rerank=False)

        with TestClient(app) as client:
            res = client.post(
                "/api/v1/search",
                json={"query": edge_query, "use_multi_query": False},
                headers=auth_headers,
            )
            assert res.status_code == 503


def test_chat_on_fresh_empty_workspace_returns_200_not_503(monkeypatch, auth_headers):
    """A brand-new user with 0 papers on a fresh in-memory Qdrant must receive 200, not 503."""
    from qdrant_client import QdrantClient
    import app.db.qdrant as qdrant_db

    fresh_client = QdrantClient(location=":memory:")
    monkeypatch.setattr(qdrant_db, "_qdrant_client_instance", fresh_client)
    monkeypatch.setattr(chat_api.retriever, "client", fresh_client)

    with TestClient(app) as client:
        res = client.post(
            "/api/v1/chat",
            json={"query": "ban co the lam gi"},
            headers=auth_headers,
        )
        assert res.status_code == 200
        body = res.json()
        assert body["citations"] == []
        assert body["metadata"]["faithfulness"] == "Not Applicable"


# ---------------------------------------------------------------------------
# Audit Follow-up Regressions: PDFParser, Chat 503, Compare, WAL, Rehydrate, TCP Probe
# ---------------------------------------------------------------------------


def test_pdf_parser_detects_experimental_results_and_no_duplicate_abstract(tmp_path):
    pdf_path = tmp_path / "sample0.pdf"
    render_sample_pdf(SAMPLE_PAPERS[0], str(pdf_path))

    parsed = PDFParser().parse(str(pdf_path))
    sections = parsed["sections"]
    titles = [s["section_title"] for s in sections]
    lower_titles = [t.strip().lower() for t in titles]

    abstract_count = sum(1 for t in lower_titles if t == "abstract")
    assert abstract_count == 1

    exp_sections = [s for s in sections if "experimental results" in s["section_title"].lower()]
    assert len(exp_sections) == 1

    method_sections = [s for s in sections if "methodology" in s["section_title"].lower()]
    assert len(method_sections) == 1
    assert "Experimental Results" not in method_sections[0]["content"]
    assert exp_sections[0]["section_title"] != method_sections[0]["section_title"]
    assert "PlantVillage" in exp_sections[0]["content"]
    assert "95.8%" in exp_sections[0]["content"]


def test_chat_503_does_not_create_orphan_empty_conversation(monkeypatch, auth_headers):
    def _fail_retrieve(**kwargs):
        raise RetrievalError("Simulated Qdrant outage")

    monkeypatch.setattr(chat_api.retriever, "retrieve", _fail_retrieve)

    with TestClient(app) as client:
        res_chat = client.post(
            "/api/v1/chat",
            json={"query": "Explain ResNet-50-SE accuracy on PlantDoc"},
            headers=auth_headers,
        )
        assert res_chat.status_code == 503

        res_convs = client.get("/api/v1/conversations", headers=auth_headers)
        assert res_convs.status_code == 200
        assert res_convs.json() == []


def test_compare_vietnamese_trang_citation_and_max_paper_limit(auth_headers):
    chunk = Chunk(
        id="cmp-vn-chunk-1",
        paper_id="cmp-vn-paper-1",
        chunk_index=0,
        section="Results",
        page_start=2,
        page_end=2,
        text="ResNet-50-SE achieved 95.8% accuracy.",
        token_count=6,
        qdrant_id="cmp-vn-chunk-1",
    )
    verified = compare_api._validate_citations(
        [
            "[Deep Residual Learning, Results, Trang 2]",
            "[Deep Residual Learning, Results, Trang 99]",
        ],
        [chunk],
    )
    assert verified == ["[Deep Residual Learning, Results, Trang 2]"]

    with TestClient(app) as client:
        res = client.post(
            "/api/v1/compare",
            json={"paper_ids": [f"paper-{i}" for i in range(11)]},
            headers=auth_headers,
        )
        assert res.status_code == 422


def test_sqlite_file_engine_enables_wal_and_busy_timeout(tmp_path):
    db_path = tmp_path / "wal_test.db"
    file_engine = create_engine(
        f"sqlite:///{db_path}",
        connect_args={"check_same_thread": False},
    )
    enable_sqlite_foreign_keys(file_engine)

    try:
        with file_engine.connect() as conn:
            fk = conn.execute(text("PRAGMA foreign_keys")).scalar()
            journal_mode = str(conn.execute(text("PRAGMA journal_mode")).scalar()).lower()
            busy_timeout = int(conn.execute(text("PRAGMA busy_timeout")).scalar())

        assert fk == 1
        assert journal_mode == "wal"
        assert busy_timeout >= 30000
    finally:
        file_engine.dispose()


def test_qdrant_rehydrate_restores_missing_chunks_even_when_collection_nonempty(
    monkeypatch, db_session_local, auth_user
):
    client = qdrant_db.get_qdrant_client()
    init_qdrant_collection(client, collection_name=settings.QDRANT_COLLECTION_NAME)

    unrelated_id = str(uuid.uuid4())
    client.upsert(
        collection_name=settings.QDRANT_COLLECTION_NAME,
        points=[
            PointStruct(
                id=unrelated_id,
                vector={
                    "dense": [0.01] * settings.DENSE_EMBEDDING_DIM,
                    "sparse": SparseVector(indices=[1], values=[1.0]),
                },
                payload={"paper_id": "unrelated-paper", "text": "unrelated"},
            )
        ],
    )

    paper = Paper(
        id="rehydrate-paper-1",
        owner_id=auth_user["id"],
        title="Rehydrate Test Paper",
        authors=["Author A"],
        file_path="rehydrate.pdf",
        status="ready",
    )
    missing_chunk_id = str(uuid.uuid4())
    chunk = Chunk(
        id=missing_chunk_id,
        paper_id=paper.id,
        chunk_index=0,
        section="Methodology",
        page_start=1,
        page_end=1,
        text="Missing chunk content to restore into Qdrant.",
        token_count=7,
        qdrant_id=missing_chunk_id,
    )
    db_session_local.add_all([paper, chunk])
    db_session_local.commit()

    class _StubEmbedder:
        def embed_texts(self, texts):
            return [
                {
                    "dense": [0.02] * settings.DENSE_EMBEDDING_DIM,
                    "sparse": {"indices": [2], "values": [1.0]},
                }
                for _ in texts
            ]

    monkeypatch.setattr("app.services.embedder.Embedder", _StubEmbedder)

    restored = rehydrate_memory_qdrant_from_db()
    assert restored == 1

    retrieved = client.retrieve(
        collection_name=settings.QDRANT_COLLECTION_NAME,
        ids=[unrelated_id, missing_chunk_id],
        with_payload=True,
        with_vectors=False,
    )
    retrieved_ids = {str(r.id) for r in retrieved}
    assert unrelated_id in retrieved_ids
    assert missing_chunk_id in retrieved_ids


def test_qdrant_fast_tcp_precheck_fails_fast(monkeypatch):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        unused_port = sock.getsockname()[1]

    monkeypatch.setattr(settings, "QDRANT_HOST", "127.0.0.1")
    monkeypatch.setattr(settings, "QDRANT_PORT", unused_port)
    monkeypatch.setattr(settings, "ALLOW_LOCAL_FALLBACK", True)
    monkeypatch.setattr(qdrant_db, "_qdrant_client_instance", None)
    monkeypatch.setattr(qdrant_db, "_qdrant_is_fallback", False)

    t0 = time.perf_counter()
    fallback_client = _real_get_qdrant_client()
    elapsed = time.perf_counter() - t0

    try:
        assert elapsed < 2.0
        assert qdrant_db.is_qdrant_fallback() is True
        assert fallback_client is not None
    finally:
        try:
            fallback_client.close()
        except Exception:
            pass


def test_gemini_helper_failover_on_503_and_no_failover_on_400(monkeypatch, auth_headers):
    # 1. Transient 503 on primary model fails over to gemini-3.5-flash-lite
    failover_client = MagicMock()
    failover_client.interactions.create.side_effect = [
        RuntimeError("503 Service Unavailable: high demand"),
        SimpleNamespace(output_text="ResNet-50 đạt 95.8% [ResNet Paper, Results, Page 2]."),
    ]
    interaction, model_used = create_interaction_with_fallback(
        failover_client,
        primary_model="gemini-3.8-flash",
        fallback_model="gemini-3.5-flash-lite",
        input="test",
    )
    assert model_used == "gemini-3.5-flash-lite"
    assert "95.8%" in interaction.output_text
    assert failover_client.interactions.create.call_count == 2
    assert failover_client.interactions.create.call_args_list[0].kwargs["model"] == "gemini-3.8-flash"
    assert failover_client.interactions.create.call_args_list[1].kwargs["model"] == "gemini-3.5-flash-lite"

    # 2. Non-transient 400 / ValueError raises immediately without failover
    bad_req_client = MagicMock()
    bad_req_client.interactions.create.side_effect = ValueError("400 Invalid argument")
    with pytest.raises(ValueError, match="400 Invalid argument"):
        create_interaction_with_fallback(
            bad_req_client,
            primary_model="gemini-3.8-flash",
            fallback_model="gemini-3.5-flash-lite",
            input="test",
        )
    assert bad_req_client.interactions.create.call_count == 1

    # 3. POST /api/v1/chat exposes metadata["model_used"]
    sample_chunks = [
        {
            "id": "c-chat-1",
            "paper_id": "p-chat-1",
            "paper_title": "ResNet Paper",
            "section": "Results",
            "page_start": 2,
            "page_end": 2,
            "text": "ResNet-50 achieved 95.8% accuracy on PlantVillage.",
            "rerank_score": 0.95,
        }
    ]
    chat_client = MagicMock()
    chat_client.interactions.create.side_effect = [
        RuntimeError("503 Service Unavailable"),
        SimpleNamespace(output_text="ResNet-50 achieved 95.8% [ResNet Paper, Results, Page 2]."),
    ]
    monkeypatch.setattr(chat_api.retriever, "retrieve", lambda **kwargs: sample_chunks)
    monkeypatch.setattr(chat_api.generator, "_client", chat_client)

    with TestClient(app) as client:
        res = client.post(
            "/api/v1/chat",
            json={"query": "What accuracy did ResNet-50 achieve?"},
            headers=auth_headers,
        )
        assert res.status_code == 200
        body = res.json()
        assert body["metadata"]["generation_mode"] == "gemini"
        assert body["metadata"]["model_used"] == "gemini-3.5-flash-lite"
