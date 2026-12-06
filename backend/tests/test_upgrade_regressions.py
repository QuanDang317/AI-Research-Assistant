import importlib.util
import io
import os
import subprocess
import sys
import tempfile
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from starlette.requests import Request

import fitz
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient

import app.db.qdrant as qdrant_db
import app.db.session as db_session
from app.api import papers as papers_api
from app.config import normalize_database_url, settings
from app.core import rate_limit as rate_limit_mod
from app.core.rate_limit import RateLimiter, extract_client_ip
from app.db.qdrant import get_collection_vector_info, init_qdrant_collection, upsert_chunks_to_qdrant
from app.main import app
from app.models.chunk import Chunk
from app.models.paper import Paper
from app.services.embedder import Embedder
from app.services.query_processor import QueryProcessor
from app.services.reranker import Reranker
from app.services.retriever import HybridRetriever
from scripts import reindex_qdrant
from conftest import (
    DeterministicOfflineEmbedder,
    DeterministicOfflineReranker,
)


def _make_request(client_ip: str, x_forwarded_for: str = "") -> Request:
    headers = []
    if x_forwarded_for:
        headers.append((b"x-forwarded-for", x_forwarded_for.encode("latin-1")))
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/api/v1/search",
        "headers": headers,
        "client": (client_ip, 54321),
        "scheme": "http",
        "server": ("testserver", 80),
    }
    return Request(scope)


def _create_multipage_pdf_bytes(title: str = "Thermal Calibration for Edge Radar") -> bytes:
    doc = fitz.open()
    page1 = doc.new_page(width=612, height=792)
    page1.insert_text((72, 70), title, fontsize=18)
    page1.insert_text((72, 95), "Authors: Minh Le, Linh Tran", fontsize=11)
    page1.insert_text(
        (72, 130),
        "Abstract - This study evaluates millimeter-wave radar drift compensation on edge nodes.",
        fontsize=10,
    )
    page1.insert_textbox(
        fitz.Rect(72, 170, 540, 700),
        (
            "1. Introduction\n"
            "Millimeter-wave radar modules experience thermal phase drift during continuous outdoor operation. "
            "Hardware calibration tables require periodic recalibration across temperature gradients.\n\n"
            "2. Methodology\n"
            "We propose a lightweight temperature-conditioned affine compensator deployed on ARM Cortex-M7."
        ),
        fontsize=10,
    )

    page2 = doc.new_page(width=612, height=792)
    page2.insert_textbox(
        fitz.Rect(72, 72, 540, 700),
        (
            "3. Experimental Results\n"
            "Across 14,200 outdoor radar frames from -10C to 55C, our thermal compensator reduced "
            "range-Doppler phase error by 68.4% while adding only 0.42 milliseconds of inference latency.\n\n"
            "4. Conclusion\n"
            "Temperature-conditioned compensation preserves calibration stability without extra RF hardware."
        ),
        fontsize=10,
    )
    data = doc.tobytes()
    doc.close()
    return data


def test_app_main_cold_import_does_not_load_heavy_ml_libs():
    backend_dir = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    env["PYTHONPATH"] = str(backend_dir)
    env["DATABASE_URL"] = "sqlite:///:memory:"
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"

    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, app.main; "
                "assert 'fastembed' not in sys.modules, 'fastembed imported eagerly'; "
                "assert 'sentence_transformers' not in sys.modules, 'sentence_transformers imported eagerly'"
            ),
        ],
        cwd=str(backend_dir),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"


def test_normalize_database_url_maps_postgres_to_psycopg2(monkeypatch):
    real_find_spec = importlib.util.find_spec

    def _only_psycopg2(name, package=None):
        if name == "psycopg":
            return None
        if name == "psycopg2":
            return object()
        return real_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", _only_psycopg2)

    assert (
        normalize_database_url("postgresql://user:pass@localhost:5432/research_db")
        == "postgresql+psycopg2://user:pass@localhost:5432/research_db"
    )
    assert (
        normalize_database_url("postgres://user:pass@localhost:5432/research_db")
        == "postgresql+psycopg2://user:pass@localhost:5432/research_db"
    )
    assert (
        normalize_database_url("postgresql+psycopg2://user:pass@localhost:5432/research_db")
        == "postgresql+psycopg2://user:pass@localhost:5432/research_db"
    )
    assert (
        normalize_database_url("postgresql+psycopg://user:pass@localhost:5432/research_db")
        == "postgresql+psycopg2://user:pass@localhost:5432/research_db"
    )
    assert normalize_database_url("sqlite:///./data/research.db") == "sqlite:///./data/research.db"


def test_normalize_database_url_maps_postgres_to_psycopg_v3_when_psycopg2_absent(monkeypatch):
    real_find_spec = importlib.util.find_spec

    def _only_psycopg_v3(name, package=None):
        if name == "psycopg":
            return object()
        if name == "psycopg2":
            return None
        return real_find_spec(name, package)

    monkeypatch.setattr(importlib.util, "find_spec", _only_psycopg_v3)

    assert (
        normalize_database_url("postgresql://user:pass@postgres:5432/research_db")
        == "postgresql+psycopg://user:pass@postgres:5432/research_db"
    )
    assert (
        normalize_database_url("postgres://user:pass@postgres:5432/research_db")
        == "postgresql+psycopg://user:pass@postgres:5432/research_db"
    )
    assert (
        normalize_database_url("postgresql+psycopg2://user:pass@postgres:5432/research_db")
        == "postgresql+psycopg://user:pass@postgres:5432/research_db"
    )
    assert (
        normalize_database_url("postgresql+psycopg://user:pass@postgres:5432/research_db")
        == "postgresql+psycopg://user:pass@postgres:5432/research_db"
    )


def test_rate_limiter_bounded_eviction_and_ttl(monkeypatch):
    clock = {"now": 100.0}
    monkeypatch.setattr(rate_limit_mod.time, "monotonic", lambda: clock["now"])

    limiter = RateLimiter(max_keys=3, sweep_interval=1.0)
    assert limiter.check_rate_limit("k1", max_requests=5, window_seconds=10) == (True, 0)
    assert limiter.check_rate_limit("k2", max_requests=5, window_seconds=10) == (True, 0)
    assert limiter.check_rate_limit("k3", max_requests=5, window_seconds=10) == (True, 0)

    # Touch k1 so k2 becomes least-recently-used; adding k4 evicts k2
    assert limiter.check_rate_limit("k1", max_requests=5, window_seconds=10) == (True, 0)
    assert limiter.check_rate_limit("k4", max_requests=5, window_seconds=10) == (True, 0)

    assert len(limiter._buckets) == 3
    assert "k2" not in limiter._buckets
    assert {"k1", "k3", "k4"} == set(limiter._buckets.keys())

    # Advance monotonic clock past TTL window; sweep removes expired keys
    clock["now"] = 125.0
    assert limiter.check_rate_limit("k5", max_requests=5, window_seconds=10) == (True, 0)
    assert set(limiter._buckets.keys()) == {"k5"}


def test_extract_client_ip_trusted_proxy_vs_untrusted_spoof():
    # Forged X-Forwarded-For from an untrusted peer must be ignored
    untrusted_req = _make_request("198.51.100.25", x_forwarded_for="1.2.3.4, 5.6.7.8")
    assert extract_client_ip(untrusted_req, trusted_proxies=["10.0.0.0/8"]) == "198.51.100.25"

    # Trusted proxy chain extracts rightmost untrusted client IP
    proxied_req = _make_request("10.0.0.5", x_forwarded_for="203.0.113.9, 172.16.0.2")
    assert (
        extract_client_ip(proxied_req, trusted_proxies=["10.0.0.0/8", "172.16.0.0/12"])
        == "203.0.113.9"
    )


def test_api_rate_limiter_returns_429_on_excess_requests(api_client, monkeypatch, auth_headers):
    monkeypatch.setattr(settings, "API_RATE_LIMIT_MAX_REQUESTS", 2)
    monkeypatch.setattr(settings, "API_RATE_LIMIT_WINDOW_SECONDS", 60)

    for _ in range(2):
        res = api_client.post(
            "/api/v1/search",
            json={"query": "neural architecture", "use_multi_query": False},
            headers=auth_headers,
        )
        assert res.status_code == 200

    res_limited = api_client.post(
        "/api/v1/search",
        json={"query": "neural architecture", "use_multi_query": False},
        headers=auth_headers,
    )
    assert res_limited.status_code == 429
    assert "Retry-After" in res_limited.headers
    assert int(res_limited.headers["Retry-After"]) >= 1


def test_api_rate_limiter_uses_route_template_to_block_uuid_bypass(api_client, monkeypatch, auth_headers):
    monkeypatch.setattr(settings, "API_RATE_LIMIT_MAX_REQUESTS", 2)
    monkeypatch.setattr(settings, "API_RATE_LIMIT_WINDOW_SECONDS", 60)

    for _ in range(2):
        res = api_client.post(
            f"/api/v1/papers/{uuid.uuid4()}/reindex",
            headers=auth_headers,
        )
        assert res.status_code == 404

    res_limited = api_client.post(
        f"/api/v1/papers/{uuid.uuid4()}/reindex",
        headers=auth_headers,
    )
    assert res_limited.status_code == 429
    assert "Retry-After" in res_limited.headers


def test_duplicate_upload_preserves_active_processing_and_recovers_stale_processing(
    api_client, db_session_local, auth_user, auth_headers
):
    pdf_bytes = _create_multipage_pdf_bytes(title="Concurrent Upload Guard Paper")
    file_hash = papers_api.compute_file_hash(pdf_bytes)

    in_flight = Paper(
        id=str(uuid.uuid4()),
        owner_id=auth_user["id"],
        title="Active In-Flight Paper",
        authors=["Tester"],
        file_path="data/papers/in_flight.pdf",
        file_hash=file_hash,
        total_pages=1,
        status="processing",
        created_at=datetime.now(timezone.utc),
        updated_at=datetime.now(timezone.utc),
    )
    db_session_local.add(in_flight)
    db_session_local.commit()

    # Active processing paper must NOT be clobbered/re-indexed by a concurrent duplicate upload
    res_active = api_client.post(
        "/api/v1/papers/upload",
        files={"file": ("dup.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
        headers=auth_headers,
    )
    assert res_active.status_code == 200, res_active.text
    assert res_active.json()["id"] == in_flight.id
    assert res_active.json()["status"] == "processing"

    # Once processing becomes stale (>10m), duplicate upload safely recovers it to ready
    db_paper = db_session_local.query(Paper).filter(Paper.id == in_flight.id).first()
    db_paper.updated_at = datetime.now(timezone.utc) - timedelta(seconds=900)
    db_session_local.commit()

    res_recovered = api_client.post(
        "/api/v1/papers/upload",
        files={"file": ("dup.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
        headers=auth_headers,
    )
    assert res_recovered.status_code == 200, res_recovered.text
    assert res_recovered.json()["id"] == in_flight.id
    assert res_recovered.json()["status"] == "ready"


def test_qdrant_collection_vector_info_and_dim_mismatch_preserves_data(monkeypatch):
    client = QdrantClient(location=":memory:")
    col_name = "dim_mismatch_test"
    try:
        monkeypatch.setattr(settings, "DENSE_EMBEDDING_DIM", 384)
        init_qdrant_collection(client, collection_name=col_name)

        embedder = DeterministicOfflineEmbedder(dim=384)
        point_id = str(uuid.uuid4())
        chunk = [
            {
                "id": point_id,
                "paper_id": "p-dim-1",
                "paper_title": "Dimension Guard Paper",
                "section": "Method",
                "page_start": 1,
                "page_end": 1,
                "text": "Preserved point during mismatched dimension check.",
                "token_count": 7,
            }
        ]
        embs = embedder.embed_texts([chunk[0]["text"]])
        upsert_chunks_to_qdrant(chunk, embs, client=client, collection_name=col_name)

        info_before = get_collection_vector_info(client=client, collection_name=col_name)
        assert info_before["exists"] is True
        assert info_before["dense_dim"] == 384
        assert info_before["points_count"] == 1
        assert info_before["compatible"] is True

        # Simulate restart / uncached collection check with mismatched target dimension (1024)
        qdrant_db._initialized_collections_by_client.pop(client, None)
        monkeypatch.setattr(settings, "DENSE_EMBEDDING_DIM", 1024)

        with pytest.raises(ValueError, match="reindex_qdrant.py"):
            init_qdrant_collection(client, collection_name=col_name)

        preserved = client.retrieve(collection_name=col_name, ids=[point_id], with_payload=True)
        assert len(preserved) == 1
        assert preserved[0].payload["paper_title"] == "Dimension Guard Paper"
    finally:
        client.close()


def test_retriever_min_relevance_score_enables_abstention():
    client = QdrantClient(location=":memory:")
    col_name = "abstention_test"
    try:
        init_qdrant_collection(client, collection_name=col_name)
        embedder = DeterministicOfflineEmbedder(dim=settings.DENSE_EMBEDDING_DIM)
        reranker = DeterministicOfflineReranker()
        retriever = HybridRetriever(
            client=client,
            embedder=embedder,
            reranker=reranker,
            collection_name=col_name,
        )

        chunk = [
            {
                "id": str(uuid.uuid4()),
                "paper_id": "p-irrelevant",
                "paper_title": "Soil Moisture Irrigation",
                "section": "Methods",
                "page_start": 1,
                "page_end": 1,
                "text": "Drip emitters regulate root-zone water balance in sandy loam.",
                "token_count": 10,
            }
        ]
        upsert_chunks_to_qdrant(
            chunk,
            embedder.embed_texts([chunk[0]["text"]]),
            client=client,
            collection_name=col_name,
        )

        unfiltered = retriever.retrieve(
            query="quantum error correction surface code threshold",
            limit=5,
            apply_rerank=True,
            min_relevance_score=None,
        )
        assert len(unfiltered) == 1
        assert unfiltered[0]["rerank_applied"] is True
        assert unfiltered[0]["rerank_score"] < -6.0

        abstained = retriever.retrieve(
            query="quantum error correction surface code threshold",
            limit=5,
            apply_rerank=True,
            min_relevance_score=-6.0,
        )
        assert abstained == []

        qp = QueryProcessor(retriever=retriever)
        mq_unfiltered = qp.multi_query_retrieve(
            query="quantum error correction surface code threshold",
            limit=5,
            min_relevance_score=None,
        )
        assert len(mq_unfiltered) == 1
        mq_abstained = qp.multi_query_retrieve(
            query="quantum error correction surface code threshold",
            limit=5,
            min_relevance_score=-6.0,
        )
        assert mq_abstained == []
    finally:
        client.close()


def test_embedder_and_reranker_fail_clearly_in_offline_mode_when_cache_missing(tmp_path, monkeypatch):
    empty_cache = tmp_path / "empty_model_cache"
    empty_tmp = tmp_path / "empty_tmp"
    empty_hf = tmp_path / "empty_hf_cache"
    empty_cache.mkdir(parents=True, exist_ok=True)
    empty_tmp.mkdir(parents=True, exist_ok=True)
    empty_hf.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(settings, "MODEL_CACHE_DIR", str(empty_cache))
    monkeypatch.setattr(settings, "OFFLINE_MODE", True)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_CACHE", str(empty_hf))
    monkeypatch.setenv("HF_HOME", str(empty_hf))
    monkeypatch.setattr(tempfile, "gettempdir", lambda: str(empty_tmp))

    import huggingface_hub.constants as hf_constants

    monkeypatch.setattr(hf_constants, "HF_HUB_CACHE", str(empty_hf))

    Embedder.reset_instance()
    Reranker.reset_instance()
    try:
        real_embedder = Embedder(cache_dir=str(empty_cache))
        with pytest.raises(RuntimeError, match="Offline mode active"):
            _ = real_embedder.dense_model

        real_reranker = Reranker()
        with pytest.raises(RuntimeError, match="Offline mode active"):
            _ = real_reranker.model
    finally:
        Embedder.reset_instance()
        Reranker.reset_instance()


def test_reindex_qdrant_blue_green_preserves_and_verifies_counts(
    db_session_local, auth_user, monkeypatch
):
    client = QdrantClient(location=":memory:")
    base_collection = "papers_blue_green"
    try:
        init_qdrant_collection(client, collection_name=base_collection)

        ready_paper = Paper(
            id="bg-paper-ready",
            owner_id=auth_user["id"],
            title="Ready Paper",
            authors=["Author One"],
            file_path="ready.pdf",
            status="ready",
        )
        failed_paper = Paper(
            id="bg-paper-failed",
            owner_id=auth_user["id"],
            title="Failed Paper",
            authors=["Author Two"],
            file_path="failed.pdf",
            status="failed",
        )
        c1_id = str(uuid.uuid4())
        c2_id = str(uuid.uuid4())
        c3_id = str(uuid.uuid4())
        chunks = [
            Chunk(
                id=c1_id,
                paper_id=ready_paper.id,
                chunk_index=0,
                section="Abstract",
                page_start=1,
                page_end=1,
                text="Ready chunk one for blue-green reindex verification.",
                token_count=8,
                qdrant_id=c1_id,
            ),
            Chunk(
                id=c2_id,
                paper_id=ready_paper.id,
                chunk_index=1,
                section="Results",
                page_start=2,
                page_end=2,
                text="Ready chunk two for blue-green reindex verification.",
                token_count=8,
                qdrant_id=c2_id,
            ),
            Chunk(
                id=c3_id,
                paper_id=failed_paper.id,
                chunk_index=0,
                section="Abstract",
                page_start=1,
                page_end=1,
                text="Failed paper chunk must not be reindexed.",
                token_count=7,
                qdrant_id=c3_id,
            ),
        ]
        db_session_local.add_all([ready_paper, failed_paper, *chunks])
        db_session_local.commit()

        stub_embedder = DeterministicOfflineEmbedder(dim=settings.DENSE_EMBEDDING_DIM)
        monkeypatch.setattr(reindex_qdrant, "SessionLocal", db_session.SessionLocal)
        monkeypatch.setattr(reindex_qdrant, "init_db", lambda: None)
        monkeypatch.setattr(reindex_qdrant, "get_qdrant_client", lambda: client)
        monkeypatch.setattr(reindex_qdrant, "is_qdrant_fallback", lambda: True)
        monkeypatch.setattr(reindex_qdrant, "Embedder", lambda: stub_embedder)

        exit_code = reindex_qdrant.reindex_qdrant(
            base_collection=base_collection,
            batch_size=1,
            dry_run=False,
            drop_old=False,
        )
        assert exit_code == 0

        collections = {c.name for c in client.get_collections().collections}
        versioned = [name for name in collections if name.startswith(f"{base_collection}__")]
        assert len(versioned) == 1
        info = get_collection_vector_info(client=client, collection_name=versioned[0])
        assert info["points_count"] == 2
        assert base_collection in collections
    finally:
        client.close()


@pytest.mark.real_models
def test_real_models_offline_e2e_pdf_to_verified_citation(monkeypatch, register_user):
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")
    monkeypatch.setattr(settings, "OFFLINE_MODE", True)
    assert isinstance(papers_api.embedder, Embedder)

    pdf_bytes = _create_multipage_pdf_bytes(title="Thermal Calibration for Edge Radar")

    with TestClient(app) as client:
        headers, _, reg_res = register_user(
            client,
            email="e2e_real@research.local",
            password="StrongPass#2026",
            full_name="Real Model Tester",
        )
        assert reg_res.status_code == 201, reg_res.text

        up_res = client.post(
            "/api/v1/papers/upload",
            files={"file": ("radar_calibration.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
            headers=headers,
        )
        assert up_res.status_code == 200, up_res.text
        paper_data = up_res.json()
        paper_id = paper_data["id"]
        assert paper_data["status"] == "ready"
        assert paper_data["total_pages"] == 2

        search_res = client.post(
            "/api/v1/search",
            json={
                "query": "How much did the thermal compensator reduce range-Doppler phase error?",
                "paper_ids": [paper_id],
                "limit": 3,
                "use_multi_query": False,
            },
            headers=headers,
        )
        assert search_res.status_code == 200, search_res.text
        search_body = search_res.json()
        assert search_body["total_results"] >= 1
        assert "68.4%" in search_body["results"][0]["text"]

        chat_res = client.post(
            "/api/v1/chat",
            json={
                "query": "What phase error reduction and latency were measured across outdoor radar frames?",
                "paper_ids": [paper_id],
                "top_k": 3,
            },
            headers=headers,
        )
        assert chat_res.status_code == 200, chat_res.text
        chat_body = chat_res.json()
        assert len(chat_body["citations"]) >= 1
        assert all(cit["verified"] is True for cit in chat_body["citations"])
        assert chat_body["citations"][0]["paper_id"] == paper_id
        assert "68.4%" in chat_body["answer"]

        file_res = client.get(f"/api/v1/papers/{paper_id}/file", headers=headers)
        assert file_res.status_code == 200
        assert file_res.headers["content-type"].startswith("application/pdf")
        assert file_res.content.startswith(b"%PDF-")
