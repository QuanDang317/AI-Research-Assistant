import argparse
import ctypes
import json
import math
import os
import sys
import time
import tracemalloc
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional
from unittest.mock import MagicMock

# Configure stdout for Windows console UTF-8 compatibility
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    Modifier,
    PointStruct,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from app.config import settings
from app.services.embedder import Embedder
from app.services.evaluator import RAGEvaluator
from app.services.generator import Generator
from app.services.reranker import Reranker
from app.services.retriever import HybridRetriever
from app.utils.citation_parser import CitationParser

BENCHMARK_COLLECTION = "rag_benchmark_isolated"
DEFAULT_DATASET_PATH = BACKEND_DIR / "eval" / "eval_dataset.json"
DEFAULT_OUTPUT_JSON = BACKEND_DIR / "eval" / "latest_benchmark.json"


def make_uuid(name: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, name))


def _get_peak_rss_mb() -> float:
    """Return peak resident set size in MB using OS APIs without requiring third-party deps."""
    if sys.platform == "win32":
        try:
            from ctypes import wintypes

            class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            k32.K32GetProcessMemoryInfo.argtypes = [
                wintypes.HANDLE,
                ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
                wintypes.DWORD,
            ]
            k32.K32GetProcessMemoryInfo.restype = wintypes.BOOL

            counters = PROCESS_MEMORY_COUNTERS()
            counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
            if k32.K32GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(counters), counters.cb):
                return round(counters.PeakWorkingSetSize / (1024.0 * 1024.0), 2)
        except Exception:
            pass
    else:
        try:
            import resource

            max_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            divisor = (1024.0 * 1024.0) if sys.platform == "darwin" else 1024.0
            return round(max_rss / divisor, 2)
        except Exception:
            pass
    return 0.0


def _percentile(values: List[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = int(math.floor(rank))
    high = min(low + 1, len(ordered) - 1)
    frac = rank - low
    return round(ordered[low] + frac * (ordered[high] - ordered[low]), 2)


def _mean(values: List[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def build_isolated_collection(client: QdrantClient, collection_name: str, dense_dim: int) -> None:
    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            "dense": VectorParams(
                size=dense_dim,
                distance=Distance.COSINE,
            )
        },
        sparse_vectors_config={
            "sparse": SparseVectorParams(modifier=Modifier.IDF)
        },
    )


def load_eval_dataset(dataset_path: Path) -> Dict[str, Any]:
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    paper_by_id = {p["paper_id"]: p for p in data["papers"]}
    corpus: List[Dict[str, Any]] = []
    slug_to_uuid: Dict[str, str] = {}
    uuid_to_slug: Dict[str, str] = {}

    for raw_chunk in data["chunks"]:
        slug = raw_chunk["id"]
        cid = make_uuid(slug)
        slug_to_uuid[slug] = cid
        uuid_to_slug[cid] = slug
        paper = paper_by_id[raw_chunk["paper_id"]]
        corpus.append({
            "id": cid,
            "slug": slug,
            "paper_id": make_uuid(raw_chunk["paper_id"]),
            "paper_slug": raw_chunk["paper_id"],
            "paper_title": paper["title"],
            "authors": paper.get("authors", []),
            "year": paper.get("year"),
            "field": paper.get("field"),
            "section": raw_chunk["section"],
            "page_start": raw_chunk["page_start"],
            "page_end": raw_chunk["page_end"],
            "text": raw_chunk["text"],
            "token_count": int(len(raw_chunk["text"].split()) * 1.3),
        })

    queries: List[Dict[str, Any]] = []
    for raw_q in data["queries"]:
        queries.append({
            "id": raw_q["id"],
            "category": raw_q["category"],
            "language": raw_q.get("language", "en"),
            "query": raw_q["query"],
            "ground_truth_slugs": list(raw_q["ground_truth_ids"]),
            "relevant_ids": [slug_to_uuid[s] for s in raw_q["ground_truth_ids"]],
        })

    return {
        "metadata": data.get("metadata", {}),
        "papers": data["papers"],
        "corpus": corpus,
        "queries": queries,
        "uuid_to_slug": uuid_to_slug,
    }


def index_isolated_corpus(
    client: QdrantClient,
    collection_name: str,
    corpus: List[Dict[str, Any]],
    embeddings: List[Dict[str, Any]],
) -> None:
    points: List[PointStruct] = []
    for chunk, emb in zip(corpus, embeddings):
        sparse_data = emb["sparse"]
        points.append(
            PointStruct(
                id=chunk["id"],
                vector={
                    "dense": emb["dense"],
                    "sparse": SparseVector(
                        indices=sparse_data["indices"],
                        values=sparse_data["values"],
                    ),
                },
                payload={
                    "chunk_id": chunk["id"],
                    "paper_id": chunk["paper_id"],
                    "paper_title": chunk["paper_title"],
                    "authors": chunk["authors"],
                    "year": chunk["year"],
                    "field": chunk["field"],
                    "section": chunk["section"],
                    "page_start": chunk["page_start"],
                    "page_end": chunk["page_end"],
                    "text": chunk["text"],
                    "token_count": chunk["token_count"],
                },
            )
        )
    client.upsert(collection_name=collection_name, points=points)


def evaluate_citation_correctness() -> Dict[str, Any]:
    """Evaluate CitationParser across 6 deterministic verification & disambiguation cases."""
    cases = [
        {
            "name": "exact_match",
            "chunks": [
                {
                    "id": "cit-c1",
                    "paper_id": "cit-p1",
                    "paper_title": "Thoracic Radiograph Anomaly Triage",
                    "section": "Methodology",
                    "page_start": 3,
                    "page_end": 4,
                    "text": "ResNet-50 reaches 0.914 F1-score.",
                    "rerank_score": 0.9,
                }
            ],
            "answer": "Triage reaches 0.914 F1-score [Thoracic Radiograph Anomaly Triage, Methodology, Page 3].",
            "expected_verified": [("cit-p1", "cit-c1", 3)],
            "expected_unresolved": 0,
        },
        {
            "name": "multi_chunk_same_section",
            "chunks": [
                {
                    "id": "cit-c2a",
                    "paper_id": "cit-p2",
                    "paper_title": "Statute-Grounded Legal Question Answering",
                    "section": "2. Architecture",
                    "page_start": 4,
                    "page_end": 5,
                    "text": "First half of architecture section.",
                    "rerank_score": 0.95,
                },
                {
                    "id": "cit-c2b",
                    "paper_id": "cit-p2",
                    "paper_title": "Statute-Grounded Legal Question Answering",
                    "section": "2. Architecture",
                    "page_start": 4,
                    "page_end": 5,
                    "text": "Second half of architecture section.",
                    "rerank_score": 0.82,
                },
            ],
            "answer": "RRF uses k=60 [Statute-Grounded Legal Question Answering, 2. Architecture, Page 4].",
            "expected_verified": [("cit-p2", "cit-c2a", 4)],
            "expected_unresolved": 0,
        },
        {
            "name": "ambiguous_similar_titles",
            "chunks": [
                {
                    "id": "cit-c3a",
                    "paper_id": "cit-p3a",
                    "paper_title": "Deep Learning for Radiology Triage",
                    "section": "Results",
                    "page_start": 2,
                    "page_end": 2,
                    "text": "Radiology accuracy results.",
                },
                {
                    "id": "cit-c3b",
                    "paper_id": "cit-p3b",
                    "paper_title": "Deep Learning for Wildfire Triage",
                    "section": "Results",
                    "page_start": 6,
                    "page_end": 7,
                    "text": "Wildfire IoU results.",
                },
            ],
            "answer": "Wildfire segmentation reached 0.846 IoU [Deep Learning for Wildfire Triage, Results, Page 6].",
            "expected_verified": [("cit-p3b", "cit-c3b", 6)],
            "expected_unresolved": 0,
        },
        {
            "name": "wrong_page",
            "chunks": [
                {
                    "id": "cit-c4",
                    "paper_id": "cit-p4",
                    "paper_title": "Sparse Voxel Pillar Fusion",
                    "section": "Experiments",
                    "page_start": 5,
                    "page_end": 6,
                    "text": "LiDAR IoU reached 74.8%.",
                }
            ],
            "answer": "LiDAR achieved 74.8% IoU [Sparse Voxel Pillar Fusion, Experiments, Page 99].",
            "expected_verified": [],
            "expected_unresolved": 1,
        },
        {
            "name": "uncited_answer",
            "chunks": [
                {
                    "id": "cit-c5",
                    "paper_id": "cit-p5",
                    "paper_title": "Precision Drip Scheduling",
                    "section": "Experiments",
                    "page_start": 5,
                    "page_end": 6,
                    "text": "Water consumption dropped by 28.4%.",
                }
            ],
            "answer": "Water consumption dropped by 28.4% in citrus orchards.",
            "expected_verified": [],
            "expected_unresolved": 0,
        },
        {
            "name": "cross_paper_tie",
            "chunks": [
                {
                    "id": "cit-c6a",
                    "paper_id": "cit-p6a",
                    "paper_title": "Shared Benchmark Study",
                    "section": "Results",
                    "page_start": 4,
                    "page_end": 4,
                    "text": "Cohort A measurements.",
                },
                {
                    "id": "cit-c6b",
                    "paper_id": "cit-p6b",
                    "paper_title": "Shared Benchmark Study",
                    "section": "Results",
                    "page_start": 4,
                    "page_end": 4,
                    "text": "Cohort B measurements.",
                },
            ],
            "answer": "Ambiguous shared reference [Shared Benchmark Study, Results, Page 4].",
            "expected_verified": [],
            "expected_unresolved": 1,
        },
    ]

    tp = 0
    fp = 0
    fn = 0
    cases_passed = 0
    unresolved_expected = 0
    unresolved_detected = 0
    case_details: List[Dict[str, Any]] = []

    for case in cases:
        detailed = CitationParser.extract_citations_detailed(case["answer"], case["chunks"])
        predicted = {
            (c["paper_id"], c["chunk_id"], c["page"])
            for c in detailed["verified_citations"]
        }
        expected = set(case["expected_verified"])
        case_tp = len(predicted & expected)
        case_fp = len(predicted - expected)
        case_fn = len(expected - predicted)
        tp += case_tp
        fp += case_fp
        fn += case_fn

        unresolved_count = len(detailed["unresolved_citations"])
        unresolved_expected += case["expected_unresolved"]
        unresolved_detected += min(unresolved_count, case["expected_unresolved"])

        passed = (predicted == expected) and (unresolved_count == case["expected_unresolved"])
        if passed:
            cases_passed += 1
        case_details.append({
            "case": case["name"],
            "passed": passed,
            "verified_count": len(predicted),
            "unresolved_count": unresolved_count,
        })

    precision = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    false_citation_rate = fp / (tp + fp) if (tp + fp) > 0 else 0.0
    unresolved_rate = (
        unresolved_detected / unresolved_expected if unresolved_expected > 0 else 1.0
    )

    return {
        "cases_total": len(cases),
        "cases_passed": cases_passed,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "false_citation_rate": round(false_citation_rate, 4),
        "unresolved_detection_rate": round(unresolved_rate, 4),
        "details": case_details,
    }


def evaluate_faithfulness_labels() -> Dict[str, Any]:
    """Verify all 5 honest Generator faithfulness labels offline without calling paid APIs."""
    chunks = [
        {
            "id": "faith-c1",
            "paper_id": "faith-p1",
            "paper_title": "Thoracic Radiograph Anomaly Triage",
            "section": "Methodology",
            "page_start": 3,
            "page_end": 4,
            "text": "The hierarchical ResNet-50 encoder reaches 0.914 F1-score at 14.2 ms latency.",
            "rerank_score": 0.92,
        }
    ]

    orig_key = settings.GEMINI_API_KEY
    settings.GEMINI_API_KEY = ""
    try:
        gen_no_ctx = Generator()
        res_na = gen_no_ctx.generate_answer("Any question", [])

        gen_fb = Generator()
        res_fb = gen_fb.generate_answer("What is the F1-score?", chunks)

        gen_mock = Generator()
        mock_client = MagicMock()
        gen_mock._client = mock_client

        mock_client.interactions.create.return_value = SimpleNamespace(
            output_text="The encoder achieves 0.914 F1-score [Thoracic Radiograph Anomaly Triage, Methodology, Page 3]."
        )
        res_grounded = gen_mock.generate_answer("What is the F1-score?", chunks)

        mock_client.interactions.create.return_value = SimpleNamespace(
            output_text="Dựa trên các tài liệu hiện có, tôi không tìm thấy thông tin về câu hỏi này."
        )
        res_abstained = gen_mock.generate_answer("Quantum qubit threshold?", chunks)

        mock_client.interactions.create.return_value = SimpleNamespace(
            output_text="The encoder achieves 0.914 F1-score with low latency."
        )
        res_unverified = gen_mock.generate_answer("What is the F1-score?", chunks)
    finally:
        settings.GEMINI_API_KEY = orig_key

    checks = [
        ("Not Applicable", res_na["faithfulness"]),
        ("Extractive Fallback", res_fb["faithfulness"]),
        ("Grounded", res_grounded["faithfulness"]),
        ("Abstained", res_abstained["faithfulness"]),
        ("Unverified", res_unverified["faithfulness"]),
    ]
    passed = sum(1 for expected, actual in checks if expected == actual)
    return {
        "cases_total": len(checks),
        "cases_passed": passed,
        "labels": [
            {"expected": exp, "observed": act, "passed": exp == act}
            for exp, act in checks
        ],
    }


def _compute_metrics_for_subset(
    rows: List[Dict[str, Any]],
    top_k: int,
) -> Dict[str, float]:
    if not rows:
        return {"count": 0, "recall_at_5": 0.0, "hit_at_5": 0.0, "mrr": 0.0, "ndcg_at_5": 0.0}
    return {
        "count": len(rows),
        "recall_at_5": round(_mean([RAGEvaluator.recall_at_k(r["rel_ids"], r["retrieved_ids"], k=top_k) for r in rows]), 4),
        "hit_at_5": round(_mean([RAGEvaluator.hit_rate_at_k(r["rel_ids"], r["retrieved_ids"], k=top_k) for r in rows]), 4),
        "mrr": round(_mean([RAGEvaluator.mrr(r["rel_ids"], r["retrieved_ids"]) for r in rows]), 4),
        "ndcg_at_5": round(_mean([RAGEvaluator.ndcg_at_k(r["rel_ids"], r["retrieved_ids"], k=top_k) for r in rows]), 4),
    }


def run_rag_benchmark(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    model_name: Optional[str] = None,
    abstention_threshold: float = -6.0,
    output_json: Path = DEFAULT_OUTPUT_JSON,
    top_k: int = 5,
    candidates_k: int = 12,
) -> Dict[str, Any]:
    target_model = model_name or settings.DENSE_EMBEDDING_MODEL
    tracemalloc.start()

    # Guarantee zero paid Gemini API calls during benchmark execution
    orig_gemini_key = settings.GEMINI_API_KEY
    settings.GEMINI_API_KEY = ""

    try:
        dataset = load_eval_dataset(dataset_path)
        corpus = dataset["corpus"]
        queries = dataset["queries"]
        answerable_queries = [q for q in queries if q["relevant_ids"]]
        unanswerable_queries = [q for q in queries if not q["relevant_ids"]]

        Embedder.reset_instance()
        embedder = Embedder(dense_model_name=target_model)
        reranker = Reranker()
        # Warm up CrossEncoder weights before per-query inference latency measurement
        _ = reranker.model

        corpus_embeddings = embedder.embed_texts([c["text"] for c in corpus])
        dense_dim = len(corpus_embeddings[0]["dense"])

        client = QdrantClient(location=":memory:")
        build_isolated_collection(client, BENCHMARK_COLLECTION, dense_dim=dense_dim)
        index_isolated_corpus(client, BENCHMARK_COLLECTION, corpus, corpus_embeddings)

        retriever = HybridRetriever(
            client=client,
            embedder=embedder,
            reranker=reranker,
            collection_name=BENCHMARK_COLLECTION,
        )

        print("==================================================================================")
        print("[*] INDEPENDENT MULTI-DOCUMENT RAG BENCHMARK (ISOLATED IN-MEMORY QDRANT)")
        print("==================================================================================")
        print(f"Dataset           : {dataset_path.name} ({len(dataset['papers'])} papers, {len(corpus)} chunks, {len(queries)} queries)")
        print(f"Dense Model       : {target_model} (dim={dense_dim})")
        print(f"Sparse Model      : {settings.SPARSE_EMBEDDING_MODEL}")
        print(f"Reranker Model    : {settings.RERANKER_MODEL_NAME}")
        print(f"Abstention Thresh : {abstention_threshold}")
        print(f"Retrieval Budget  : candidates_k={candidates_k}, top_k={top_k}\n")

        # Measure per-query embed / retrieval / rerank latencies cleanly on all 20 queries
        embed_latencies_ms: List[float] = []
        retrieval_latencies_ms: List[float] = []
        rerank_latencies_ms: List[float] = []
        query_vectors: Dict[str, Dict[str, Any]] = {}

        for item in queries:
            t0 = time.perf_counter()
            q_emb = embedder.embed_query(item["query"])
            embed_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            query_vectors[item["id"]] = q_emb

        configs = [
            {"key": "dense", "name": "1. Dense Only"},
            {"key": "sparse", "name": "2. Sparse Only (BM25)"},
            {"key": "hybrid", "name": "3. Hybrid (Dense + BM25 RRF)"},
            {"key": "hybrid_rerank", "name": "4. Hybrid + Cross-Encoder Rerank"},
        ]

        config_results: List[Dict[str, Any]] = []
        hybrid_orders: Dict[str, List[str]] = {}
        rerank_applied_count = 0
        rank_changed_count = 0

        for cfg in configs:
            per_query_rows: List[Dict[str, Any]] = []
            for item in answerable_queries:
                qid = item["id"]
                q = item["query"]
                rel_ids = item["relevant_ids"]

                if cfg["key"] == "dense":
                    q_res = client.query_points(
                        collection_name=BENCHMARK_COLLECTION,
                        query=query_vectors[qid]["dense"],
                        using="dense",
                        limit=top_k,
                    )
                    retrieved_ids = [str(pt.id) for pt in q_res.points]
                elif cfg["key"] == "sparse":
                    sp = query_vectors[qid]["sparse"]
                    if sp["indices"]:
                        q_res = client.query_points(
                            collection_name=BENCHMARK_COLLECTION,
                            query=SparseVector(indices=sp["indices"], values=sp["values"]),
                            using="sparse",
                            limit=top_k,
                        )
                        retrieved_ids = [str(pt.id) for pt in q_res.points]
                    else:
                        retrieved_ids = []
                elif cfg["key"] == "hybrid":
                    t_ret0 = time.perf_counter()
                    chunks = retriever.retrieve(
                        query=q,
                        limit=candidates_k,
                        candidates_k=candidates_k,
                        apply_rerank=False,
                    )
                    retrieval_latencies_ms.append((time.perf_counter() - t_ret0) * 1000.0)
                    retrieved_ids = [c["id"] for c in chunks[:top_k]]
                    hybrid_orders[qid] = retrieved_ids
                else:
                    candidate_pool = retriever.retrieve(
                        query=q,
                        limit=candidates_k,
                        candidates_k=candidates_k,
                        apply_rerank=False,
                    )
                    t_rr0 = time.perf_counter()
                    chunks = reranker.rerank(query=q, candidates=candidate_pool, top_k=top_k)
                    rerank_latencies_ms.append((time.perf_counter() - t_rr0) * 1000.0)
                    retrieved_ids = [c["id"] for c in chunks]
                    if chunks and all(c.get("rerank_applied") is True for c in chunks):
                        rerank_applied_count += 1
                    if retrieved_ids != hybrid_orders.get(qid):
                        rank_changed_count += 1

                per_query_rows.append({
                    "id": qid,
                    "category": item["category"],
                    "rel_ids": rel_ids,
                    "retrieved_ids": retrieved_ids,
                })

            overall = _compute_metrics_for_subset(per_query_rows, top_k=top_k)
            by_category = {
                cat: _compute_metrics_for_subset(
                    [r for r in per_query_rows if r["category"] == cat],
                    top_k=top_k,
                )
                for cat in ("english_single", "vietnamese_multilingual", "multi_doc")
            }

            config_results.append({
                "key": cfg["key"],
                "name": cfg["name"],
                "overall": overall,
                "by_category": by_category,
            })

        # Unanswerable query abstention: BEFORE (threshold=None) vs AFTER (threshold=abstention_threshold)
        abstention_before_scores: List[float] = []
        abstention_after_scores: List[float] = []
        unanswerable_details: List[Dict[str, Any]] = []

        for item in unanswerable_queries:
            q = item["query"]
            before_chunks = retriever.retrieve(
                query=q,
                limit=top_k,
                candidates_k=candidates_k,
                apply_rerank=True,
                min_relevance_score=None,
            )
            after_chunks = retriever.retrieve(
                query=q,
                limit=top_k,
                candidates_k=candidates_k,
                apply_rerank=True,
                min_relevance_score=abstention_threshold,
            )
            before_abstained = len(before_chunks) == 0
            after_abstained = len(after_chunks) == 0
            abstention_before_scores.append(RAGEvaluator.abstention_accuracy(True, before_abstained))
            abstention_after_scores.append(RAGEvaluator.abstention_accuracy(True, after_abstained))
            top_score = before_chunks[0].get("rerank_score") if before_chunks else None
            unanswerable_details.append({
                "id": item["id"],
                "top_rerank_score": round(float(top_score), 4) if top_score is not None else None,
                "before_returned": len(before_chunks),
                "after_returned": len(after_chunks),
                "before_abstained": before_abstained,
                "after_abstained": after_abstained,
            })

        abstention_summary = {
            "num_unanswerable": len(unanswerable_queries),
            "threshold_before": None,
            "accuracy_before": round(_mean(abstention_before_scores), 4),
            "threshold_after": abstention_threshold,
            "accuracy_after": round(_mean(abstention_after_scores), 4),
            "details": unanswerable_details,
        }

        citation_summary = evaluate_citation_correctness()
        faithfulness_summary = evaluate_faithfulness_labels()

        _, tracemalloc_peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        peak_rss_mb = _get_peak_rss_mb()

        latency_summary = {
            "embed_ms": {
                "p50": _percentile(embed_latencies_ms, 50),
                "p95": _percentile(embed_latencies_ms, 95),
            },
            "retrieval_ms": {
                "p50": _percentile(retrieval_latencies_ms, 50),
                "p95": _percentile(retrieval_latencies_ms, 95),
            },
            "rerank_ms": {
                "p50": _percentile(rerank_latencies_ms, 50),
                "p95": _percentile(rerank_latencies_ms, 95),
            },
            "peak_rss_mb": peak_rss_mb,
            "tracemalloc_peak_mb": round(tracemalloc_peak_bytes / (1024.0 * 1024.0), 2),
        }

        report = {
            "model": target_model,
            "sparse_model": settings.SPARSE_EMBEDDING_MODEL,
            "reranker_model": settings.RERANKER_MODEL_NAME,
            "dataset": str(dataset_path),
            "corpus_papers": len(dataset["papers"]),
            "corpus_chunks": len(corpus),
            "total_queries": len(queries),
            "answerable_queries": len(answerable_queries),
            "unanswerable_queries": len(unanswerable_queries),
            "top_k": top_k,
            "candidates_k": candidates_k,
            "retrieval_configs": config_results,
            "reranker_verification": {
                "rerank_applied_queries": rerank_applied_count,
                "answerable_queries": len(answerable_queries),
                "rank_changes_vs_hybrid": rank_changed_count,
            },
            "abstention": abstention_summary,
            "citation_correctness": citation_summary,
            "faithfulness_verification": faithfulness_summary,
            "performance": latency_summary,
        }

        print("----------------------------------------------------------------------------------")
        print(f"{'Pipeline Configuration':<34} | {'Recall@5':<8} | {'Hit@5':<7} | {'MRR':<7} | {'nDCG@5':<7}")
        print("----------------------------------------------------------------------------------")
        for r in config_results:
            ov = r["overall"]
            print(
                f"{r['name']:<34} | {ov['recall_at_5']:<8.3f} | {ov['hit_at_5']:<7.3f} | "
                f"{ov['mrr']:<7.3f} | {ov['ndcg_at_5']:<7.3f}"
            )
        print("----------------------------------------------------------------------------------")

        print("\nCategory Breakdown (Recall@5 / Hit@5 / MRR / nDCG@5):")
        for r in config_results:
            print(f"  {r['name']}:")
            for cat in ("english_single", "vietnamese_multilingual", "multi_doc"):
                m = r["by_category"][cat]
                print(
                    f"    - {cat:<24} (n={m['count']}): "
                    f"Recall@5={m['recall_at_5']:.3f}  Hit@5={m['hit_at_5']:.3f}  "
                    f"MRR={m['mrr']:.3f}  nDCG@5={m['ndcg_at_5']:.3f}"
                )

        print(
            f"\nReranker Verification: rerank_applied=True on {rerank_applied_count}/{len(answerable_queries)} "
            f"answerable queries | Rank changes vs Hybrid RRF: {rank_changed_count}/{len(answerable_queries)}"
        )
        print(
            f"Abstention Accuracy (4 unanswerable queries): "
            f"BEFORE (threshold=None) = {abstention_summary['accuracy_before']:.3f} -> "
            f"AFTER (threshold={abstention_threshold}) = {abstention_summary['accuracy_after']:.3f}"
        )
        for d in unanswerable_details:
            print(
                f"    - {d['id']}: top_rerank_score={d['top_rerank_score']} | "
                f"before_returned={d['before_returned']} -> after_returned={d['after_returned']}"
            )
        print(
            f"Citation Correctness (6 cases): passed={citation_summary['cases_passed']}/{citation_summary['cases_total']} | "
            f"Precision={citation_summary['precision']:.3f}  Recall={citation_summary['recall']:.3f}  "
            f"False-Citation-Rate={citation_summary['false_citation_rate']:.3f}"
        )
        print(
            f"Faithfulness Verification: {faithfulness_summary['cases_passed']}/{faithfulness_summary['cases_total']} "
            f"({', '.join(lbl['observed'] for lbl in faithfulness_summary['labels'])})"
        )
        print(
            f"Latency (ms) & Memory: "
            f"embed p50={latency_summary['embed_ms']['p50']} p95={latency_summary['embed_ms']['p95']} | "
            f"retrieval p50={latency_summary['retrieval_ms']['p50']} p95={latency_summary['retrieval_ms']['p95']} | "
            f"rerank p50={latency_summary['rerank_ms']['p50']} p95={latency_summary['rerank_ms']['p95']} | "
            f"Peak RSS={peak_rss_mb} MB (Python tracemalloc peak={latency_summary['tracemalloc_peak_mb']} MB)"
        )

        output_json.parent.mkdir(parents=True, exist_ok=True)
        with open(output_json, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\n[+] Saved benchmark report to {output_json}")

        client.close()
        return report
    finally:
        if tracemalloc.is_tracing():
            tracemalloc.stop()
        settings.GEMINI_API_KEY = orig_gemini_key


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Independent multi-document RAG benchmark using isolated :memory: Qdrant."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=DEFAULT_DATASET_PATH,
        help="Path to evaluation dataset JSON.",
    )
    parser.add_argument(
        "--model",
        default=settings.DENSE_EMBEDDING_MODEL,
        help="Dense FastEmbed model name (default: settings.DENSE_EMBEDDING_MODEL).",
    )
    parser.add_argument(
        "--abstention-threshold",
        type=float,
        default=-6.0,
        help="Minimum Cross-Encoder score threshold for unanswerable abstention (default: -6.0).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=DEFAULT_OUTPUT_JSON,
        help="Output JSON path for benchmark results.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run_rag_benchmark(
        dataset_path=args.dataset,
        model_name=args.model,
        abstention_threshold=args.abstention_threshold,
        output_json=args.output_json,
    )
