# Portfolio Case Studies — AI Research Assistant (Multi-Tenant RAG & FastAPI)

Ready-to-use portfolio descriptions and outreach copy grounded strictly in verified measurements from this repository.

---

## 1. Upwork / Freelancer — Portfolio Case Study

**Project Title:** Production Multi-Tenant Scientific RAG Platform (FastAPI, Qdrant Hybrid Search, Gemini 3.8 Flash & PDF Evidence Viewer)

**Client Problem:**
Generic chat-with-PDF prototypes routinely scramble two-column academic layouts, hallucinate citations or metrics when evidence is missing, leak documents across users, and stall cold starts for 30–45 seconds while failing completely in offline or CI environments.

**Engineering Solution:**
- **Layout-Aware RAG Pipeline:** Built an adaptive 1/2-column PyMuPDF parser + bounded semantic chunker + FastEmbed ONNX hybrid search (`BAAI/bge-small-en-v1.5` dense + `Qdrant/bm25` sparse) fused via Reciprocal Rank Fusion (`k=60`) and `CrossEncoder` reranking, feeding Google Gemini 3.8 Flash (Interactions API with automatic `3.5-flash-lite` transient failover).
- **Zero-Fabrication Citation & Comparison Guardrails:** Implemented deterministic claim-level citation verification separating `citations`, `retrieved_sources`, and `unresolved_citations`; removed fabricated fallback metrics in multi-paper comparisons; added calibrated abstention thresholding for unanswerable queries.
- **Enterprise-Style Security & Multi-Tenancy:** Scoped all PostgreSQL queries, Qdrant vector filters, and PDF file streams strictly by `owner_id` using `scrypt` password hashing, short-lived HS256 JWTs (in-memory only), rotating `HttpOnly` refresh tokens with atomic reuse revocation, account lockout (`423`), bounded LRU+TTL rate limiting with CIDR trusted-proxy support (`429`), DOMPurify + CSP headers, and CSV formula-injection neutralization.
- **Performance & Deployment:** Reduced cold `import app.main` startup from `45.89s` to `2.14s–3.51s` (`13x–21x` faster) via lazy ML imports and socket prechecks; fixed offline model caching so `76/76` automated tests pass under `HF_HUB_OFFLINE=1`; delivered multi-stage `Dockerfile`, full `docker-compose.yml` (Postgres + Qdrant + Alembic + persistent model cache), blue-green `reindex_qdrant.py`, and GitHub Actions CI.

**Verified Results:**
- **13x–21x faster cold start:** `45.89s → 2.14s–3.51s`
- **100% offline test reliability:** `18/63` offline failures → `76/76` passing (`70` zero-download unit/API + `6` local-model integration tests)
- **Independent 8-paper / 20-query RAG evaluation:** Multi-doc `Recall@5` improved from `0.800 → 1.000` and `MRR` from `0.573 → 0.767` with cross-encoder reranking; unanswerable abstention improved from `0.000 → 1.000`; `CitationParser` hit `1.000` precision / `0.000` false-citation rate across 6 adversarial test cases.

**Stack:** Python 3.12+, FastAPI, PostgreSQL 16, SQLAlchemy 2, Alembic, Qdrant, FastEmbed ONNX, CrossEncoder, Google Gemini Interactions API, PyMuPDF, PDF.js, Tailwind CSS, Docker, GitHub Actions.

---

## 2. Fiverr — Gig Description & Packages

**Gig Title:** I will build a secure, citation-grounded RAG AI system with FastAPI and Qdrant

**Overview:**
Need an AI document assistant that actually cites exact pages, isolates each user's files, refuses to hallucinate when answers aren't in the PDF, and ships with Docker & automated tests? I engineer production-ready RAG backends and research workbenches using FastAPI, Qdrant Hybrid Search, PostgreSQL, and Gemini/OpenAI APIs.

**Suggested Tier Structure:**
- **Basic — RAG Core Prototype:** PDF parsing + semantic chunking + hybrid dense/BM25 retrieval in Qdrant + FastAPI `/upload` & `/chat` endpoints with verified page citations and offline pytest suite.
- **Standard — Multi-User Production RAG:** Adds JWT + rotating `HttpOnly` refresh auth, strict per-user SQL/Qdrant tenant isolation, bounded rate limiting, Alembic migrations, `Dockerfile` + `docker-compose.yml`, and bilingual EN/VI web UI.
- **Premium — Full Research Workbench & Eval Suite:** Adds interactive PDF.js evidence highlighting, multi-document comparison tables with safe CSV/Markdown export, blue-green Qdrant reindexing script, and an independent retrieval/abstention/citation evaluation benchmark.

---

## 3. Contra — Project Showcase Narrative

**Headline:** Engineering a Trustworthy Scientific RAG Workbench — From Prototype Pitfalls to Measurable Reliability

**The Story:**
Most RAG demos look impressive until you test them on real failure modes: a two-column PDF merges sections out of order, an unanswerable question returns five random paragraphs, a second user queries another tenant's vectors, or running tests without internet crashes 18 tests on Hugging Face Hub.

For **Corpus (AI Research Assistant)**, I treated scientific trustworthiness and operational resilience as first-class engineering requirements:
1. **Honest Retrieval Evaluation:** Instead of cherry-picking toy queries, I built an independent 8-paper / 20-query suite spanning English hard negatives, pure Vietnamese cross-lingual queries, multi-document synthesis, and unanswerable questions. Benchmarking `bge-small-en-v1.5` against `paraphrase-multilingual-MiniLM-L12-v2` empirically revealed both the `0.000 → 1.000` cross-lingual Recall@5 leap and the hidden pitfall of pairing a multilingual retriever with an English-only cross-encoder.
2. **Evidence You Can Click:** Every verified claim maps back to a real chunk ID and opens directly to the source page inside an authenticated PDF.js viewer with highlighted evidence spans — while unresolved citations are visibly flagged instead of silently hidden.
3. **Production Hygiene:** 13x–21x faster cold starts (`45.89s → 2.14s–3.51s`), `76/76` offline tests passing, strict `owner_id` SQL/Qdrant isolation, atomic refresh-token reuse detection, and zero-downtime blue-green vector reindexing.

---

## 4. LinkedIn — Engineering Launch Post

**Draft Post:**

Most RAG demos work great on happy paths — and break quietly the moment you test edge cases.

Over the past week, I upgraded my open-source **AI Research Assistant (FastAPI + Qdrant + PostgreSQL + Gemini 3.8 Flash)** from a working prototype to a multi-tenant, security-hardened scientific workbench. Here are 4 real engineering lessons backed by numbers:

1. **Lazy imports cut cold start by 13x–21x (`45.89s → 2.14s–3.51s`):**
   A single top-level `from sentence_transformers import CrossEncoder` pulled PyTorch + Transformers on every `import app.main`. Moving ML imports into lazy properties and adding fast TCP prechecks fixed startup latency immediately.

2. **Offline reliability requires explicit cache control (`18/63` failures → `76/76` passing offline):**
   Under `HF_HUB_OFFLINE=1`, FastEmbed still attempted hub metadata checks unless `local_files_only=True` was prioritized against a persistent `MODEL_CACHE_DIR`. Separating fast deterministic unit/API tests (`70` tests) from `@pytest.mark.real_models` (`6` tests) made CI deterministic and 100% network-free.

3. **An honest RAG benchmark should uncover weaknesses, not hide them:**
   On an independent 8-paper / 20-query eval set (hard negatives, multi-doc comparisons, pure Vietnamese queries, and unanswerable questions):
   - Cross-encoder reranking boosted English multi-doc `Recall@5` from `0.800 → 1.000` (`MRR 0.573 → 0.767`)
   - Calibrating a `-6.0` reranker floor lifted unanswerable abstention from `0.000 → 1.000`
   - Switching to `paraphrase-multilingual-MiniLM-L12-v2` raised pure-Vietnamese `Recall@5` from `0.000 → 1.000` — **and** exposed that an English-only cross-encoder drags it right back down to `0.200`. Measuring beats guessing.

4. **Security & scientific integrity belong in the API contract:**
   Strict `owner_id` filtering across SQL + Qdrant + PDF streaming, `scrypt` + rotating `HttpOnly` refresh tokens with atomic reuse revocation, bounded LRU+TTL rate limiting with trusted-proxy CIDR checks, and an interactive PDF.js viewer that highlights the exact verified passage (and flags unresolved citations openly).

Happy to discuss RAG evaluation, FastAPI architecture, or document AI systems — feel free to connect!

`#RAG #AIEngineering #FastAPI #Qdrant #Python #LLM #MachineLearning`
