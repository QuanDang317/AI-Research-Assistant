# AI Research Assistant — Multi-Tenant Scientific RAG Platform

> **Tiếng Việt:** [README.vi.md](./README.vi.md) · **Portfolio Case Studies:** [docs/CASE_STUDY.md](./docs/CASE_STUDY.md)

A production-oriented, multi-tenant **Retrieval-Augmented Generation (RAG)** workbench built for scientific literature: adaptive two-column/single-column PDF parsing, hybrid dense + sparse BM25 retrieval with Reciprocal Rank Fusion (RRF), cross-encoder reranking with abstention calibration, claim-level citation verification, interactive PDF.js evidence span highlighting, cross-paper comparison tables with CSV/Markdown export, and strict tenant isolation across PostgreSQL and Qdrant.

---

## Live UI Screenshots

| Multi-User Sign-In (EN/VI Toggle) | Grounded Q&A + Source Inspector | Document Library (15 Papers) |
| :---: | :---: | :---: |
| ![Research Workspace Sign-In](docs/screenshots/01-auth-signin.png) | ![Grounded Q&A and Source Inspector](docs/screenshots/02-rag-chat-source-inspector.png) | ![Scientific Paper Repository](docs/screenshots/03-document-library.png) |

---

## System Architecture

```mermaid
flowchart LR
    subgraph Client["Web SPA (frontend/index.html)"]
        UI["EN/VI UI · Resizable Panels<br/>DOMPurify + PDF.js Viewer + CSV/MD Export"]
    end

    subgraph API["FastAPI Backend (backend/app)"]
        Auth["Auth & Security<br/>scrypt · HS256 JWT · Rotating HttpOnly Cookie<br/>Bounded LRU+TTL Rate Limiter + Trusted Proxy"]
        Ingest["Non-Blocking Ingestion<br/>PyMuPDF 1/2-Col Parser -> Bounded SemanticChunker"]
        Embed["Lazy Hybrid Embedder<br/>FastEmbed ONNX + BM25 (Persistent Cache / Offline)"]
        Retrieve["HybridRetriever<br/>Dense + BM25 -> RRF (k=60) -> Cross-Encoder Rerank"]
        Gen["Gemini 3.8 Flash (Interactions API)<br/>3.5 Flash-Lite Failover · CitationParser · Faithfulness"]
    end

    subgraph Storage["Multi-Tenant Storage (owner_id scoped)"]
        PG[("PostgreSQL 16 (psycopg / psycopg2)<br/>Alembic · SQLite WAL Fallback (Dev)")]
        QD[("Qdrant Vector DB<br/>Named Dense + Sparse IDF · Blue-Green Reindex")]
        FS[("Isolated PDF Store<br/>realpath + commonpath Guard")]
    end

    UI -->|"Bearer JWT (RAM) + HttpOnly Cookie"| Auth
    UI --> Ingest
    UI --> Retrieve
    Ingest --> Embed
    Ingest --> FS
    Embed --> QD
    Ingest --> PG
    Retrieve --> QD
    Retrieve --> Gen
    Gen --> PG
    Gen --> UI
```

---

## Verified Engineering Improvements (Before vs. After)

All measurements were executed in the same local Windows/CPU environment (Python 3.13, `15.88 GB` total / `1.88 GB` free RAM, zero paid API calls):

| Metric | Before | After | Root Cause & Engineering Fix |
| --- | --- | --- | --- |
| **Cold `import app.main`** | `45.89s` *(37.85s from eager `sentence_transformers`)* | **`2.14s–3.51s`** *(13x–21x faster)* | Moved `fastembed` & `sentence_transformers` imports inside lazy properties; made `HybridRetriever` dependencies lazy. |
| **Offline `pytest` (`HF_HUB_OFFLINE=1`)** | `18 / 63` failures *(15 failed, 3 errors)* | **`0` failures** *(`70` offline unit/API + `6` offline real-model = **`76/76`** passed)* | Added `local_files_only=True` priority + persistent `MODEL_CACHE_DIR` discovery in `Embedder`/`Reranker`; split fast deterministic offline suite from `@pytest.mark.real_models`. |
| **PostgreSQL Driver & Fallback** | `No module named 'psycopg'` → silent SQLite fallback | Symmetric **`psycopg` v3 / `psycopg2`** URL normalization + `0.25s` TCP precheck + strict fail-fast when `ALLOW_LOCAL_FALLBACK=false` | Normalized `postgres://`, `postgresql://`, `postgresql+psycopg://`, and `postgresql+psycopg2://` against whichever installed driver is present (`session.py` & `alembic/env.py`) + real connection pooling. |
| **Abstention on Unanswerable Queries** | `0.000` *(returned 5 irrelevant chunks on every OOD query)* | **`1.000`** *(4/4 unanswerable queries returned 0 chunks)* | Added configurable `RERANK_MIN_RELEVANCE_SCORE` (`-6.0`) filtering out-of-domain chunks (`-8.43` to `-11.02` scores). |
| **Rate Limiter Memory & Proxy Spoofing** | Unbounded `defaultdict`, trusted no proxy config | Bounded `OrderedDict` (`max_keys=10,000` LRU + TTL sweep) + CIDR `TRUSTED_PROXIES` right-to-left `X-Forwarded-For` parser | Prevents memory exhaustion under random IP floods and blocks spoofed `X-Forwarded-For` headers from untrusted peers. |
| **CDN & Container Readiness** | Unpinned Tailwind/Lucide CDNs, no `Dockerfile`, dead Next.js scaffold | All CDNs pinned (`3.4.17`, `0.460.0`, `12.0.2`, `3.1.6`, `3.11.174`), multi-stage `Dockerfile` + full `docker-compose.yml` healthchecks, dead scaffold removed | Eliminates unpinned supply-chain drift and enables single-command containerized deployment. |

---

## Independent Multi-Document RAG Evaluation

To avoid inflated scores on toy data, `backend/scripts/evaluate_rag.py` evaluates against an **independent evaluation dataset** ([`backend/eval/eval_dataset.json`](backend/eval/eval_dataset.json)) completely separate from the 15 demo papers: **8 synthetic academic papers, 28 chunks, 20 queries** (`6` English single-doc with hard negatives, `5` pure-Vietnamese cross-lingual queries with **zero English terms**, `5` multi-document comparison queries requiring 2 papers each, and `4` unanswerable out-of-corpus queries).

Reproduce locally (isolated `:memory:` Qdrant, zero live DB mutation, zero paid API calls):

```powershell
$env:PYTHONPATH = "backend"
.\.venv\Scripts\python.exe backend/scripts/evaluate_rag.py
```

### 1. Model Comparison & Retrieval Breakdown (`candidates_k=12`, `top_k=5`)

| Dense Model & Config | Overall `R@5 / Hit@5 / MRR / nDCG@5` | English Single (`n=6`) | Pure Vietnamese (`n=5`, 0 EN terms) | Multi-Doc (`n=5`, 2 papers/q) | Embed `p50` | Peak RSS |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BAAI/bge-small-en-v1.5`** *(384d, 67 MB, default)* — Dense Only | `0.594 / 0.625 / 0.464 / 0.491` | `1.000 / 1.000 / 0.806 / 0.855` | `0.000 / 0.000 / 0.000 / 0.000` | `0.700 / 0.800 / 0.517 / 0.545` | `25.1 ms` | `935 MB` |
| **`BAAI/bge-small-en-v1.5`** — Sparse Only (`Qdrant/bm25`) | `0.594 / 0.625 / 0.594 / 0.577` | `1.000 / 1.000 / 1.000 / 1.000` | `0.000 / 0.000 / 0.000 / 0.000` | `0.700 / 0.800 / 0.700 / 0.645` | — | `935 MB` |
| **`BAAI/bge-small-en-v1.5`** — Hybrid RRF (`k=60`) | `0.625 / 0.688 / 0.492 / 0.523` | `1.000 / 1.000 / 0.833 / 0.877` | `0.000 / 0.000 / 0.000 / 0.000` | `0.800 / 1.000 / 0.573 / 0.623` | `25.1 ms` | `935 MB` |
| **`BAAI/bge-small-en-v1.5`** — Hybrid + EN Cross-Encoder | **`0.688 / 0.688 / 0.583 / 0.609`** | **`1.000 / 1.000 / 0.917 / 0.939`** | `0.000 / 0.000 / 0.000 / 0.000` | **`1.000 / 1.000 / 0.767 / 0.823`** | `25.1 ms` *(+524 ms rerank)* | `935 MB` |
| **`paraphrase-multilingual-MiniLM-L12-v2`** *(384d, 220 MB)* — Dense Only | `1.000 / 1.000 / 0.745 / 0.799` | `1.000 / 1.000 / 0.889 / 0.917` | **`1.000 / 1.000 / 0.667 / 0.752`** | `1.000 / 1.000 / 0.650 / 0.704` | `33.9 ms` | `1,371 MB` |
| **`paraphrase-multilingual-MiniLM-L12-v2`** — Hybrid RRF (`k=60`) | **`1.000 / 1.000 / 0.714 / 0.790`** | **`1.000 / 1.000 / 0.917 / 0.939`** | **`1.000 / 1.000 / 0.567 / 0.679`** | **`1.000 / 1.000 / 0.617 / 0.723`** | `33.9 ms` | `1,371 MB` |
| **`paraphrase-multilingual-MiniLM-L12-v2`** — Hybrid + **EN-only** Cross-Encoder | `0.750 / 0.750 / 0.604 / 0.640` | `1.000 / 1.000 / 0.917 / 0.939` | **`0.200 / 0.200 / 0.067 / 0.100`** *(degraded)* | **`1.000 / 1.000 / 0.767 / 0.823`** | `33.9 ms` *(+549 ms rerank)* | `1,371 MB` |

### 2. Grounding, Abstention & Key Architectural Findings

- **Reranker Execution Verified:** `rerank_applied=True` on `16/16` answerable queries (`15/16` rank changes vs. RRF), boosting multi-document `Recall@5` from `0.800 → 1.000` and `MRR` from `0.573 → 0.767` on English queries.
- **Abstention Calibration (`4` unanswerable queries):** `0.000` without threshold → **`1.000`** with `RERANK_MIN_RELEVANCE_SCORE=-6.0` (observed OOD scores: `-8.43` to `-11.02`).
- **Citation Correctness (`6` adversarial cases):** `6/6` passed (`Precision=1.000`, `Recall=1.000`, `False-Citation-Rate=0.000`, `Unresolved-Detection=1.000`) covering exact match, multi-chunk same-section, ambiguous similar titles, wrong page rejection, uncited answer refusal, and cross-paper tie rejection.
- **Faithfulness Classification (`5` states):** `5/5` verified (`Not Applicable`, `Extractive Fallback`, `Grounded`, `Abstained`, `Unverified`).
- **Why `BAAI/bge-small-en-v1.5` remains the default over `BAAI/bge-m3`:**
  - `BAAI/bge-m3` (1024d, ~2.27 GB ONNX/PyTorch weights) exceeds the `1.88 GB` free RAM budget on CPU-only developer hosts and is not bundled as a default FastEmbed ONNX preset.
  - `paraphrase-multilingual-MiniLM-L12-v2` (384d, 220 MB) solves pure-Vietnamese cross-lingual retrieval (`Recall@5: 0.000 → 1.000`), **but** our benchmark exposed a real production pitfall: pairing a multilingual retriever with an **English-only Cross-Encoder** (`ms-marco-MiniLM-L-6-v2`) collapses pure-Vietnamese `Recall@5` back to `0.200`. For pure multilingual deployments without LLM query translation, pair `paraphrase-multilingual-MiniLM-L12-v2` with a multilingual reranker (e.g. `BAAI/bge-reranker-v2-m3`) and migrate vectors safely via `backend/scripts/reindex_qdrant.py`.

---

## Safe Embedding Model Switching & Blue-Green Reindexing

Changing `DENSE_EMBEDDING_MODEL` or `DENSE_EMBEDDING_DIM` never silently corrupts or drops an existing Qdrant collection (`init_qdrant_collection` raises a clear `ValueError` on mismatch). Use the zero-downtime blue-green reindex script:

```powershell
# Preview target versioned collection and ready chunk count
.\.venv\Scripts\python.exe backend/scripts/reindex_qdrant.py --dry-run

# Build versioned collection (e.g. papers__sentence_transformers_paraphrase_multilingual_minilm_l12_v2_384d),
# verify points_count == expected_chunks, and atomically swap Qdrant alias
.\.venv\Scripts\python.exe backend/scripts/reindex_qdrant.py
```

---

## API Reference

| Group | Method & Path | Auth | Purpose |
| --- | --- | :---: | --- |
| **Auth** | `POST /api/v1/auth/register` | Public *(rate-limited)* | Register user (`scrypt`), issue JWT + rotating `HttpOnly` refresh cookie |
| **Auth** | `POST /api/v1/auth/login` | Public *(rate-limited + lockout `423`)* | Authenticate with constant-time dummy check on missing email |
| **Auth** | `POST /api/v1/auth/refresh` | `HttpOnly` cookie | Atomic token rotation with family-wide reuse revocation (`401`) |
| **Auth** | `POST /api/v1/auth/logout` · `/logout-all` | Cookie / Bearer | Revoke current session or all active refresh token families |
| **Auth** | `GET /api/v1/auth/me` | Bearer | Current authenticated user profile |
| **Papers** | `POST /api/v1/papers/upload` | Bearer *(rate-limited)* | Non-blocking streamed PDF upload (<=25 MB, `%PDF-` magic check), parse, chunk, index |
| **Papers** | `POST /api/v1/papers/seed-samples` | Bearer *(rate-limited)* | Populate 15 multi-page sample papers (`~0.08s` with warm cache) into caller's isolated workspace |
| **Papers** | `GET /api/v1/papers` · `/{id}` · `/{id}/chunks` | Bearer | Owner-scoped listing (paginated), metadata (no host `file_path`), and chunks |
| **Papers** | `GET /api/v1/papers/{id}/file` | Bearer | Owner-scoped PDF stream (`realpath` + `commonpath` guard, `Cache-Control: private, no-store`) |
| **Papers** | `POST /api/v1/papers/{id}/reindex` · `DELETE /{id}` | Bearer | Idempotent re-indexing and Qdrant-first consistent deletion |
| **Search** | `POST /api/v1/search` | Bearer *(rate-limited)* | Owner-scoped Hybrid Dense+BM25 + RRF + Rerank search (supports multi-query & metadata filters) |
| **Chat** | `POST /api/v1/chat` | Bearer *(rate-limited)* | Multi-turn RAG Q&A with verified `citations`, `retrieved_sources`, `unresolved_citations`, `faithfulness`, `model_used` |
| **Chat** | `GET /api/v1/conversations` · `/{id}` · `DELETE /{id}` | Bearer | Owner-scoped conversation history management |
| **Compare** | `POST /api/v1/compare` | Bearer *(rate-limited)* | Multi-paper matrix (2–10 distinct owned papers) with structured JSON output and honest `"insufficient_evidence"` handling |
| **Ops** | `GET /health` · `GET /ready` | Public | Liveness summary and strict DB/Qdrant readiness probe (`503` when unhealthy) |

---

## Quickstart & Demo Workflow

### Option 1: Docker Compose (Recommended for Staging / Production)

Runs PostgreSQL 16, Qdrant (`v1.13.4`), Alembic migrations, persistent model cache volume, and FastAPI in one command (`ALLOW_LOCAL_FALLBACK=false`):

```bash
cp .env.example .env
# Required for Docker Compose: set JWT_SECRET_KEY (>= 32 chars) in .env
# Optional: set GEMINI_API_KEY in .env for LLM synthesis (extractive citation fallback works without it)
docker compose up -d --build
```

Verify configuration & health:

```bash
docker compose config --quiet
docker compose ps
curl http://127.0.0.1:8000/ready
```

### Option 2: Local Setup (Windows / macOS / Linux — No Docker Required)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
cp .env.example .env

# Run migrations against root data/research.db (auto-resolved via PROJECT_ROOT)
cd backend
..\.venv\Scripts\python.exe -m alembic upgrade head
cd ..

# Optional: seed local demo account (demo@research.local / DemoResearch#2026) with 15 multi-page papers
.\.venv\Scripts\python.exe backend/scripts/seed_papers.py

# Launch (or double-click start.bat on Windows)
$env:PYTHONPATH = "backend"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000 --reload
```

### 3-Minute Demo Workflow

1. Open **http://127.0.0.1:8000/app** (toggle **EN / VI** or **Dark / Light** in the header).
2. Sign in with the local demo account (or register a new isolated account and click **Load 15 Samples** in **Document Library**).
3. Ask a cross-paper research question in **Research Q&A** → inspect the grounded answer, faithfulness badge, and unresolved citation warnings.
4. Click any inline citation chip → verify the passage in **Source Inspector** → click **Open Original PDF (Page X)** to jump to the exact page with amber evidence span highlights.
5. Switch to **Comparison Matrix** (`3` key) → select 2–4 papers → generate the structured comparison table and export to **CSV (Excel)** or **Markdown (.md)**.

---

## Testing & CI

Tests are transparently separated between **zero-network deterministic offline regression tests** and **offline real-model integration tests** (`pytest.ini` markers):

```powershell
$env:PYTHONPATH = "backend"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"

# 1. Pure offline regression suite (70 tests — runs in CI with zero model downloads)
.\.venv\Scripts\python.exe -m pytest backend/tests/ -v -m "not real_models"

# 2. Offline real-model suite (6 tests — exercises cached FastEmbed ONNX + CrossEncoder + E2E PDF->Citation)
.\.venv\Scripts\python.exe -m pytest backend/tests/ -v -m real_models
```

GitHub Actions ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs on every push/PR:
- Python AST syntax check across `backend/`
- Alembic migration round-trip (`upgrade head` → `downgrade base` → `upgrade head`)
- Offline regression suite (`HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 pytest -m "not real_models"`)
- `docker compose config --quiet` schema validation
- Frontend security check (0 inline `on*=` attributes, 0 `insertAdjacentHTML`, 0 unpinned `@latest` or bare CDN URLs, `node --check` on all inline scripts)

---

## Security Posture

- **Authentication:** `hashlib.scrypt` (`n=16384, r=8, p=1`), timing-safe `verify_dummy_password`, max 128-char login/register password bound, HS256 JWT (`iss`, `aud`, `jti`, `exp`, 15 min TTL, stored strictly in JS memory — never `localStorage`), `HttpOnly`/`SameSite=Lax` rotating refresh cookie with atomic DB claim and family-wide reuse revocation, 5-attempt account lockout (`423`).
- **Tenant Isolation:** Every SQL query, Qdrant filter (`owner_id`), reindex, deletion, and PDF file stream (`/file` with `realpath` + `commonpath` traversal check) strictly enforces `owner_id == current_user.id` and returns `404` for cross-tenant IDs.
- **Abuse & Injection Defenses:** Bounded LRU+TTL rate limiter (`max_keys=10,000`) with CIDR `TRUSTED_PROXIES`, strict CSP + Security Headers, `DOMPurify` + offline `DOMParser` allowlist sanitizer, XML delimiters with closing-tag escaping against indirect prompt injection, CSV formula-injection neutralization, and DSN password redaction in logs.

---

## Known Limitations & Trade-offs

1. **Docker Daemon Verification on Local Windows Host:** `docker compose config --quiet` and `Dockerfile` / `docker-entrypoint.sh` syntax & LF line endings are verified, while live `docker compose up --build` could not be executed in this audit session because Docker Desktop Linux Engine daemon was stopped on the host machine.
2. **English-Only Cross-Encoder on Pure Non-English Queries:** As measured in our benchmark, `cross-encoder/ms-marco-MiniLM-L-6-v2` significantly improves English single-doc and multi-doc ranking but degrades pure-Vietnamese queries (`Recall@5` drops from `1.000` to `0.200`). Use LLM query translation or swap `RERANKER_MODEL_NAME` to a multilingual reranker for pure non-English deployments.
3. **Single-Process Rate Limiter:** The bounded in-memory `RateLimiter` protects single-instance deployments; horizontal multi-replica deployments should front FastAPI with Redis-backed rate limiting or an API gateway.
4. **Scanned Image PDFs:** PDFs without an embedded text layer are cleanly flagged as `status="no_text"` (never falsely marked `ready`), rather than running OCR.
5. **Small Synthetic Evaluation Corpus:** `eval_dataset.json` (8 papers, 28 chunks, 20 queries) is an independent regression benchmark that surfaces real failure modes (multilingual gap, unanswerable abstention, multi-doc recall), not a substitute for domain-specific human-annotated benchmarks (e.g. BEIR / PubMedQA).
