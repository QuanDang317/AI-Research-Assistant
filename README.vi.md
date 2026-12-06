# AI Research Assistant — Nền tảng RAG Nghiên cứu Khoa học Đa người dùng

> **English Version:** [README.md](./README.md) · **Portfolio Case Studies:** [docs/CASE_STUDY.md](./docs/CASE_STUDY.md)

Hệ thống **Retrieval-Augmented Generation (RAG)** đa người dùng chuyên biệt cho tài liệu khoa học PDF: phân tích bố cục PDF 1/2 cột bằng PyMuPDF, tìm kiếm lai **Dense + Sparse BM25** kết hợp **Reciprocal Rank Fusion (RRF)** và **Cross-Encoder Reranking**, kiểm chứng trích dẫn đến từng đoạn văn bản kèm **PDF.js Evidence Viewer tô sáng bằng chứng**, ma trận đối chiếu đa bài báo (xuất CSV/Markdown) và cô lập dữ liệu chặt chẽ theo từng người dùng trên PostgreSQL và Qdrant.

---

## Ảnh giao diện thực tế

| Đăng nhập đa người dùng (EN/VI) | Hỏi đáp RAG & Kiểm chứng nguồn | Kho lưu trữ 15 bài báo mẫu |
| :---: | :---: | :---: |
| ![Đăng nhập](docs/screenshots/01-auth-signin.png) | ![Hỏi đáp và Kiểm chứng nguồn](docs/screenshots/02-rag-chat-source-inspector.png) | ![Kho tài liệu](docs/screenshots/03-document-library.png) |

---

## Kiến trúc hệ thống

```mermaid
flowchart LR
    subgraph Client["Web SPA (frontend/index.html)"]
        UI["Giao diện EN/VI · 5 khung kéo giãn<br/>DOMPurify + PDF.js Viewer + Xuất CSV/MD"]
    end

    subgraph API["FastAPI Backend (backend/app)"]
        Auth["Xác thực & Bảo mật<br/>scrypt · JWT HS256 · HttpOnly Refresh xoay vòng<br/>Rate Limiter giới hạn LRU+TTL + Trusted Proxy"]
        Ingest["Nạp PDF không chặn Event Loop<br/>PyMuPDF 1/2 cột -> SemanticChunker có giới hạn"]
        Embed["Hybrid Embedder Lazy-Load<br/>FastEmbed ONNX + BM25 (Cache bền vững / Offline)"]
        Retrieve["HybridRetriever<br/>Dense + BM25 -> RRF (k=60) -> Cross-Encoder Rerank"]
        Gen["Gemini 3.8 Flash (Interactions API)<br/>Dự phòng 3.5 Flash-Lite · CitationParser · Faithfulness"]
    end

    subgraph Storage["Kho dữ liệu cô lập theo owner_id"]
        PG[("PostgreSQL 16 (psycopg / psycopg2)<br/>Alembic · Dự phòng SQLite WAL (Dev)")]
        QD[("Qdrant Vector DB<br/>Named Dense + Sparse IDF · Reindex Blue-Green")]
        FS[("Kho PDF cục bộ<br/>Chặn path traversal realpath + commonpath")]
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

## Kết quả nâng cấp thực tế (Trước vs. Sau)

Đo trong cùng môi trường Windows/CPU cục bộ (Python 3.13, `15.88 GB` RAM tổng / `1.88 GB` RAM trống, không gọi paid API):

| Chỉ số | Trước nâng cấp | Sau nâng cấp | Nguyên nhân & Cách xử lý |
| --- | --- | --- | --- |
| **Khởi động lạnh `import app.main`** | `45.89s` *(`sentence_transformers` chiếm 37.85s)* | **`2.14s–3.51s`** *(nhanh hơn 13x–21x)* | Tách lazy-import `fastembed` và `sentence_transformers` vào property; khởi tạo lười `HybridRetriever`. |
| **Pytest chế độ offline (`HF_HUB_OFFLINE=1`)** | `18 / 63` lỗi *(15 failed, 3 errors)* | **`0` lỗi** *(`70` offline unit/API + `6` offline real-model = **`76/76`** pass)* | Ưu tiên `local_files_only=True` + `MODEL_CACHE_DIR` bền vững trong `Embedder`/`Reranker`; tách minh bạch test offline và `@pytest.mark.real_models`. |
| **Driver PostgreSQL & Fallback** | Lỗi `No module named 'psycopg'` → fallback SQLite im lặng | Chuẩn hóa đối xứng **`psycopg` v3 / `psycopg2`** + TCP precheck `0.25s` + fail-fast khi `ALLOW_LOCAL_FALLBACK=false` | Tự động ánh xạ URL PostgreSQL sang driver hiện có (`psycopg` trong Docker/CI hoặc `psycopg2` cục bộ) đồng nhất ở `session.py` và `alembic/env.py` kèm connection pool. |
| **Khả năng từ chối câu không có đáp án (Abstention)** | `0.000` *(trả 5 đoạn không liên quan)* | **`1.000`** *(4/4 câu ngoài dữ liệu trả 0 đoạn)* | Bổ sung ngưỡng `RERANK_MIN_RELEVANCE_SCORE` (`-6.0`) lọc điểm rerank thấp (`-8.43` đến `-11.02`). |
| **Rate Limiter & Trusted Proxy** | `defaultdict` không giới hạn bộ nhớ | `OrderedDict` giới hạn `10.000` khóa (LRU + dọn TTL) + lọc `X-Forwarded-For` theo `TRUSTED_PROXIES` CIDR | Ngăn tràn RAM và chống giả mạo IP từ client không tin cậy. |
| **Docker & Dọn mã chết** | Thiếu `Dockerfile`, CDN chưa ghim, còn scaffold Next.js chết | `Dockerfile` multi-stage + `docker-compose.yml` có healthcheck, ghim 100% CDN, xóa `frontend/package.json` & `frontend/src/` | Triển khai đồng bộ 1 lệnh, không còn cấu trúc thừa gây nhiễu. |

---

## Đánh giá RAG độc lập đa tài liệu

Script `backend/scripts/evaluate_rag.py` sử dụng tập đánh giá hoàn toàn độc lập ([`backend/eval/eval_dataset.json`](backend/eval/eval_dataset.json), tách biệt khỏi 15 bài báo mẫu): **8 bài báo học thuật, 28 chunks, 20 truy vấn** (`6` câu tiếng Anh kèm hard negatives, `5` câu thuần tiếng Việt không chứa từ khóa tiếng Anh, `5` câu so sánh đa tài liệu cần 2 bài báo/câu, và `4` câu ngoài tập dữ liệu để đo abstention).

| Cấu hình mô hình | Tổng thể `R@5 / Hit@5 / MRR / nDCG@5` | Tiếng Anh (`n=6`) | Thuần Việt (`n=5`) | Đa tài liệu (`n=5`) | Embed `p50` | Peak RSS |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`BAAI/bge-small-en-v1.5`** *(384d, 67 MB, mặc định)* — Hybrid RRF | `0.625 / 0.688 / 0.492 / 0.523` | `1.000 / 1.000 / 0.833 / 0.877` | `0.000 / 0.000 / 0.000 / 0.000` | `0.800 / 1.000 / 0.573 / 0.623` | `25.1 ms` | `935 MB` |
| **`BAAI/bge-small-en-v1.5`** — Hybrid + EN Cross-Encoder | **`0.688 / 0.688 / 0.583 / 0.609`** | **`1.000 / 1.000 / 0.917 / 0.939`** | `0.000 / 0.000 / 0.000 / 0.000` | **`1.000 / 1.000 / 0.767 / 0.823`** | `25.1 ms` *(+524 ms)* | `935 MB` |
| **`paraphrase-multilingual-MiniLM-L12-v2`** *(384d, 220 MB)* — Hybrid RRF | **`1.000 / 1.000 / 0.714 / 0.790`** | **`1.000 / 1.000 / 0.917 / 0.939`** | **`1.000 / 1.000 / 0.567 / 0.679`** | **`1.000 / 1.000 / 0.617 / 0.723`** | `33.9 ms` | `1,371 MB` |
| **`paraphrase-multilingual-MiniLM-L12-v2`** — Hybrid + EN Cross-Encoder | `0.750 / 0.750 / 0.604 / 0.640` | `1.000 / 1.000 / 0.917 / 0.939` | **`0.200 / 0.200 / 0.067 / 0.100`** | **`1.000 / 1.000 / 0.767 / 0.823`** | `33.9 ms` *(+549 ms)* | `1,371 MB` |

- **Độ chính xác trích dẫn (`CitationParser`):** `6/6` ca đạt (`Precision=1.000`, `Recall=1.000`, `False-Citation-Rate=0.000`).
- **Kiểm định `Faithfulness`:** `5/5` trạng thái hoạt động trung thực (`Not Applicable`, `Extractive Fallback`, `Grounded`, `Abstained`, `Unverified`).
- **Lý do giữ `BAAI/bge-small-en-v1.5` làm mặc định thay vì `BAAI/bge-m3`:** `BAAI/bge-m3` (~2.27 GB) vượt ngưỡng RAM trống cục bộ (`1.88 GB` trên máy CPU). Khi cần truy vấn đa ngôn ngữ, hệ thống hỗ trợ chuyển sang `paraphrase-multilingual-MiniLM-L12-v2` (384d, 220 MB) kèm reindex an toàn không làm hỏng collection cũ qua `backend/scripts/reindex_qdrant.py`, đồng thời lưu ý cần ghép với reranker đa ngôn ngữ hoặc dịch truy vấn vì `ms-marco-MiniLM-L-6-v2` chỉ tối ưu cho tiếng Anh.

---

## Cài đặt & Khởi chạy nhanh

### Cách 1: Docker Compose (Khuyến nghị triển khai)

```bash
cp .env.example .env
# Đặt JWT_SECRET_KEY (>= 32 ký tự) trong .env; có thể thêm GEMINI_API_KEY để bật tổng hợp LLM
docker compose up -d --build
```

### Cách 2: Chạy cục bộ trên Windows / Python

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend/requirements.txt
cp .env.example .env

# Chạy Alembic migration
cd backend
..\.venv\Scripts\python.exe -m alembic upgrade head
cd ..

# Tùy chọn: tạo tài khoản demo cục bộ (demo@research.local / DemoResearch#2026) kèm 15 bài báo mẫu
.\.venv\Scripts\python.exe backend/scripts/seed_papers.py

# Khởi động nhanh bằng start.bat hoặc uvicorn
.\start.bat
```

- **Ứng dụng Web:** http://127.0.0.1:8000/app *(hỗ trợ chuyển nhanh EN/VI, Dark/Light, kéo giãn 5 khung và phím tắt `1`/`2`/`3`)*
- **Tài liệu Swagger:** http://127.0.0.1:8000/docs
- **Readiness Probe:** http://127.0.0.1:8000/ready

### Đổi mô hình Embedding & Reindex an toàn (Blue-Green)

```powershell
.\.venv\Scripts\python.exe backend/scripts/reindex_qdrant.py --dry-run
.\.venv\Scripts\python.exe backend/scripts/reindex_qdrant.py
```

---

## Kiểm thử & Giới hạn hiện tại

```powershell
$env:PYTHONPATH = "backend"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
.\.venv\Scripts\python.exe -m pytest backend/tests/ -v -m "not real_models"
.\.venv\Scripts\python.exe -m pytest backend/tests/ -v -m real_models
```

- **Giới hạn ghi nhận trung thực:** (1) `docker compose config --quiet` đã kiểm chứng hợp lệ, nhưng `docker compose up --build` chưa chạy trực tiếp trên máy hiện tại do Docker Desktop daemon đang tắt; (2) Cross-Encoder mặc định chỉ tối ưu tiếng Anh nên giảm điểm với truy vấn thuần Việt nếu không dùng dịch truy vấn/reranker đa ngôn ngữ; (3) Rate limiter in-memory phù hợp 1 process, cần chuyển sang Redis khi scale nhiều replica; (4) Chưa hỗ trợ OCR cho PDF scan dạng ảnh (được gắn rõ `status="no_text"`).
