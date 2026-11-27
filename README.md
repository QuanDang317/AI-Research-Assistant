# 🔬 AI Research Assistant — Advanced Scientific RAG Platform

> **Hệ thống AI Trợ lý Nghiên cứu Khoa học Thông minh** — Đọc, phân tích, lập chỉ mục và trả lời câu hỏi chuyên sâu từ hàng trăm bài báo khoa học (PDF) với trích dẫn chuẩn xác từng mục và trang, loại bỏ triệt để ảo giác (*hallucination*).

---

## 📋 Mục lục

1. [Tổng quan & Điểm nổi bật](#-tổng-quan--điểm-nổi-bật)
2. [Kiến trúc hệ thống (Architecture)](#-kiến-trúc-hệ-thống)
3. [Tech Stack](#-tech-stack)
4. [Hướng dẫn cài đặt & Chạy ứng dụng](#-hướng-dẫn-cài-đặt--chạy-ứng-dụng)
5. [Trải nghiệm Giao diện Người dùng (Web UI)](#-trải-nghiệm-giao-diện-người-dùng-web-ui)
6. [Danh mục API Endpoints](#-danh-mục-api-endpoints)
7. [Đánh giá chất lượng (RAG Benchmark)](#-đánh-giá-chất-lượng-rag-benchmark)
8. [Cấu trúc thư mục dự án](#-cấu-trúc-thư-mục-dự-án)

---

## 🌟 Tổng quan & Điểm nổi bật

Khác biệt với các ứng dụng RAG thông thường (*Naive RAG*), **AI Research Assistant** được thiết kế chuyên biệt cho các thách thức đặc thù của tài liệu khoa học:

* **Bóc tách PDF chuẩn học thuật**: Xử lý định dạng **2 cột (two-column layout)**, lọc bỏ header/footer/số trang gây nhiễu, nhận diện cấu trúc tiêu đề, tác giả, abstract và các phần (*Methodology, Results, Discussion*).
* **Semantic Chunking**: Phân đoạn nội dung theo ranh giới đoạn văn và section khoa học, kết hợp **sliding overlap** để không làm đứt đoạn mạch ý nghĩa.
* **Hybrid Search (Dense + Sparse BM25)**: Đồng thời sinh vector ngữ nghĩa sâu (BGE-M3 / BGE-Small) và vector từ khóa (Qdrant BM25) để tìm đúng cả khái niệm trừu tượng lẫn thuật ngữ kỹ thuật chính xác.
* **Reciprocal Rank Fusion (RRF)**: Hợp nhất thứ hạng đa nguồn với hệ số $k = 60$, triệt tiêu độ lệch điểm số giữa các hệ thống truy vấn.
* **Cross-Encoder Reranking**: Chấm điểm cặp `(query, document)` trực tiếp qua mô hình Cross-Encoder để lọc từ Top 20 xuống Top 5 tinh hoa nhất.
* **Grounded Citations & PDF Evidence Viewer**: Tự động sinh trích dẫn chuẩn `[Tên bài báo, Section, Trang X]`, nhấp để mở trình xem **PDF.js Evidence Viewer** kèm **Span Highlight** đoạn trích trực tiếp trên trang PDF gốc (`GET /api/v1/papers/{id}/file`).
* **Bảng so sánh đa bài báo (Comparison Table & Export)**: Tự động trích xuất và tổng hợp bảng đối chiếu *Phương pháp, Dataset, Metric đánh giá, Kết quả* giữa nhiều nghiên cứu, hỗ trợ xuất báo cáo **CSV** và **Markdown**.
* **Multi-User Authentication & Bảo mật**: Đăng ký/đăng nhập đa người dùng với mật khẩu băm `scrypt`, **JWT HS256** access token + **HttpOnly rotating refresh token** (có phát hiện tái sử dụng và thu hồi toàn bộ token family), khóa tài khoản sau 5 lần sai (`423`), giới hạn tốc độ xác thực (`429` + `Retry-After`), cô lập dữ liệu tuyệt đối theo `owner_id` (cả SQL và Qdrant), cùng HTTP Security Headers & CSP.
* **Kho 15 bài báo mẫu đa trang & Tài khoản Demo**: Tích hợp sẵn 15 bài báo học thuật 2 trang hoàn chỉnh (120 chunks) qua script CLI hoặc nút đồng bộ 1-click ngay trên UI.
* **Giao diện hiện đại (Dark / Light Mode)**: Hỗ trợ chuyển đổi giao diện nền tối sang trọng, kèm bộ thanh tra nguồn trích dẫn và quản lý tài liệu trực quan.

---

## 🏛️ Kiến trúc hệ thống

```mermaid
flowchart TD
    subgraph Ingestion["1. Ingestion Pipeline"]
        PDF["PDF File (Upload)"] --> Parser["PDFParser (2-Column & Layout)"]
        Parser --> Chunker["SemanticChunker (Section & Overlap)"]
        Chunker --> Embedder["Hybrid Embedder (Dense + BM25)"]
        Embedder --> QdrantDB[("Qdrant Vector DB")]
        Embedder --> RelDB[("PostgreSQL / SQLite")]
    end

    subgraph Retrieval["2. Advanced Retrieval Pipeline"]
        Query["User Query"] --> QP["QueryProcessor (Expansion)"]
        QP --> DenseSearch["Dense Semantic Search"]
        QP --> SparseSearch["Sparse BM25 Search"]
        DenseSearch --> RRF["Reciprocal Rank Fusion (RRF)"]
        SparseSearch --> RRF
        RRF --> Reranker["Cross-Encoder Reranker"]
        Reranker --> TopK["Top 5 Chunks"]
    end

    subgraph Generation["3. Generation & Grounding"]
        TopK --> Gen["Gemini LLM (Prompt Constraints)"]
        Gen --> CitParser["CitationParser & Grounding"]
        CitParser --> Answer["Grounded Answer + Citations"]
    end
```

---

## 🛠️ Tech Stack

| Thành phần | Công nghệ | Vai trò & Lý do lựa chọn |
|---|---|---|
| **LLM Engine** | Google Gemini (`gemini-3.8-flash` + `gemini-3.5-flash-lite` fallback via Gemini Interactions API) | Hỗ trợ context siêu dài, suy luận logic xuất sắc, tự động failover khi gặp lỗi tạm thời (503/429/timeout) |
| **Embedding** | BGE (ONNX Runtime qua FastEmbed) | Sinh cả Dense vector và Sparse BM25 vector, tốc độ cực nhanh trên CPU |
| **Reranker** | Cross-Encoder (Sentence-Transformers) | Đánh giá tương quan ngữ nghĩa sâu câu hỏi - văn bản |
| **Vector DB** | Qdrant | Hỗ trợ native Hybrid Search (Dense + Sparse), filtering mạnh mẽ |
| **Relational DB** | PostgreSQL 16 / SQLite Fallback | Quản lý metadata, session hội thoại, lịch sử tin nhắn |
| **Backend API** | FastAPI (Python 3.13) | Async I/O hiệu năng cao, tự động sinh OpenAPI Swagger Docs |
| **PDF Processing**| PyMuPDF (fitz) | Trích xuất text tọa độ bbox, xử lý 2 cột tốc độ mili-giây |
| **Frontend** | HTML5, Tailwind CSS, Lucide Icons, Next.js Scaffold | Giao diện Dark/Light mode, Citation Inspector, Drag & Drop uploader |

---

## 🚀 Hướng dẫn cài đặt & Chạy ứng dụng

### 1. Yêu cầu tiên quyết
- **Python**: $\ge 3.10$ (Đã kiểm thử tối ưu trên Python 3.13).
- **Docker & Docker Compose** (Tùy chọn, để chạy PostgreSQL & Qdrant; hệ thống có sẵn cơ chế auto-fallback in-memory/SQLite để chạy độc lập).

### 2. Cài đặt môi trường

Mở PowerShell tại thư mục dự án:

```powershell
# Tạo môi trường ảo
python -m venv .venv

# Kích hoạt môi trường ảo
.\.venv\Scripts\Activate.ps1

# Cài đặt các thư viện cần thiết (đã bao gồm fastembed và sentence-transformers)
pip install -r backend/requirements.txt
```

### 3. Cấu hình biến môi trường (`.env`)

Sao chép từ file mẫu:
```powershell
cp .env.example .env
```
Mở file `.env` và điền khóa API của bạn:
```ini
GEMINI_API_KEY=your_gemini_api_key_here
```

### 4. (Tùy chọn) Khởi động Hạ tầng Docker & Chạy Alembic Migrations

```powershell
docker compose up -d
```

Khởi tạo / cập nhật schema cơ sở dữ liệu bằng Alembic (áp dụng cho cả PostgreSQL và SQLite; `backend/alembic/env.py` tự động trỏ fallback SQLite về `data/research.db` ở thư mục gốc ngay cả khi chạy từ `backend/`):
```powershell
cd backend
..\.venv\Scripts\python.exe -m alembic upgrade head
cd ..
```

### 5. Nạp Kho 15 Bài báo Mẫu & Tài khoản Demo (Local Demo Only)

```powershell
.\.venv\Scripts\python.exe backend/scripts/seed_papers.py
```
- **Tài khoản Demo (chỉ dùng cho môi trường demo cục bộ)**: `demo@research.local` / `DemoResearch#2026`
- Lệnh trên nạp **15 bài báo khoa học đa trang** (`status="ready"`, 120 semantic chunks) vào `data/research.db` và lưu PDF tại `data/papers/`.
- Ngoài ra, bất kỳ người dùng mới đăng ký nào cũng có thể bấm nút nạp thư viện mẫu **1-click** trên giao diện Web UI (gọi `POST /api/v1/papers/seed-samples`) để đồng bộ bản sao cô lập riêng cho tài khoản của mình.

### 6. Khởi chạy Ứng dụng Backend & Web UI

```powershell
$env:PYTHONPATH="backend"
.\.venv\Scripts\uvicorn.exe app.main:app --reload --port 8000
```

Sau khi server khởi động:
- 🌐 **Giao diện Web App**: [http://localhost:8000/app](http://localhost:8000/app) (hoặc [http://localhost:8000](http://localhost:8000))
- 📖 **Tài liệu API Swagger**: [http://localhost:8000/docs](http://localhost:8000/docs)

---

## 💻 Trải nghiệm Giao diện Người dùng (Web UI)

Giao diện người dùng được tích hợp sẵn với chế độ **Nền đen (Dark Mode)** mặc định sang trọng và nút chuyển đổi giao diện linh hoạt:

1. **Tab Hỏi đáp & Nghiên cứu (Chat & Q&A)**:
   - Nhập câu hỏi nghiên cứu (ví dụ: *"Phương pháp nào được dùng để phát hiện bệnh lá cây?"*).
   - Hệ thống phản hồi kèm các huy hiệu trích dẫn như `[Deep Residual Learning, Architecture, Page 3]`.
   - **Nhấp vào huy hiệu trích dẫn** để mở **Citation & PDF Evidence Inspector Panel** bên phải, xem **PDF.js Evidence Viewer** nhảy tới đúng trang và **highlight đoạn trích dẫn** trên văn bản gốc.
2. **Tab Quản lý Bài báo (Paper Manager)**:
   - Kéo thả file PDF vào ô upload hoặc bấm nút **Nạp 15 bài báo mẫu** (1-click) để khởi tạo dữ liệu nhanh cho tài khoản hiện tại.
   - Quản lý danh sách bài báo đã index, số trang, re-index và xóa bài báo.
3. **Tab Bảng So sánh (Comparison View)**:
   - Tích chọn $\ge 2$ bài báo $\rightarrow$ bấm *"Tạo Bảng So Sánh Tổng Hợp"*.
   - Xuất kết quả so sánh dưới dạng **CSV** hoặc **Markdown** chỉ với một cú nhấp chuột.

---

## 📡 Danh mục API Endpoints

### Authentication & Sessions
- `POST /api/v1/auth/register` — Đăng ký tài khoản mới (`scrypt`, trả JWT + HttpOnly refresh cookie).
- `POST /api/v1/auth/login` — Đăng nhập (bảo vệ bởi rate limiting và account lockout).
- `POST /api/v1/auth/refresh` — Xoay vòng refresh token (kèm reuse detection thu hồi toàn bộ token family).
- `POST /api/v1/auth/logout` & `POST /api/v1/auth/logout-all` — Thu hồi phiên hiện tại hoặc toàn bộ phiên của người dùng.
- `GET /api/v1/auth/me` — Lấy thông tin tài khoản hiện tại.

### Papers Management (Protected, Per-Owner Isolated)
- `POST /api/v1/papers/upload` — Tải lên PDF, parse, chunk, embed và lưu trữ.
- `POST /api/v1/papers/seed-samples` — Nạp idempotent 15 bài báo mẫu cho tài khoản hiện tại.
- `POST /api/v1/papers/{id}/reindex` — Lập chỉ mục lại (re-index) bài báo từ file PDF gốc.
- `GET /api/v1/papers` — Danh sách bài báo đã lập chỉ mục.
- `GET /api/v1/papers/{id}` — Xem chi tiết metadata bài báo.
- `GET /api/v1/papers/{id}/chunks` — Xem danh sách các semantic chunks của bài báo.
- `GET /api/v1/papers/{id}/file` — Stream file PDF gốc (kèm kiểm tra `owner_id`, chống path traversal và `Cache-Control: private, no-store`).
- `DELETE /api/v1/papers/{id}` — Xóa bài báo, file vật lý và toàn bộ vector trong Qdrant.

### Retrieval & Search
- `POST /api/v1/search` — Tìm kiếm Hybrid Search kết hợp RRF và Cross-Encoder Rerank với bộ lọc theo năm/lĩnh vực.

### Chat & Q&A
- `POST /api/v1/chat` — Hỏi đáp khoa học với multi-turn memory và trích dẫn chuẩn xác.
- `GET /api/v1/conversations` — Danh sách các phiên trò chuyện.
- `GET /api/v1/conversations/{id}` — Lịch sử tin nhắn của một phiên.
- `DELETE /api/v1/conversations/{id}` — Xóa phiên trò chuyện.

### Comparison
- `POST /api/v1/compare` — So sánh nhiều bài báo và sinh bảng tổng hợp.

---

## 📊 Đánh giá chất lượng (RAG Benchmark)

Dự án tích hợp bộ công cụ đo lường chất lượng truy xuất học thuật theo các chỉ số IR chuẩn hóa:
- **Recall@K**: Tỷ lệ tài liệu liên quan được tìm thấy trong Top K.
- **Hit@K**: Tỷ lệ truy vấn tìm thấy ít nhất 1 tài liệu liên quan trong Top K.
- **MRR (Mean Reciprocal Rank)**: Nghịch đảo thứ hạng của tài liệu liên quan đầu tiên.
- **nDCG@K**: Độ chính xác và chất lượng sắp xếp thứ hạng văn bản.

Chạy kịch bản Benchmark cô lập (sử dụng Qdrant `:memory:`, không ghi đè hoặc ảnh hưởng tới dữ liệu ứng dụng/collection `"papers"` đang chạy):
```powershell
.\.venv\Scripts\python.exe backend/scripts/evaluate_rag.py
```

### Cấu hình Benchmark tái lập được (Reproducible Isolated Setup):
- **Vector Store**: Qdrant in-memory (`:memory:`), collection `rag_benchmark_isolated`
- **Tập dữ liệu**: 20 đoạn trích học thuật kèm hard negatives (20 chunks)
- **Tập truy vấn**: 10 câu hỏi (6 tiếng Anh + 4 tiếng Việt)
- **Ngân sách truy xuất**: `candidates_k=12`, `top_k=5`
- **Mô hình**: Dense `BAAI/bge-small-en-v1.5`, Sparse `Qdrant/bm25`, Reranker `cross-encoder/ms-marco-MiniLM-L-6-v2`

### Bảng kết quả thực nghiệm đo được:
| Cấu hình Pipeline | Recall@5 | Hit@5 | MRR | nDCG@5 |
|---|---|---|---|---|
| **1. Dense Only (`BAAI/bge-small-en-v1.5`)** | 1.000 | 1.000 | 0.933 | 0.950 |
| **2. Sparse Only (`Qdrant/bm25`)** | 1.000 | 1.000 | 1.000 | 1.000 |
| **3. Hybrid (Dense + BM25 RRF)** | 1.000 | 1.000 | 1.000 | 1.000 |
| **4. Hybrid + Cross-Encoder Rerank** | **1.000** | **1.000** | **1.000** | **1.000** |

*Xác minh Reranker: `rerank_applied=True` được xác nhận trên 10/10 truy vấn và quan sát thấy sự thay đổi thứ hạng trên 10/10 truy vấn so với Hybrid RRF trước rerank.*

> **Lưu ý kỹ thuật**: Đây là bộ regression benchmark quy mô nhỏ chạy hoàn toàn cô lập trong bộ nhớ nhằm kiểm chứng hoạt động của pipeline (dense, sparse BM25, RRF fusion và Cross-Encoder reranking), không phải benchmark đánh giá trên kho PDF thực tế quy mô lớn. Người dùng có thể chạy lại `backend/scripts/evaluate_rag.py` bất kỳ lúc nào mà không làm thay đổi `data/research.db`, `data/papers/` hay Qdrant collection thực tế.

---

## 📁 Cấu trúc thư mục dự án

```
AI Research Assistant/
│
├── backend/
│   ├── app/
│   │   ├── api/                   # API Endpoints (papers, chat, search, compare)
│   │   ├── db/                    # PostgreSQL session & Qdrant client
│   │   ├── models/                # SQLAlchemy ORM Models
│   │   ├── schemas/               # Pydantic Schemas
│   │   ├── services/              # Core Services:
│   │   │   ├── pdf_parser.py      # Bóc tách PDF 2 cột, metadata
│   │   │   ├── chunker.py         # Semantic Chunking với sliding overlap
│   │   │   ├── embedder.py        # BGE Dense + BM25 Sparse Vectorizer
│   │   │   ├── retriever.py       # Hybrid Search & RRF Fusion
│   │   │   ├── reranker.py        # Cross-Encoder Reranker
│   │   │   ├── generator.py       # LLM Generator & Prompt Constraints
│   │   │   ├── query_processor.py # Query Expansion
│   │   │   └── evaluator.py       # RAG Evaluation Metrics (Recall, MRR, nDCG)
│   │   ├── utils/                 # Citation parser & helper functions
│   │   ├── config.py              # Settings & biến môi trường
│   │   └── main.py                # FastAPI Application & Web UI Mount
│   │
│   ├── alembic/                   # Alembic DB migrations (upgrade/downgrade)
│   ├── scripts/
│   │   ├── evaluate_rag.py        # Script chạy benchmark so sánh RAG
│   │   └── seed_papers.py         # Script nạp 15 bài báo mẫu đa trang + demo user
│   │
│   ├── tests/                     # 63 bài kiểm thử tự động cô lập (Unit, Security & Integration)
│   └── requirements.txt           # Danh mục thư viện Python
│
├── .github/workflows/ci.yml       # GitHub Actions CI (AST, Alembic round-trip, pytest, FE security)
├── frontend/
│   ├── index.html                 # Giao diện Web SPA tích hợp (Dark/Light mode, PDF Evidence Viewer)
│   ├── package.json               # Cấu hình Next.js client
│   └── src/                       # Scaffold Next.js (types.ts, api.ts)
│
├── data/
│   └── papers/                    # Thư mục lưu trữ PDF gốc
│
├── docker-compose.yml             # Khởi chạy PostgreSQL & Qdrant
├── .env.example                   # File mẫu biến môi trường
├── .gitignore
└── README.md                      # Tài liệu hướng dẫn dự án
```

---

## 🧪 Chạy bộ kiểm thử tự động & CI

Hệ thống đi kèm bộ kiểm thử tự động với **63 test cases** chạy hoàn toàn cô lập (SQLite `:memory:`, Qdrant `:memory:`, và thư mục upload tạm thời `tmp_path`, không chạm tới `data/research.db` hay `data/papers/`):
```powershell
$env:PYTHONPATH="backend"
.\.venv\Scripts\python.exe -m pytest backend/tests/ -v
```
**Kết quả: `63 passed (100%)`**

Workflow GitHub Actions tại `.github/workflows/ci.yml` tự động kiểm tra trên mỗi push/PR vào `main`:
- Kiểm tra cú pháp AST toàn bộ file Python trong `backend/`.
- Kiểm tra Alembic migration round-trip (`upgrade head` $\rightarrow$ `downgrade base` $\rightarrow$ `upgrade head`).
- Chạy toàn bộ bộ kiểm thử `pytest backend/tests/ -v`.
- Kiểm tra bảo mật DOM & cú pháp JS trong `frontend/index.html` (0 thuộc tính `on*=`, 0 `insertAdjacentHTML`, `node --check`).
