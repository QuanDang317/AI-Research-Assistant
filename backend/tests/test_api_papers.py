import io
from fastapi.testclient import TestClient
from app.main import app
from tests.test_parser_chunker import create_sample_academic_pdf


def test_health_check():
    with TestClient(app) as client:
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] in {"healthy", "degraded"}
        assert data["database"]["ok"] is True
        assert data["qdrant"]["ok"] is True


def test_upload_and_list_paper(tmp_path, auth_headers):
    pdf_path = str(tmp_path / "test_paper.pdf")
    create_sample_academic_pdf(pdf_path)

    with open(pdf_path, "rb") as f:
        pdf_bytes = f.read()

    with TestClient(app) as client:
        # Upload
        files = {"file": ("test_paper.pdf", io.BytesIO(pdf_bytes), "application/pdf")}
        res_upload = client.post("/api/v1/papers/upload", files=files, headers=auth_headers)
        assert res_upload.status_code == 200, res_upload.text
        paper_data = res_upload.json()
        paper_id = paper_data["id"]
        assert "Plant Disease" in paper_data["title"]
        assert paper_data["status"] == "ready"
        assert "file_path" not in paper_data

        # List
        res_list = client.get("/api/v1/papers", headers=auth_headers)
        assert res_list.status_code == 200
        papers = res_list.json()
        assert any(p["id"] == paper_id for p in papers)
        assert all("file_path" not in p for p in papers)

        # Chunks
        res_chunks = client.get(f"/api/v1/papers/{paper_id}/chunks", headers=auth_headers)
        assert res_chunks.status_code == 200
        chunks = res_chunks.json()
        assert len(chunks) > 0
        assert chunks[0]["paper_id"] == paper_id

        # Delete
        res_del = client.delete(f"/api/v1/papers/{paper_id}", headers=auth_headers)
        assert res_del.status_code == 200
        assert res_del.json()["deleted_id"] == paper_id
        assert client.get(f"/api/v1/papers/{paper_id}", headers=auth_headers).status_code == 404
