import hashlib
import logging
import os
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.api.deps import get_current_user
from app.config import resolve_project_path, settings
from app.core.rate_limit import enforce_api_rate_limit
from app.db.qdrant import delete_paper_vectors, get_qdrant_client, upsert_chunks_to_qdrant
from app.db.session import get_db
from app.models.chunk import Chunk
from app.models.paper import Paper
from app.models.user import User
from app.schemas.paper import ChunkResponse, PaperResponse
from app.services.chunker import SemanticChunker
from app.services.embedder import Embedder
from app.services.pdf_parser import PDFParser
from app.services.sample_library import seed_papers_for_owner

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/papers", tags=["papers"])

parser = PDFParser()
chunker = SemanticChunker(target_word_size=400, overlap_word_size=50)
embedder = Embedder()

_RECOVERABLE_STATUSES = {"failed", "no_text"}
_STALE_PROCESSING_SECONDS = 600


def _is_recoverable_paper(paper: Paper) -> bool:
    """Allow re-indexing failed/no_text papers or stale processing records without clobbering active uploads."""
    if paper.status in _RECOVERABLE_STATUSES:
        return True
    if paper.status == "processing":
        ref_time = paper.updated_at or paper.created_at
        if ref_time is None:
            return False
        if ref_time.tzinfo is None:
            ref_time = ref_time.replace(tzinfo=timezone.utc)
        age_seconds = (datetime.now(timezone.utc) - ref_time).total_seconds()
        return age_seconds >= _STALE_PROCESSING_SECONDS
    return False


def compute_file_hash(file_bytes: bytes) -> str:
    return hashlib.sha256(file_bytes).hexdigest()


def _write_file_atomic(dest_path: str, content: bytes) -> None:
    """Write file bytes to a temporary sibling file and atomically replace destination."""
    parent = os.path.dirname(dest_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{dest_path}.{uuid.uuid4().hex}.tmp"
    try:
        with open(tmp_path, "wb") as f:
            f.write(content)
        os.replace(tmp_path, dest_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def _resolve_paper_path(raw_path: Optional[str]) -> str:
    """Normalize separators and resolve relative paper paths against PROJECT_ROOT / UPLOAD_DIR."""
    cleaned = (raw_path or "").strip()
    if not cleaned:
        return ""
    normalized = cleaned.replace("\\", os.sep)
    if os.path.isabs(normalized):
        return os.path.abspath(normalized)
    project_candidate = resolve_project_path(normalized)
    if os.path.exists(project_candidate) or os.sep in normalized or "/" in cleaned:
        return project_candidate
    return os.path.abspath(os.path.join(resolve_project_path(settings.UPLOAD_DIR), normalized))


def _safe_remove_file(path: Optional[str]) -> bool:
    """Remove a file if it exists, returning False only on OSError."""
    resolved = _resolve_paper_path(path)
    if not resolved or not os.path.exists(resolved):
        return True
    try:
        os.remove(resolved)
        return True
    except OSError as exc:
        logger.warning("Failed to remove file '%s': %s", resolved, exc)
        return False


def _prepare_chunks_and_vectors(
    parsed_doc: Dict[str, Any],
    paper: Paper,
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Run synchronous chunking and embedding generation for threadpool offload."""
    chunks_data = chunker.chunk_paper(parsed_doc, paper_id=paper.id)
    if not chunks_data:
        return [], []

    for c in chunks_data:
        chunk_id = str(uuid.uuid4())
        c["id"] = chunk_id
        c["qdrant_id"] = chunk_id
        c["owner_id"] = paper.owner_id
        if c.get("field") is None:
            c["field"] = paper.field
        if c.get("year") is None:
            c["year"] = paper.year

    texts_to_embed = [c["text"] for c in chunks_data]
    embeddings = embedder.embed_texts(texts_to_embed)
    return chunks_data, embeddings


async def _index_parsed_paper(
    paper: Paper,
    parsed_doc: Dict[str, Any],
    db: Session,
) -> Paper:
    """Chunk, embed, upsert to Qdrant, and atomically persist SQL chunks + ready status."""
    chunks_data, embeddings = await run_in_threadpool(
        _prepare_chunks_and_vectors,
        parsed_doc,
        paper,
    )

    if not chunks_data:
        paper.status = "no_text"
        db.commit()
        db.refresh(paper)
        return paper

    try:
        await run_in_threadpool(
            upsert_chunks_to_qdrant,
            chunks_data,
            embeddings,
        )
    except Exception as exc:
        logger.exception("Vector indexing failed for paper '%s': %s", paper.id, exc)
        db.rollback()
        paper.status = "failed"
        db.commit()
        raise HTTPException(
            status_code=502,
            detail="Vector indexing failed; paper marked as failed and can be retried",
        )

    chunk_records = [
        Chunk(
            id=c["id"],
            paper_id=paper.id,
            chunk_index=c["chunk_index"],
            section=c.get("section"),
            page_start=c.get("page_start"),
            page_end=c.get("page_end"),
            text=c["text"],
            token_count=c.get("token_count", 0),
            qdrant_id=c["qdrant_id"],
        )
        for c in chunks_data
    ]

    try:
        db.add_all(chunk_records)
        paper.status = "ready"
        db.commit()
    except Exception as exc:
        logger.exception("SQL persistence failed for paper '%s': %s", paper.id, exc)
        db.rollback()
        try:
            await run_in_threadpool(delete_paper_vectors, paper.id, owner_id=paper.owner_id)
        except Exception as cleanup_exc:
            logger.warning(
                "Best-effort Qdrant cleanup failed for paper '%s': %s",
                paper.id,
                cleanup_exc,
            )
        paper.status = "failed"
        db.commit()
        raise HTTPException(
            status_code=500,
            detail="Failed to persist indexed chunks to database",
        )

    db.refresh(paper)
    return paper


async def _reset_paper_index(paper: Paper, db: Session) -> None:
    """Clear existing Qdrant vectors and SQL chunks before re-indexing a paper."""
    try:
        await run_in_threadpool(delete_paper_vectors, paper.id, owner_id=paper.owner_id)
    except Exception as exc:
        logger.exception("Failed to clear Qdrant vectors for paper '%s': %s", paper.id, exc)
        raise HTTPException(
            status_code=502,
            detail="Failed to clear existing vectors from vector store",
        )

    db.query(Chunk).filter(Chunk.paper_id == paper.id).delete(synchronize_session=False)
    paper.status = "processing"
    db.commit()


@router.post("/upload", response_model=PaperResponse)
async def upload_paper(
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    _: None = Depends(enforce_api_rate_limit),
):
    """
    Upload a research paper PDF, validate size and magic header, extract text & metadata,
    perform semantic chunking, embed vectors, and store in Relational DB and Qdrant.
    """
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    max_bytes = settings.max_upload_size_bytes
    buffer = bytearray()
    chunk_size = 1024 * 1024
    while True:
        part = await file.read(chunk_size)
        if not part:
            break
        if len(buffer) + len(part) > max_bytes:
            raise HTTPException(status_code=413, detail="File exceeds maximum allowed size")
        buffer.extend(part)

    content = bytes(buffer)
    if not content.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="Invalid PDF file header.")

    file_hash = await run_in_threadpool(compute_file_hash, content)

    # Check duplicate or recover incomplete/failed record for this owner
    existing_paper = (
        db.query(Paper)
        .filter(Paper.owner_id == current_user.id, Paper.file_hash == file_hash)
        .first()
    )
    if existing_paper:
        if existing_paper.status == "ready":
            return existing_paper

        if _is_recoverable_paper(existing_paper):
            upload_dir = resolve_project_path(settings.UPLOAD_DIR)
            os.makedirs(upload_dir, exist_ok=True)
            resolved_existing_path = _resolve_paper_path(existing_paper.file_path)
            if not resolved_existing_path or not os.path.exists(resolved_existing_path):
                disk_path = os.path.join(upload_dir, f"{existing_paper.id}.pdf")
                await run_in_threadpool(_write_file_atomic, disk_path, content)
                existing_paper.file_path = os.path.join(
                    settings.UPLOAD_DIR, f"{existing_paper.id}.pdf"
                ).replace("\\", "/")
                resolved_existing_path = disk_path
            elif existing_paper.file_path:
                existing_paper.file_path = existing_paper.file_path.replace("\\", "/")

            await _reset_paper_index(existing_paper, db)
            try:
                parsed_doc = await run_in_threadpool(parser.parse, resolved_existing_path)
            except Exception as exc:
                logger.exception("Failed to parse PDF during recovery for '%s': %s", existing_paper.id, exc)
                existing_paper.status = "failed"
                db.commit()
                raise HTTPException(status_code=422, detail="Failed to parse PDF document")

            existing_paper.title = parsed_doc.get("title") or existing_paper.title
            existing_paper.authors = parsed_doc.get("authors") or existing_paper.authors or []
            if parsed_doc.get("year") is not None:
                existing_paper.year = parsed_doc.get("year")
            existing_paper.abstract = parsed_doc.get("abstract") or existing_paper.abstract or ""
            existing_paper.total_pages = parsed_doc.get("total_pages", existing_paper.total_pages or 1)
            db.commit()
            return await _index_parsed_paper(existing_paper, parsed_doc, db)

        return existing_paper

    upload_dir = resolve_project_path(settings.UPLOAD_DIR)
    os.makedirs(upload_dir, exist_ok=True)
    paper_id = str(uuid.uuid4())
    safe_filename = f"{paper_id}.pdf"
    disk_path = os.path.join(upload_dir, safe_filename)
    stored_file_path = os.path.join(settings.UPLOAD_DIR, safe_filename).replace("\\", "/")

    await run_in_threadpool(_write_file_atomic, disk_path, content)

    # 1. Parse PDF off event loop
    try:
        parsed_doc = await run_in_threadpool(parser.parse, disk_path)
    except Exception as exc:
        logger.exception("Failed to parse uploaded PDF '%s': %s", safe_filename, exc)
        _safe_remove_file(disk_path)
        raise HTTPException(status_code=422, detail="Failed to parse PDF document")

    # 2. Persist Paper with status="processing"
    paper = Paper(
        id=paper_id,
        owner_id=current_user.id,
        title=parsed_doc.get("title") or safe_filename,
        authors=parsed_doc.get("authors") or [],
        year=parsed_doc.get("year"),
        abstract=parsed_doc.get("abstract") or "",
        total_pages=parsed_doc.get("total_pages", 1),
        file_path=stored_file_path,
        file_hash=file_hash,
        status="processing",
    )
    db.add(paper)
    try:
        db.commit()
        db.refresh(paper)
    except IntegrityError:
        db.rollback()
        _safe_remove_file(disk_path)
        concurrent_paper = (
            db.query(Paper)
            .filter(Paper.owner_id == current_user.id, Paper.file_hash == file_hash)
            .first()
        )
        if concurrent_paper:
            return concurrent_paper
        raise HTTPException(status_code=409, detail="Duplicate paper upload detected")

    # 3. Chunk, Embed, Upsert Qdrant, and Persist Chunks
    return await _index_parsed_paper(paper, parsed_doc, db)


@router.post("/seed-samples")
async def seed_sample_papers(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    _: None = Depends(enforce_api_rate_limit),
):
    """
    Seed the built-in sample research paper library for the authenticated user.
    """
    return await run_in_threadpool(
        seed_papers_for_owner,
        db,
        get_qdrant_client(),
        current_user.id,
        settings.UPLOAD_DIR,
        parser,
        chunker,
        embedder,
    )


@router.post("/{paper_id}/reindex", response_model=PaperResponse)
async def reindex_paper(
    paper_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    _: None = Depends(enforce_api_rate_limit),
):
    """
    Idempotently re-run parsing, chunking, embedding, and Qdrant indexing for an existing paper.
    """
    paper = (
        db.query(Paper)
        .filter(Paper.id == paper_id, Paper.owner_id == current_user.id)
        .first()
    )
    if not paper:
        raise HTTPException(status_code=404, detail="Paper not found")

    resolved_path = _resolve_paper_path(paper.file_path)
    if not resolved_path or not os.path.exists(resolved_path):
        raise HTTPException(status_code=404, detail="Paper PDF file not found on disk")

    await _reset_paper_index(paper, db)

    try:
        parsed_doc = await run_in_threadpool(parser.parse, resolved_path)
    except Exception as exc:
        logger.exception("Failed to parse PDF during reindex for '%s': %s", paper.id, exc)
        paper.status = "failed"
        db.commit()
        raise HTTPException(status_code=422, detail="Failed to parse PDF document")

    paper.title = parsed_doc.get("title") or paper.title
    paper.authors = parsed_doc.get("authors") or paper.authors or []
    if parsed_doc.get("year") is not None:
        paper.year = parsed_doc.get("year")
    paper.abstract = parsed_doc.get("abstract") or paper.abstract or ""
    paper.total_pages = parsed_doc.get("total_pages", paper.total_pages or 1)
    db.commit()

    return await _index_parsed_paper(paper, parsed_doc, db)


@router.get("", response_model=List[PaperResponse])
def list_papers(
    limit: int = Query(default=100, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    List uploaded papers owned by the authenticated user with optional pagination.
    """
    return (
        db.query(Paper)
        .filter(Paper.owner_id == current_user.id)
        .order_by(Paper.created_at.desc())
        .offset(offset)
        .limit(limit)
        .all()
    )


@router.get("/{paper_id}", response_model=PaperResponse)
def get_paper(
    paper_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Get paper metadata by ID.
    """
    paper = (
        db.query(Paper)
        .filter(Paper.id == paper_id, Paper.owner_id == current_user.id)
        .first()
    )
    if not paper:
        raise HTTPException(status_code=404, detail="Paper not found")
    return paper


@router.get("/{paper_id}/chunks", response_model=List[ChunkResponse])
def get_paper_chunks(
    paper_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Get all semantic chunks for a given paper.
    """
    paper = (
        db.query(Paper)
        .filter(Paper.id == paper_id, Paper.owner_id == current_user.id)
        .first()
    )
    if not paper:
        raise HTTPException(status_code=404, detail="Paper not found")

    chunks = (
        db.query(Chunk)
        .filter(Chunk.paper_id == paper_id)
        .order_by(Chunk.chunk_index.asc())
        .all()
    )
    return chunks


@router.get("/{paper_id}/file")
def get_paper_file(
    paper_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Stream the original PDF file for an owned paper with path-traversal protection.
    """
    paper = (
        db.query(Paper)
        .filter(Paper.id == paper_id, Paper.owner_id == current_user.id)
        .first()
    )
    if not paper:
        raise HTTPException(status_code=404, detail="Paper not found")

    if not paper.file_path:
        raise HTTPException(status_code=404, detail="Paper PDF file not found")

    upload_root = os.path.realpath(resolve_project_path(settings.UPLOAD_DIR))
    resolved_path = os.path.realpath(_resolve_paper_path(paper.file_path))
    try:
        in_upload_root = os.path.commonpath([upload_root, resolved_path]) == upload_root
    except ValueError:
        in_upload_root = False

    if not in_upload_root or not os.path.isfile(resolved_path):
        raise HTTPException(status_code=404, detail="Paper PDF file not found")

    return FileResponse(
        resolved_path,
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'inline; filename="{paper.id}.pdf"',
            "Cache-Control": "private, no-store",
        },
    )


@router.delete("/{paper_id}")
async def delete_paper(
    paper_id: str,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """
    Delete a paper and all associated Qdrant vector points, SQL chunks, and physical file.
    """
    paper = (
        db.query(Paper)
        .filter(Paper.id == paper_id, Paper.owner_id == current_user.id)
        .first()
    )
    if not paper:
        raise HTTPException(status_code=404, detail="Paper not found")

    file_path = paper.file_path
    paper_title = paper.title

    # 1. Remove from Qdrant Vector DB first; fail honestly if Qdrant deletion fails
    try:
        await run_in_threadpool(delete_paper_vectors, paper_id, owner_id=current_user.id)
    except Exception as exc:
        logger.exception("Failed to delete Qdrant vectors for paper '%s': %s", paper_id, exc)
        raise HTTPException(
            status_code=502,
            detail="Failed to delete vectors from vector store; paper was not deleted",
        )

    # 2. Delete from Relational DB (cascades to Chunk rows)
    db.delete(paper)
    db.commit()

    # 3. Remove physical file (best effort after DB/vector deletion)
    file_removed = _safe_remove_file(file_path)
    return {
        "message": f"Paper '{paper_title}' successfully deleted.",
        "deleted_id": paper_id,
        "file_removed": file_removed,
        "file_cleanup_warning": not file_removed,
    }
