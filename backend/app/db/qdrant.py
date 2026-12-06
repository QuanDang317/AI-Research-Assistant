from __future__ import annotations

import logging
import socket
import threading
import weakref
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple

from app.config import settings

if TYPE_CHECKING:
    from qdrant_client import QdrantClient

logger = logging.getLogger(__name__)

_qdrant_client_instance: Optional[QdrantClient] = None
_qdrant_is_fallback: bool = False
_qdrant_lock = threading.Lock()
_collections_lock = threading.Lock()
_initialized_collections_by_client: "weakref.WeakKeyDictionary[Any, Set[str]]" = weakref.WeakKeyDictionary()
_initialized_collections_fallback: Set[Tuple[int, str]] = set()
_rehydration_done = threading.Event()
_rehydration_done.set()


def mark_rehydration_started() -> None:
    """Signal that background in-memory Qdrant rehydration has started."""
    _rehydration_done.clear()


def mark_rehydration_finished() -> None:
    """Signal that background in-memory Qdrant rehydration has finished."""
    _rehydration_done.set()


def wait_for_rehydration(timeout: float = 15.0) -> bool:
    """Wait briefly if startup rehydration is still running on in-memory fallback."""
    if not _qdrant_is_fallback:
        return True
    finished = _rehydration_done.wait(timeout=timeout)
    if not finished:
        logger.warning(
            "Timed out after %.1fs waiting for in-memory Qdrant rehydration.",
            timeout,
        )
    return finished


def is_qdrant_fallback() -> bool:
    """Return True when the active Qdrant client is the in-memory fallback."""
    return _qdrant_is_fallback


def get_qdrant_client() -> QdrantClient:
    """
    Returns a shared QdrantClient instance.
    Attempts connection to remote Qdrant service first (with a fast 0.25s TCP probe);
    falls back to in-memory Qdrant client only when local fallback is enabled.
    """
    global _qdrant_client_instance, _qdrant_is_fallback
    if _qdrant_client_instance is not None:
        return _qdrant_client_instance

    with _qdrant_lock:
        if _qdrant_client_instance is not None:
            return _qdrant_client_instance

        from qdrant_client import QdrantClient

        client_kwargs: Dict[str, Any] = {
            "host": settings.QDRANT_HOST,
            "port": settings.QDRANT_PORT,
            "timeout": 2.0,
            "check_compatibility": False,
        }
        if settings.QDRANT_API_KEY:
            client_kwargs["api_key"] = settings.QDRANT_API_KEY

        try:
            with socket.create_connection((settings.QDRANT_HOST, settings.QDRANT_PORT), timeout=0.25):
                pass
            client = QdrantClient(**client_kwargs)
            client.get_collections()
            logger.info("Connected to Qdrant server at %s:%s", settings.QDRANT_HOST, settings.QDRANT_PORT)
            _qdrant_client_instance = client
            _qdrant_is_fallback = False
            return _qdrant_client_instance
        except Exception as e:
            if not settings.local_fallback_enabled:
                logger.error(
                    "Could not connect to Qdrant at %s:%s and local fallback is disabled: %s",
                    settings.QDRANT_HOST,
                    settings.QDRANT_PORT,
                    e,
                )
                raise RuntimeError(
                    f"Qdrant connection failed ({settings.QDRANT_HOST}:{settings.QDRANT_PORT}) "
                    "and local fallback is disabled."
                ) from e

            logger.warning(
                "Could not connect to Qdrant at %s:%s: %s. "
                "Falling back to local in-memory Qdrant client for local operations.",
                settings.QDRANT_HOST,
                settings.QDRANT_PORT,
                e,
            )
            _qdrant_client_instance = QdrantClient(location=":memory:")
            _qdrant_is_fallback = True
            init_qdrant_collection(_qdrant_client_instance)
            return _qdrant_client_instance


def rehydrate_memory_qdrant_from_db() -> int:
    """
    Re-indexes missing ready chunks from SQL into the in-memory Qdrant fallback
    when running locally without a persistent Qdrant server.
    Returns the number of vectors restored.
    """
    if not _qdrant_is_fallback:
        return 0

    try:
        client = get_qdrant_client()
        target_collection = settings.QDRANT_COLLECTION_NAME
        init_qdrant_collection(client, collection_name=target_collection)

        from app.db.session import SessionLocal
        from app.models.chunk import Chunk
        from app.models.paper import Paper
        from app.services.embedder import Embedder

        db = SessionLocal()
        try:
            rows = (
                db.query(Chunk, Paper)
                .join(Paper, Chunk.paper_id == Paper.id)
                .filter(Paper.status == "ready")
                .order_by(Paper.created_at.asc(), Chunk.chunk_index.asc())
                .all()
            )
            if not rows:
                return 0

            all_ids = [str(chunk.qdrant_id or chunk.id) for chunk, _ in rows]
            existing_ids: Set[str] = set()
            for start in range(0, len(all_ids), 200):
                batch_ids = all_ids[start : start + 200]
                records = client.retrieve(
                    collection_name=target_collection,
                    ids=batch_ids,
                    with_payload=False,
                    with_vectors=False,
                )
                for rec in records:
                    existing_ids.add(str(rec.id))

            missing_rows = [
                (chunk, paper)
                for chunk, paper in rows
                if str(chunk.qdrant_id or chunk.id) not in existing_ids
            ]
            if not missing_rows:
                return 0

            chunk_dicts: List[Dict[str, Any]] = []
            for chunk, paper in missing_rows:
                chunk_dicts.append(
                    {
                        "id": str(chunk.qdrant_id or chunk.id),
                        "owner_id": paper.owner_id,
                        "paper_id": paper.id,
                        "paper_title": paper.title,
                        "authors": paper.authors or [],
                        "year": paper.year,
                        "field": paper.field,
                        "section": chunk.section,
                        "page_start": chunk.page_start,
                        "page_end": chunk.page_end,
                        "text": chunk.text,
                        "token_count": chunk.token_count or 0,
                    }
                )

            import hashlib

            cached_lookup: Dict[str, Dict[str, Any]] = {}
            try:
                from app.services.sample_library import load_cached_sample_embeddings_by_text

                cached_lookup = load_cached_sample_embeddings_by_text()
            except Exception:
                cached_lookup = {}

            embeddings: List[Optional[Dict[str, Any]]] = [None] * len(chunk_dicts)
            uncached_indices: List[int] = []
            uncached_texts: List[str] = []
            for idx, c in enumerate(chunk_dicts):
                text_hash = hashlib.sha256(c["text"].encode("utf-8")).hexdigest()
                cached_emb = cached_lookup.get(text_hash)
                if cached_emb is not None:
                    embeddings[idx] = cached_emb
                else:
                    uncached_indices.append(idx)
                    uncached_texts.append(c["text"])

            if uncached_texts:
                embedder = Embedder()
                computed = embedder.embed_texts(uncached_texts)
                for idx, emb in zip(uncached_indices, computed):
                    embeddings[idx] = emb

            upsert_chunks_to_qdrant(chunk_dicts, embeddings, client=client)  # type: ignore[arg-type]
            logger.info(
                "Rehydrated %d missing chunks (%d from cache, %d embedded) into in-memory Qdrant fallback.",
                len(chunk_dicts),
                len(chunk_dicts) - len(uncached_texts),
                len(uncached_texts),
            )
            return len(chunk_dicts)
        finally:
            db.close()
    except Exception as e:
        logger.warning("In-memory Qdrant rehydration skipped due to error: %s", e)
        return 0
    finally:
        _rehydration_done.set()


def check_qdrant_health() -> Dict[str, Any]:
    """Probe the active Qdrant client by listing collections."""
    try:
        client = get_qdrant_client()
        client.get_collections()
        return {
            "ok": True,
            "backend": "memory_fallback" if _qdrant_is_fallback else "qdrant",
            "is_fallback": _qdrant_is_fallback,
            "error": None,
        }
    except Exception as e:
        return {
            "ok": False,
            "backend": "memory_fallback" if _qdrant_is_fallback else "qdrant",
            "is_fallback": _qdrant_is_fallback,
            "error": str(e),
        }


def _is_collection_initialized(client: Any, target_collection: str) -> bool:
    try:
        cols = _initialized_collections_by_client.get(client)
        return bool(cols and target_collection in cols)
    except TypeError:
        return (id(client), target_collection) in _initialized_collections_fallback


def _mark_collection_initialized(client: Any, target_collection: str) -> None:
    try:
        cols = _initialized_collections_by_client.get(client)
        if cols is None:
            cols = set()
            _initialized_collections_by_client[client] = cols
        cols.add(target_collection)
    except TypeError:
        _initialized_collections_fallback.add((id(client), target_collection))


def _collection_exists(client: Any, target_collection: str) -> bool:
    collections = client.get_collections().collections
    if any(c.name == target_collection for c in collections):
        return True
    try:
        client.get_collection(collection_name=target_collection)
        return True
    except Exception:
        return False


def _extract_dense_dim(info: Any) -> Optional[int]:
    vectors_cfg = info.config.params.vectors
    if isinstance(vectors_cfg, dict) and "dense" in vectors_cfg:
        return getattr(vectors_cfg["dense"], "size", None)
    if hasattr(vectors_cfg, "size"):
        return vectors_cfg.size
    return None


def get_collection_vector_info(
    client: Optional[QdrantClient] = None,
    collection_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Inspect vector configuration and point count of a Qdrant collection."""
    if client is None:
        client = get_qdrant_client()

    target_collection = collection_name or settings.QDRANT_COLLECTION_NAME
    expected_dim = settings.DENSE_EMBEDDING_DIM
    if not _collection_exists(client, target_collection):
        return {
            "exists": False,
            "dense_dim": None,
            "points_count": 0,
            "expected_dim": expected_dim,
            "compatible": False,
        }

    info = client.get_collection(collection_name=target_collection)
    dense_dim = _extract_dense_dim(info)
    points_count = int(getattr(info, "points_count", 0) or 0)
    return {
        "exists": True,
        "dense_dim": dense_dim,
        "points_count": points_count,
        "expected_dim": expected_dim,
        "compatible": dense_dim == expected_dim,
    }


def init_qdrant_collection(
    client: Optional[QdrantClient] = None,
    collection_name: Optional[str] = None,
) -> None:
    """
    Ensures the target collection exists with matching Dense and Sparse vector configurations.
    Raises ValueError if an existing collection has a mismatched dense vector dimension.
    """
    if client is None:
        client = get_qdrant_client()

    target_collection = collection_name or settings.QDRANT_COLLECTION_NAME
    with _collections_lock:
        if _is_collection_initialized(client, target_collection):
            return

        exists = _collection_exists(client, target_collection)

        if not exists:
            from qdrant_client.models import (
                Distance,
                Modifier,
                SparseVectorParams,
                VectorParams,
            )

            client.create_collection(
                collection_name=target_collection,
                vectors_config={
                    "dense": VectorParams(
                        size=settings.DENSE_EMBEDDING_DIM,
                        distance=Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    "sparse": SparseVectorParams(
                        modifier=Modifier.IDF,
                    )
                },
            )
            _mark_collection_initialized(client, target_collection)
            logger.info(
                "Initialized Qdrant collection '%s' with Dense (%d dim) and Sparse vector configurations.",
                target_collection,
                settings.DENSE_EMBEDDING_DIM,
            )
            return

        info = client.get_collection(collection_name=target_collection)
        existing_dim = _extract_dense_dim(info)

        if existing_dim is not None and existing_dim != settings.DENSE_EMBEDDING_DIM:
            raise ValueError(
                f"Qdrant collection '{target_collection}' dense vector dimension mismatch: "
                f"expected {settings.DENSE_EMBEDDING_DIM} (model '{settings.DENSE_EMBEDDING_MODEL}'), "
                f"found {existing_dim}. Run `python backend/scripts/reindex_qdrant.py` to perform "
                "a safe blue-green reindex without dropping existing data."
            )

        _mark_collection_initialized(client, target_collection)
        logger.info("Qdrant collection '%s' already exists (dense dim=%s).", target_collection, existing_dim)


def upsert_chunks_to_qdrant(
    chunks: List[Dict[str, Any]],
    embeddings: List[Dict[str, Any]],
    client: Optional[QdrantClient] = None,
    collection_name: Optional[str] = None,
) -> List[str]:
    """
    Upserts chunks along with their dense and sparse vector representations into Qdrant.
    Returns list of point IDs upserted. Propagates errors without swallowing.
    """
    if len(chunks) != len(embeddings):
        raise ValueError(
            f"Chunks/embeddings length mismatch: {len(chunks)} chunks vs {len(embeddings)} embeddings."
        )

    if client is None:
        client = get_qdrant_client()

    target_collection = collection_name or settings.QDRANT_COLLECTION_NAME
    init_qdrant_collection(client, collection_name=target_collection)

    from qdrant_client.models import PointStruct, SparseVector

    points: List[PointStruct] = []
    point_ids: List[str] = []

    for chunk, emb in zip(chunks, embeddings):
        point_id = str(chunk.get("qdrant_id") or chunk.get("id"))
        point_ids.append(point_id)

        sparse_data = emb.get("sparse", {})
        sparse_vec = SparseVector(
            indices=sparse_data.get("indices", []),
            values=sparse_data.get("values", []),
        )

        payload = {
            "chunk_id": point_id,
            "paper_id": chunk.get("paper_id"),
            "owner_id": chunk.get("owner_id"),
            "paper_title": chunk.get("paper_title"),
            "authors": chunk.get("authors", []),
            "year": chunk.get("year"),
            "field": chunk.get("field"),
            "section": chunk.get("section"),
            "page_start": chunk.get("page_start"),
            "page_end": chunk.get("page_end"),
            "text": chunk.get("text"),
            "token_count": chunk.get("token_count", 0),
        }

        points.append(
            PointStruct(
                id=point_id,
                vector={
                    "dense": emb["dense"],
                    "sparse": sparse_vec,
                },
                payload=payload,
            )
        )

    if points:
        client.upsert(collection_name=target_collection, points=points)
        logger.info("Upserted %d chunks into Qdrant collection '%s'.", len(points), target_collection)

    return point_ids


def delete_paper_vectors(
    paper_id: str,
    owner_id: Optional[str] = None,
    client: Optional[QdrantClient] = None,
    collection_name: Optional[str] = None,
) -> None:
    """Delete all Qdrant vector points belonging to the specified paper_id (and owner_id if provided)."""
    if client is None:
        client = get_qdrant_client()

    target_collection = collection_name or settings.QDRANT_COLLECTION_NAME
    if not _collection_exists(client, target_collection):
        logger.info(
            "Qdrant collection '%s' does not exist; skipping delete for paper '%s'.",
            target_collection,
            paper_id,
        )
        return

    from qdrant_client.models import FieldCondition, Filter, MatchValue

    must_conditions = [
        FieldCondition(
            key="paper_id",
            match=MatchValue(value=paper_id),
        )
    ]
    if owner_id is not None:
        must_conditions.append(
            FieldCondition(
                key="owner_id",
                match=MatchValue(value=owner_id),
            )
        )

    client.delete(
        collection_name=target_collection,
        points_selector=Filter(must=must_conditions),
    )
    logger.info("Deleted Qdrant vectors for paper '%s' in collection '%s'.", paper_id, target_collection)
