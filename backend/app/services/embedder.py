from __future__ import annotations

import logging
import os
import tempfile
import threading
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from app.config import resolve_project_path, settings

if TYPE_CHECKING:
    from fastembed import SparseTextEmbedding, TextEmbedding

logger = logging.getLogger(__name__)


class Embedder:
    """
    Production-ready Hybrid Embedder generating Dense and Sparse vectors.
    Uses ONNX-accelerated BGE and BM25 models with lazy imports, persistent
    local model cache, and strict offline-mode enforcement.
    """

    _instance = None
    _class_lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            with cls._class_lock:
                if cls._instance is None:
                    instance = super(Embedder, cls).__new__(cls)
                    instance._initialized = False
                    cls._instance = instance
        return cls._instance

    def __init__(
        self,
        dense_model_name: Optional[str] = None,
        sparse_model_name: Optional[str] = None,
        cache_dir: Optional[str] = None,
    ):
        with self._class_lock:
            if getattr(self, "_initialized", False):
                return

            self.dense_model_name = dense_model_name or settings.DENSE_EMBEDDING_MODEL
            self.sparse_model_name = sparse_model_name or settings.SPARSE_EMBEDDING_MODEL
            self.cache_dir = resolve_project_path(cache_dir) if cache_dir else None
            self._dense_model = None
            self._sparse_model = None
            self._model_lock = threading.RLock()
            self._initialized = True

    @classmethod
    def reset_instance(cls) -> None:
        """Reset the singleton instance so callers or tests can switch models cleanly."""
        with cls._class_lock:
            cls._instance = None

    def _resolve_fastembed_cache_dirs(self) -> List[str]:
        """Return ordered candidate FastEmbed cache directories, ensuring primary exists."""
        primary = self.cache_dir or settings.resolved_model_cache_dir
        os.makedirs(primary, exist_ok=True)
        temp_cache = os.path.join(tempfile.gettempdir(), "fastembed_cache")
        if os.path.abspath(temp_cache) == os.path.abspath(primary):
            return [primary]
        return [primary, temp_cache]

    def _load_fastembed_model(self, model_cls: Any, model_name: str) -> Any:
        candidates = self._resolve_fastembed_cache_dirs()
        for candidate in candidates:
            if not os.path.isdir(candidate):
                continue
            try:
                model = model_cls(
                    model_name=model_name,
                    cache_dir=candidate,
                    local_files_only=True,
                )
                logger.info("Loaded FastEmbed model '%s' from local cache: %s", model_name, candidate)
                return model
            except Exception as exc:
                logger.debug("Local FastEmbed cache miss for '%s' in %s: %s", model_name, candidate, exc)

        if settings.is_offline_mode:
            raise RuntimeError(
                f"Offline mode active and model '{model_name}' not found in local cache directories: {candidates}"
            )

        primary = candidates[0]
        logger.info("Downloading FastEmbed model '%s' into persistent cache: %s", model_name, primary)
        return model_cls(model_name=model_name, cache_dir=primary)

    @property
    def dense_model(self) -> TextEmbedding:
        if self._dense_model is None:
            with self._model_lock:
                if self._dense_model is None:
                    from fastembed import TextEmbedding

                    logger.info("Loading dense embedding model: %s", self.dense_model_name)
                    self._dense_model = self._load_fastembed_model(
                        TextEmbedding,
                        self.dense_model_name,
                    )
        return self._dense_model

    @property
    def sparse_model(self) -> SparseTextEmbedding:
        if self._sparse_model is None:
            with self._model_lock:
                if self._sparse_model is None:
                    from fastembed import SparseTextEmbedding

                    logger.info("Loading sparse embedding model: %s", self.sparse_model_name)
                    self._sparse_model = self._load_fastembed_model(
                        SparseTextEmbedding,
                        self.sparse_model_name,
                    )
        return self._sparse_model

    def embed_texts(self, texts: List[str]) -> List[Dict[str, Any]]:
        """
        Embeds a list of texts into both dense and sparse representations.
        Returns:
            [
                {
                    "dense": list of floats,
                    "sparse": {"indices": list of ints, "values": list of floats}
                },
                ...
            ]
        """
        if not texts:
            return []

        with self._model_lock:
            dense_raw = list(self.dense_model.embed(texts))
            dense_vectors = [v.tolist() for v in dense_raw]

            sparse_raw = list(self.sparse_model.embed(texts))
            sparse_vectors = [
                {
                    "indices": s.indices.tolist(),
                    "values": s.values.tolist(),
                }
                for s in sparse_raw
            ]

        return [
            {"dense": d, "sparse": s}
            for d, s in zip(dense_vectors, sparse_vectors)
        ]

    def embed_query(self, query: str) -> Dict[str, Any]:
        """Embeds a single query string for hybrid retrieval."""
        results = self.embed_texts([query])
        if results:
            return results[0]
        return {
            "dense": [],
            "sparse": {"indices": [], "values": []},
        }
