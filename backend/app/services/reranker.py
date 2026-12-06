from __future__ import annotations

import logging
import os
import threading
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from app.config import settings

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder

logger = logging.getLogger(__name__)


class Reranker:
    """
    Cross-Encoder Reranker to accurately score and re-order (query, document) pairs.
    Filters top candidates (e.g. 20) down to the most relevant top-K (e.g. 5).
    """

    _instance = None
    _class_lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        if cls._instance is None:
            with cls._class_lock:
                if cls._instance is None:
                    instance = super(Reranker, cls).__new__(cls)
                    instance._initialized = False
                    cls._instance = instance
        return cls._instance

    def __init__(self, model_name: Optional[str] = None):
        with self._class_lock:
            if getattr(self, "_initialized", False):
                return

            self.model_name = model_name or getattr(
                settings, "RERANKER_MODEL_NAME", "cross-encoder/ms-marco-MiniLM-L-6-v2"
            )
            self._model = None
            self._model_lock = threading.RLock()
            self._initialized = True

    @classmethod
    def reset_instance(cls) -> None:
        """Reset the singleton instance so callers or tests can switch models cleanly."""
        with cls._class_lock:
            cls._instance = None

    @property
    def model(self) -> CrossEncoder:
        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    from sentence_transformers import CrossEncoder

                    logger.info("Loading CrossEncoder model: %s", self.model_name)
                    persistent_dir = settings.resolved_model_cache_dir
                    cache_candidates: List[Optional[str]] = []
                    if os.path.isdir(persistent_dir):
                        cache_candidates.append(persistent_dir)
                    cache_candidates.append(None)

                    last_exc: Optional[Exception] = None
                    for cache_folder in cache_candidates:
                        try:
                            kwargs: Dict[str, Any] = {"local_files_only": True}
                            if cache_folder is not None:
                                kwargs["cache_folder"] = cache_folder
                            self._model = CrossEncoder(self.model_name, **kwargs)
                            logger.info(
                                "Loaded CrossEncoder '%s' from local cache (%s).",
                                self.model_name,
                                cache_folder or "default HuggingFace cache",
                            )
                            return self._model
                        except Exception as exc:
                            last_exc = exc

                    if settings.is_offline_mode:
                        raise RuntimeError(
                            f"Offline mode active and CrossEncoder model '{self.model_name}' "
                            f"not found in local cache (checked default HF cache and '{persistent_dir}')."
                        ) from last_exc

                    os.makedirs(persistent_dir, exist_ok=True)
                    logger.info(
                        "Local CrossEncoder cache unavailable for '%s'; downloading into %s.",
                        self.model_name,
                        persistent_dir,
                    )
                    self._model = CrossEncoder(self.model_name, cache_folder=persistent_dir)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = 5,
    ) -> List[Dict[str, Any]]:
        """
        Reranks a list of candidate chunk dicts against a query using CrossEncoder.
        Each candidate dict must contain a 'text' field.
        Returns up to top_k copied candidate dicts sorted by rerank_score descending,
        with 'rerank_applied' set to True on success or False on fallback.
        """
        if not candidates or top_k <= 0:
            return []

        try:
            pairs = [[query, c.get("text", "")] for c in candidates]
            with self._model_lock:
                scores = self.model.predict(pairs)

            ranked_results: List[Dict[str, Any]] = []
            for score, candidate in zip(scores, candidates):
                cand_copy = dict(candidate)
                cand_copy["rerank_score"] = float(score)
                cand_copy["rerank_applied"] = True
                ranked_results.append(cand_copy)

            ranked_results.sort(key=lambda x: x["rerank_score"], reverse=True)
            return ranked_results[:top_k]
        except Exception as e:
            logger.warning("Reranker failed with error: %s. Falling back to original candidate order.", e)
            fallback_results: List[Dict[str, Any]] = []
            for candidate in candidates[:top_k]:
                cand_copy = dict(candidate)
                cand_copy["rerank_applied"] = False
                fallback_results.append(cand_copy)
            return fallback_results
