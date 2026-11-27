import logging
import threading
from typing import List, Dict, Any, Optional
from sentence_transformers import CrossEncoder
from app.config import settings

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

    @property
    def model(self) -> CrossEncoder:
        if self._model is None:
            with self._model_lock:
                if self._model is None:
                    logger.info(f"Loading CrossEncoder model: {self.model_name}")
                    try:
                        self._model = CrossEncoder(self.model_name, local_files_only=True)
                    except Exception as exc:
                        logger.info(
                            "Local CrossEncoder cache unavailable for %s (%s); loading from hub.",
                            self.model_name,
                            exc,
                        )
                        self._model = CrossEncoder(self.model_name)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: int = 5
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
            logger.warning(f"Reranker failed with error: {e}. Falling back to original candidate order.")
            fallback_results: List[Dict[str, Any]] = []
            for candidate in candidates[:top_k]:
                cand_copy = dict(candidate)
                cand_copy["rerank_applied"] = False
                fallback_results.append(cand_copy)
            return fallback_results
