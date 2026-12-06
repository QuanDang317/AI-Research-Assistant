from __future__ import annotations

import logging
from collections import defaultdict
from typing import TYPE_CHECKING, Any, Dict, List, Optional

from app.config import settings
from app.db.qdrant import get_qdrant_client, wait_for_rehydration
from app.services.embedder import Embedder
from app.services.reranker import Reranker

if TYPE_CHECKING:
    from qdrant_client import QdrantClient
    from qdrant_client.models import Filter

logger = logging.getLogger(__name__)


class RetrievalError(RuntimeError):
    """Raised when both dense and sparse Qdrant retrieval queries fail."""


class HybridRetriever:
    """
    Hybrid Retriever combining Dense Semantic Search and Sparse BM25 Search
    using Reciprocal Rank Fusion (RRF) and Cross-Encoder Reranking.
    """

    def __init__(
        self,
        client: Optional[QdrantClient] = None,
        embedder: Optional[Embedder] = None,
        reranker: Optional[Reranker] = None,
        rrf_k: int = 60,
        collection_name: Optional[str] = None,
    ):
        self._client = client
        self._embedder = embedder
        self._reranker = reranker
        self.rrf_k = rrf_k
        self.collection_name = collection_name or settings.QDRANT_COLLECTION_NAME

    @property
    def client(self) -> QdrantClient:
        if self._client is None:
            self._client = get_qdrant_client()
        return self._client

    @client.setter
    def client(self, value: Optional[QdrantClient]) -> None:
        self._client = value

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = Embedder()
        return self._embedder

    @embedder.setter
    def embedder(self, value: Optional[Embedder]) -> None:
        self._embedder = value

    @property
    def reranker(self) -> Reranker:
        if self._reranker is None:
            self._reranker = Reranker()
        return self._reranker

    @reranker.setter
    def reranker(self, value: Optional[Reranker]) -> None:
        self._reranker = value

    def build_filter(self, filter_params: Optional[Dict[str, Any]]) -> Optional[Filter]:
        """
        Builds Qdrant Filter object from dictionary criteria.
        Supports owner_id, paper_ids, year_min/year_max, fields/field, and authors.
        """
        if not filter_params:
            return None

        from qdrant_client.models import (
            FieldCondition,
            Filter,
            MatchAny,
            MatchValue,
            Range,
        )

        conditions = []

        # Filter by Owner ID (multi-tenant isolation)
        if filter_params.get("owner_id"):
            conditions.append(
                FieldCondition(
                    key="owner_id",
                    match=MatchValue(value=str(filter_params["owner_id"])),
                )
            )

        # Filter by specific paper IDs
        if filter_params.get("paper_ids"):
            paper_ids = filter_params["paper_ids"]
            if isinstance(paper_ids, list):
                if len(paper_ids) == 1:
                    conditions.append(
                        FieldCondition(key="paper_id", match=MatchValue(value=paper_ids[0]))
                    )
                elif len(paper_ids) > 1:
                    conditions.append(
                        FieldCondition(key="paper_id", match=MatchAny(any=paper_ids))
                    )
            elif isinstance(paper_ids, str):
                conditions.append(
                    FieldCondition(key="paper_id", match=MatchValue(value=paper_ids))
                )

        # Filter by Publication Year
        if filter_params.get("year_min") is not None or filter_params.get("year_max") is not None:
            range_args = {}
            if filter_params.get("year_min") is not None:
                range_args["gte"] = filter_params["year_min"]
            if filter_params.get("year_max") is not None:
                range_args["lte"] = filter_params["year_max"]
            conditions.append(
                FieldCondition(key="year", range=Range(**range_args))
            )

        # Filter by Research Fields (supports 'fields' list or single 'field')
        fields_val = filter_params.get("fields") or filter_params.get("field")
        if fields_val:
            if isinstance(fields_val, list):
                if len(fields_val) == 1:
                    conditions.append(
                        FieldCondition(key="field", match=MatchValue(value=fields_val[0]))
                    )
                elif len(fields_val) > 1:
                    conditions.append(
                        FieldCondition(key="field", match=MatchAny(any=fields_val))
                    )
            elif isinstance(fields_val, str):
                conditions.append(
                    FieldCondition(key="field", match=MatchValue(value=fields_val))
                )

        # Filter by Authors
        authors_val = filter_params.get("authors")
        if authors_val:
            author_list = authors_val if isinstance(authors_val, list) else [authors_val]
            author_list = [a for a in author_list if a]
            if author_list:
                conditions.append(
                    FieldCondition(key="authors", match=MatchAny(any=author_list))
                )

        return Filter(must=conditions) if conditions else None

    def retrieve(
        self,
        query: str,
        filters: Optional[Dict[str, Any]] = None,
        limit: int = 5,
        candidates_k: int = 20,
        apply_rerank: bool = True,
        min_relevance_score: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Executes full Hybrid Retrieval Pipeline:
        1. Query Embedding (Dense + Sparse)
        2. Qdrant Dense Search (candidates_k)
        3. Qdrant Sparse BM25 Search (candidates_k)
        4. Reciprocal Rank Fusion (RRF) to merge candidate lists
        5. Cross-Encoder Reranking to select Top-K most relevant chunks
        """
        wait_for_rehydration(timeout=15.0)
        collection_name = self.collection_name
        query_filter = self.build_filter(filters)

        # 1. Embed query
        embedded = self.embedder.embed_query(query)
        dense_vec = embedded.get("dense", [])
        sparse_data = embedded.get("sparse", {})

        dense_points = []
        sparse_points = []
        failed_branches = 0
        succeeded_branches = 0

        # 2. Dense Search
        if dense_vec:
            try:
                res = self.client.query_points(
                    collection_name=collection_name,
                    query=dense_vec,
                    using="dense",
                    query_filter=query_filter,
                    limit=candidates_k
                )
                dense_points = getattr(res, "points", [])
                succeeded_branches += 1
            except Exception as e:
                failed_branches += 1
                logger.warning(f"Dense search encountered error: {e}")

        # 3. Sparse Search
        if sparse_data.get("indices") and sparse_data.get("values"):
            try:
                from qdrant_client.models import SparseVector

                res = self.client.query_points(
                    collection_name=collection_name,
                    query=SparseVector(
                        indices=sparse_data["indices"],
                        values=sparse_data["values"]
                    ),
                    using="sparse",
                    query_filter=query_filter,
                    limit=candidates_k
                )
                sparse_points = getattr(res, "points", [])
                succeeded_branches += 1
            except Exception as e:
                failed_branches += 1
                logger.warning(f"Sparse search encountered error: {e}")

        if failed_branches > 0 and succeeded_branches == 0:
            raise RetrievalError("All attempted Qdrant retrieval queries failed")

        # 4. Reciprocal Rank Fusion (RRF)
        rrf_scores = defaultdict(float)
        points_map = {}

        for rank, point in enumerate(dense_points, start=1):
            rrf_scores[point.id] += 1.0 / (self.rrf_k + rank)
            points_map[point.id] = point

        for rank, point in enumerate(sparse_points, start=1):
            rrf_scores[point.id] += 1.0 / (self.rrf_k + rank)
            points_map[point.id] = point

        # Rank all unique candidates by RRF score descending
        sorted_ids = sorted(rrf_scores.keys(), key=lambda pid: rrf_scores[pid], reverse=True)

        candidates = []
        for pid in sorted_ids:
            pt = points_map[pid]
            payload = pt.payload or {}
            candidates.append({
                "id": str(pt.id),
                "owner_id": payload.get("owner_id"),
                "paper_id": payload.get("paper_id"),
                "paper_title": payload.get("paper_title"),
                "authors": payload.get("authors", []),
                "year": payload.get("year"),
                "field": payload.get("field"),
                "section": payload.get("section"),
                "page_start": payload.get("page_start"),
                "page_end": payload.get("page_end"),
                "text": payload.get("text", ""),
                "rrf_score": rrf_scores[pid]
            })

        # 5. Cross-Encoder Rerank
        if apply_rerank and candidates:
            top_candidates = candidates[:candidates_k]
            reranked = self.reranker.rerank(query=query, candidates=top_candidates, top_k=limit)
            threshold = (
                settings.RERANK_MIN_RELEVANCE_SCORE
                if min_relevance_score is None
                else min_relevance_score
            )
            if threshold is not None:
                reranked = [
                    item
                    for item in reranked
                    if not (
                        item.get("rerank_applied")
                        and float(item.get("rerank_score", 0.0)) < threshold
                    )
                ]
            return reranked

        return candidates[:limit]
