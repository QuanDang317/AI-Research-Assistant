import logging
from fastapi import APIRouter, Depends, HTTPException
from app.api.deps import get_current_user
from app.core.rate_limit import enforce_api_rate_limit
from app.models.user import User
from app.schemas.chat import (
    SearchRequest,
    SearchResponse,
    SearchResultChunk,
    build_retriever_filters,
)
from app.services.query_processor import QueryProcessor

try:
    from app.services.retriever import HybridRetriever, RetrievalError
except ImportError:
    from app.services.retriever import HybridRetriever

    class RetrievalError(Exception):
        pass


logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/v1/search", tags=["search"])

retriever = HybridRetriever()
query_processor = QueryProcessor(retriever=retriever)


@router.post("", response_model=SearchResponse)
def search_papers(
    request: SearchRequest,
    current_user: User = Depends(get_current_user),
    _: None = Depends(enforce_api_rate_limit),
):
    """
    Search indexed research papers using Hybrid Search (Dense + Sparse BM25),
    Reciprocal Rank Fusion (RRF), and Cross-Encoder Reranking.
    """
    filters_dict = build_retriever_filters(request.filters, request.paper_ids) or {}
    filters_dict["owner_id"] = current_user.id

    try:
        if request.use_multi_query:
            chunks = query_processor.multi_query_retrieve(
                query=request.query,
                filters=filters_dict,
                limit=request.limit,
            )
        else:
            chunks = retriever.retrieve(
                query=request.query,
                filters=filters_dict,
                limit=request.limit,
                apply_rerank=True,
            )
    except RetrievalError as exc:
        logger.error("Retrieval failure during search: %s", exc)
        raise HTTPException(status_code=503, detail="Search index temporarily unavailable")

    results = [
        SearchResultChunk(
            id=c["id"],
            paper_id=c.get("paper_id") or "",
            paper_title=c.get("paper_title") or "Unknown Paper",
            section=c.get("section"),
            page_start=c.get("page_start"),
            page_end=c.get("page_end"),
            text=c.get("text") or "",
            score=c["rerank_score"] if c.get("rerank_score") is not None else c.get("rrf_score"),
        )
        for c in chunks
    ]

    return SearchResponse(
        query=request.query,
        total_results=len(results),
        results=results,
    )
