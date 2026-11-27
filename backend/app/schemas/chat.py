from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class ChatFilters(BaseModel):
    year_min: Optional[int] = None
    year_max: Optional[int] = None
    fields: Optional[List[str]] = None
    authors: Optional[List[str]] = None


def build_retriever_filters(
    filters: Optional[ChatFilters],
    paper_ids: Optional[List[str]] = None,
) -> Optional[Dict[str, Any]]:
    """Build a normalized retriever filter dictionary from request filters and paper_ids."""
    filters_dict: Dict[str, Any] = {}
    if filters:
        if filters.year_min is not None:
            filters_dict["year_min"] = filters.year_min
        if filters.year_max is not None:
            filters_dict["year_max"] = filters.year_max
        if filters.fields:
            cleaned_fields = [f.strip() for f in filters.fields if f and f.strip()]
            if cleaned_fields:
                filters_dict["fields"] = cleaned_fields
        if filters.authors:
            cleaned_authors = [a.strip() for a in filters.authors if a and a.strip()]
            if cleaned_authors:
                filters_dict["authors"] = cleaned_authors

    if paper_ids:
        cleaned_ids = [pid.strip() for pid in paper_ids if pid and pid.strip()]
        if cleaned_ids:
            filters_dict["paper_ids"] = cleaned_ids

    return filters_dict if filters_dict else None


class ChatRequest(BaseModel):
    conversation_id: Optional[str] = None
    query: str
    filters: Optional[ChatFilters] = None
    paper_ids: Optional[List[str]] = None
    top_k: int = Field(default=5, ge=1, le=20)


class Citation(BaseModel):
    chunk_id: Optional[str] = None
    paper_id: str
    paper_title: str
    section: Optional[str] = None
    page: Optional[int] = None
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    chunk_text: str
    relevance_score: Optional[float] = None
    verified: bool = True


class ChatResponse(BaseModel):
    conversation_id: str
    answer: str
    citations: List[Citation] = []
    retrieved_sources: List[Citation] = []
    unresolved_citations: List[str] = []
    metadata: Dict[str, Any] = {}


class SearchRequest(BaseModel):
    query: str
    filters: Optional[ChatFilters] = None
    paper_ids: Optional[List[str]] = None
    limit: int = Field(default=5, ge=1, le=20)
    use_multi_query: bool = False


class SearchResultChunk(BaseModel):
    id: str
    paper_id: str
    paper_title: str
    section: Optional[str] = None
    page_start: Optional[int] = None
    page_end: Optional[int] = None
    text: str
    score: Optional[float] = None


class SearchResponse(BaseModel):
    query: str
    total_results: int
    results: List[SearchResultChunk]
