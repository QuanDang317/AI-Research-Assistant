from typing import List, Optional
from pydantic import BaseModel, Field


class CompareRequest(BaseModel):
    paper_ids: List[str] = Field(..., max_length=10)
    focus_aspects: Optional[List[str]] = ["method", "dataset", "metrics", "results"]


class ComparisonRow(BaseModel):
    paper_id: str
    paper_title: str
    method: str
    dataset: str
    metric: str
    result: str
    citations: List[str] = []
    evidence_status: str = "verified"


class CompareResponse(BaseModel):
    summary: str
    table: List[ComparisonRow]
    focus_aspects: List[str] = []
    comparison_mode: str = "gemini"
