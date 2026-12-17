
from typing import Literal

from pydantic import BaseModel, Field


class QueryAnalysis(BaseModel):
    query_type: Literal[
        "factual",
        "conceptual",
        "procedural",
        "comparison",
        "conversational",
    ]

    complexity: Literal[
        "simple",
        "moderate",
        "complex",
    ]

    needs_retrieval: bool

    search_queries: list[str] = Field(
        default_factory=list,
        max_length=3,
    )

    rationale: str


class RetrievalAssessment(BaseModel):
    sufficient: bool

    confidence: float = Field(
        ge=0.0,
        le=1.0,
    )

    reason: str

    missing_information: list[str] = Field(
        default_factory=list,
    )
