from typing import Literal

from pydantic import BaseModel, Field


class QueryAnalysis(BaseModel):
    """Structured classification of a user's question."""

    query_type: Literal[
        "factual",
        "conceptual",
        "procedural",
        "comparison",
        "conversational",
    ] = Field(
        description="The primary intent behind the user's question."
    )

    complexity: Literal[
        "simple",
        "moderate",
        "complex",
    ] = Field(
        description=(
            "The reasoning and information complexity required "
            "to answer the question."
        )
    )

    needs_retrieval: bool = Field(
        description=(
            "Whether the question requires searching StudyBuddy's "
            "document knowledge base."
        )
    )

    search_queries: list[str] = Field(
        default_factory=list,
        max_length=3,
        description=(
            "One to three focused search queries if retrieval is "
            "needed. Otherwise, an empty list."
        )
    )

    rationale: str = Field(
        description="Brief explanation for the classification and decision."
    )


class RetrievalAssessment(BaseModel):
    """Structured evaluation of retrieved evidence."""

    sufficient: bool

    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Heuristic confidence in the evidence sufficiency."
    )

    reason: str

    missing_information: list[str] = Field(
        default_factory=list,
    )