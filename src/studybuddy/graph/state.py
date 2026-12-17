
from typing import Annotated, Literal, TypedDict,Any

from langchain_core.documents import Document
from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


QueryType = Literal[
    "factual",
    "conceptual",
    "procedural",
    "comparison",
    "conversational",
]

QueryComplexity = Literal[
    "simple",
    "moderate",
    "complex",
]


class StudyBuddyState(TypedDict, total=False):

    # Conversation
    messages: Annotated[list[AnyMessage], add_messages]

    # Original user request
    question: str

    # Query analysis
    query_type: QueryType
    complexity: QueryComplexity
    needs_retrieval: bool
    analysis_rationale: str

    # Retrieval planning
    search_queries: list[str]
    retrieval_k: int

    # Retrieved evidence
    retrieved_documents: list[Document]
    retrieval_attempts: int
    retrieval_trace: list[dict[str, Any]]

    # Retrieval evaluation
    retrieval_sufficient: bool
    retrieval_confidence: float
    retrieval_reason: str
    missing_information: list[str]
    

    # Final response
    answer: str
    answer_confidence: float
    citations: list[dict]
    insufficient_evidence: bool

    # Diagnostics
    errors: list[str]
