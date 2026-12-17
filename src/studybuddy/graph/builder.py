
from langgraph.graph import StateGraph, START, END

from studybuddy.graph.state import StudyBuddyState
from studybuddy.graph.routing import (
    route_after_analysis,
    route_after_evaluation,
)


def analyze_query(state: StudyBuddyState):
    # TODO: Implement Gemini query analysis.
    return {}


def retrieve(state: StudyBuddyState):
    # TODO: Implement Qdrant retrieval.
    return {}


def evaluate_retrieval(state: StudyBuddyState):
    # TODO: Implement Gemini evidence evaluation.
    return {}


def rewrite_query(state: StudyBuddyState):
    # TODO: Implement query reformulation.
    return {}


def generate_answer(state: StudyBuddyState):
    # TODO: Implement grounded answer generation.
    return {}


def direct_answer(state: StudyBuddyState):
    # TODO: Implement direct response generation.
    return {}


def build_studybuddy_graph(llm=None):
    graph = StateGraph(StudyBuddyState)

    graph.add_node("analyze_query", analyze_query)
    graph.add_node("retrieve", retrieve)
    graph.add_node("evaluate_retrieval", evaluate_retrieval)
    graph.add_node("rewrite_query", rewrite_query)
    graph.add_node("generate_answer", generate_answer)
    graph.add_node("direct_answer", direct_answer)

    graph.add_edge(START, "analyze_query")

    graph.add_conditional_edges(
        "analyze_query",
        route_after_analysis,
        {
            "retrieve": "retrieve",
            "direct_answer": "direct_answer",
        },
    )

    graph.add_edge("retrieve", "evaluate_retrieval")

    graph.add_conditional_edges(
        "evaluate_retrieval",
        route_after_evaluation,
        {
            "rewrite_query": "rewrite_query",
            "generate_answer": "generate_answer",
        },
    )

    graph.add_edge("rewrite_query", "retrieve")

    graph.add_edge("generate_answer", END)
    graph.add_edge("direct_answer", END)

    return graph.compile()
