from langgraph.graph import StateGraph, START, END

from studybuddy.graph.state import StudyBuddyState
from studybuddy.graph.routing import (
    route_after_analysis,
    route_after_evaluation,
)
from studybuddy.graph.analysis import create_query_analysis_node


def build_studybuddy_graph(llm):

    graph = StateGraph(StudyBuddyState)

    analyze_query = create_query_analysis_node(llm)

    graph.add_node("analyze_query", analyze_query)

    # Remaining nodes are still placeholders.
    graph.add_node("retrieve", lambda state: {})
    graph.add_node("evaluate_retrieval", lambda state: {})
    graph.add_node("rewrite_query", lambda state: {})
    graph.add_node("generate_answer", lambda state: {})
    graph.add_node("direct_answer", lambda state: {})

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