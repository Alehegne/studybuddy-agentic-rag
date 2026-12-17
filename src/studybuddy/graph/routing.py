
MAX_RETRIEVAL_ATTEMPTS = 2


def route_after_analysis(state):
    if state.get("needs_retrieval", True):
        return "retrieve"

    return "direct_answer"


def route_after_evaluation(state):
    if state.get("retrieval_sufficient", False):
        return "generate_answer"

    attempts = state.get("retrieval_attempts", 0)

    if attempts < MAX_RETRIEVAL_ATTEMPTS:
        return "rewrite_query"

    return "generate_answer"
