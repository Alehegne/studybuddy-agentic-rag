
from collections import defaultdict
from hashlib import sha256
from typing import Any

from langchain_core.documents import Document


# Number of results to retrieve for EACH search query.
RETRIEVAL_DEPTH = {
    "simple": 2,
    "moderate": 4,
    "complex": 6,
}

# Bound the total context passed to later graph nodes.
MAX_FINAL_RESULTS = 10

# RRF smoothing constant.
RRF_K = 60


def _document_key(document: Document) -> str:
    """
    Return a stable identity for a chunk.

    Prefer the deterministic chunk_id created during ingestion.
    Fall back to a content-based SHA-256 identity if unavailable.
    """
    chunk_id = document.metadata.get("chunk_id")

    if chunk_id:
        return str(chunk_id)

    source = str(document.metadata.get("source", ""))
    content = document.page_content.strip()

    return sha256(
        f"{source}\n{content}".encode("utf-8")
    ).hexdigest()


def create_retrieval_node(vector_store: Any):
    """
    Create a LangGraph retrieval node using an existing vector store.
    """

    def retrieve(state: dict) -> dict:
        question = state.get("question", "").strip()

        if not question:
            raise ValueError("Cannot retrieve without an original question.")

        complexity = state.get("complexity", "moderate")
        k = RETRIEVAL_DEPTH.get(complexity, RETRIEVAL_DEPTH["moderate"])

        search_queries = state.get("search_queries") or [question]

        # Remove empty and duplicate queries while preserving order.
        unique_queries = []
        seen_queries = set()

        for query in search_queries:
            query = query.strip()
            normalized = query.casefold()

            if query and normalized not in seen_queries:
                unique_queries.append(query)
                seen_queries.add(normalized)

        if not unique_queries:
            unique_queries = [question]

        # Each chunk is stored once, with ranking information accumulated
        # across all search queries.
        candidates = {}

        retrieval_trace = []

        for query in unique_queries:
            results = vector_store.similarity_search_with_score(
                query,
                k=k,
            )

            retrieval_trace.append({
                "query": query,
                "results_returned": len(results),
            })

            for rank, (document, similarity_score) in enumerate(
                results, start=1
            ):
                key = _document_key(document)

                if key not in candidates:
                    candidates[key] = {
                        "document": document,
                        "rrf_score": 0.0,
                        "matched_queries": [],
                        "similarity_scores": [],
                    }

                candidate = candidates[key]

                # Reciprocal Rank Fusion: combine ranking positions,
                # rather than directly adding similarity scores.
                candidate["rrf_score"] += 1.0 / (RRF_K + rank)

                candidate["matched_queries"].append(query)
                candidate["similarity_scores"].append({
                    "query": query,
                    "score": float(similarity_score),
                    "rank": rank,
                })

        # Highest RRF score first.
        ranked_candidates = sorted(
            candidates.values(),
            key=lambda item: item["rrf_score"],
            reverse=True,
        )

        final_documents = []

        for candidate in ranked_candidates[:MAX_FINAL_RESULTS]:
            original = candidate["document"]

            # Copy metadata to avoid mutating documents held by the store.
            metadata = dict(original.metadata)

            metadata.update({
                "retrieval_rrf_score": candidate["rrf_score"],
                "matched_queries": candidate["matched_queries"],
                "similarity_scores": candidate["similarity_scores"],
            })

            final_documents.append(
                Document(
                    page_content=original.page_content,
                    metadata=metadata,
                )
            )

        previous_attempts = state.get("retrieval_attempts", 0)

        return {
            "retrieved_documents": final_documents,
            "retrieval_k": k,
            "retrieval_attempts": previous_attempts + 1,
            "retrieval_trace": retrieval_trace,
        }

    return retrieve
