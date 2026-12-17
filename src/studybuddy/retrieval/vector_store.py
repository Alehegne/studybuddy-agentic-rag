
from uuid import NAMESPACE_URL, uuid5

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams


def create_vector_store(
    documents: list[Document],
    embeddings: Embeddings,
    collection_name: str = "studybuddy_chunks",
):
    if not documents:
        raise ValueError("Cannot index an empty document list")

    # Determine vector size from the actual embedding model.
    dimension = len(embeddings.embed_query("dimension probe"))

    # Start an ephemeral local Qdrant instance.
    client = QdrantClient(":memory:")

    # Explicitly create a collection with the correct vector size.
    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(
            size=dimension,
            distance=Distance.COSINE,
        ),
    )

    vector_store = QdrantVectorStore(
        client=client,
        collection_name=collection_name,
        embedding=embeddings,
        distance=Distance.COSINE,
    )

    # Qdrant point IDs should be valid UUIDs or integers.
    # UUID5 makes IDs deterministic across repeated indexing runs.
    ids = [
        str(uuid5(NAMESPACE_URL, doc.metadata["chunk_id"]))
        for doc in documents
    ]

    vector_store.add_documents(
        documents=documents,
        ids=ids,
    )

    return client, vector_store
