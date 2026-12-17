
from collections import defaultdict
from hashlib import sha256

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter


def chunk_documents(
    documents: list[Document],
    chunk_size: int = 400,
    chunk_overlap: int = 60,
) -> list[Document]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")

    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError(
            "chunk_overlap must be non-negative and smaller than chunk_size"
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        add_start_index=True,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = splitter.split_documents(documents)

    counters = defaultdict(int)

    for chunk in chunks:
        document_id = chunk.metadata["document_id"]
        chunk_index = counters[document_id]
        counters[document_id] += 1

        chunk_content = chunk.page_content
        start_index = chunk.metadata.get("start_index", -1)

        identity = (
            f"{document_id}:{start_index}:{chunk_content}"
        )

        chunk.metadata["chunk_index"] = chunk_index
        chunk.metadata["chunk_size"] = chunk_size
        chunk.metadata["chunk_overlap"] = chunk_overlap
        chunk.metadata["chunk_id"] = sha256(
            identity.encode("utf-8")
        ).hexdigest()

    return chunks
