# Retrieval-Augmented Generation

Retrieval-Augmented Generation (RAG) combines information retrieval
with generative language models.

A typical RAG pipeline has two major phases: indexing and retrieval.

During indexing, source documents are loaded, split into chunks,
converted into vector embeddings, and stored in a vector database.

During retrieval, a user query is converted into an embedding.
The vector database searches for semantically similar chunks.

The retrieved context is then provided to a language model,
which generates an answer grounded in the available information.

RAG can reduce reliance on a language model's parametric knowledge
and make it possible to answer questions about private or specialized
knowledge bases.
