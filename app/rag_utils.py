"""Document ingestion and Chroma helpers for the RAG app.

This module deliberately does *not* decide how retrieval ranking works. Its job
is lower-level:

1. Load the source knowledge file.
2. Split it into meaningful chunks.
3. Store/read those chunks in Chroma.

Keeping ingestion separate from retrieval is useful because you can experiment
with BM25, dense retrieval, reranking, or parent-child retrieval without
rewriting the ingestion pipeline every time.
"""

import shutil

from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import Chroma
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter

try:
    from .config import (
        CHROMA_DIR,
        CHUNK_OVERLAP,
        CHUNK_SIZE,
        COLLECTION_NAME,
        EMBEDDING_MODEL,
        KNOWLEDGE_FILE,
        PROJECT_DIR,
    )
except ImportError:
    from config import (
        CHROMA_DIR,
        CHUNK_OVERLAP,
        CHUNK_SIZE,
        COLLECTION_NAME,
        EMBEDDING_MODEL,
        KNOWLEDGE_FILE,
        PROJECT_DIR,
    )


def get_embedding_model():
    """Create the embedding model used by Chroma.

    We keep this behind a function instead of a global object because model
    clients can open network/local-server resources. Creating them only when
    needed makes scripts and tests less surprising.
    """

    return OllamaEmbeddings(model=EMBEDDING_MODEL)


def load_and_split_documents():
    """Load `knowledge/personal.md` and split it into RAG-friendly chunks.

    Why Markdown-aware splitting first?
    -----------------------------------
    A Markdown document already tells us its structure through `#`, `##`, and
    `###` headings. If we split purely by character count, the retriever may see
    chunks that mix unrelated sections or lose the heading that explains a list.

    The pipeline is:
    1. Split by Markdown headers so each chunk carries section/topic metadata.
    2. Use recursive character splitting only if a section is still too large.
    3. Add stable metadata like `chunk_index` and source path for debugging.
    """

    documents = TextLoader(str(KNOWLEDGE_FILE), encoding="utf-8").load()

    markdown_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=[
            ("#", "section"),
            ("##", "topic"),
            ("###", "subtopic"),
        ],
        strip_headers=False,
    )

    markdown_chunks = []
    for document in documents:
        for chunk in markdown_splitter.split_text(document.page_content):
            # Preserve loader metadata such as source file path, then add
            # Markdown-derived metadata like section/topic/subtopic.
            chunk.metadata.update(document.metadata)
            markdown_chunks.append(chunk)

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = [
        chunk
        for chunk in text_splitter.split_documents(markdown_chunks)
        # The generated snapshot title has almost no answer value. Filtering it
        # reduces noise without hardcoding any user-specific query terms.
        if not str(chunk.metadata.get("section", "")).startswith("Mohit")
    ]

    for index, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = index
        chunk.metadata["source"] = str(KNOWLEDGE_FILE.relative_to(PROJECT_DIR))

    return chunks


def reset_chroma_dir():
    """Delete the persisted Chroma directory before a clean rebuild.

    Re-ingestion should be deterministic. If we append new chunks to an old
    vector DB, retrieval can become confusing because stale or duplicate chunks
    may still exist. This helper removes only the configured Chroma directory
    and verifies that it is inside the project before deleting anything.
    """

    resolved = CHROMA_DIR.resolve()
    project = PROJECT_DIR.resolve()
    if resolved.exists() and project in resolved.parents:
        shutil.rmtree(resolved)


def build_vectorstore(reset=False):
    """Build or update the Chroma vector store from current chunks.

    Args:
        reset: When True, delete the old Chroma database first. In this project
            ingestion uses reset=True because the knowledge base is small and a
            clean rebuild is easier to reason about while learning.

    Returns:
        A tuple of `(vectorstore, chunks)` so scripts can print both the Chroma
        collection count and the source chunks used to create it.
    """

    if reset:
        reset_chroma_dir()

    chunks = load_and_split_documents()
    ids = [f"personal-{chunk.metadata['chunk_index']}" for chunk in chunks]

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=get_embedding_model(),
        ids=ids,
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_DIR),
    )

    return vectorstore, chunks


def load_vectorstore():
    """Open the persisted Chroma vector store.

    This does not rebuild embeddings. It simply connects to the stored Chroma
    collection so retrieval, inspection, FastAPI, and Streamlit can reuse the
    same indexed chunks.
    """

    return Chroma(
        collection_name=COLLECTION_NAME,
        persist_directory=str(CHROMA_DIR),
        embedding_function=get_embedding_model(),
    )


def load_indexed_documents(vectorstore):
    """Read all stored chunks from Chroma as LangChain `Document` objects.

    BM25 needs raw text documents at runtime. Instead of keeping a separate
    BM25 persistence layer, we read the canonical chunks back from Chroma and
    build the BM25 index in memory.
    """

    data = vectorstore.get(include=["documents", "metadatas"])
    return [
        Document(page_content=text, metadata=metadata or {})
        for text, metadata in zip(data["documents"], data["metadatas"])
    ]
