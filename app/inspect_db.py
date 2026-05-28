"""Print every chunk currently stored in Chroma.

This answers the question: "What did ingestion actually put into the vector
database?" It does not perform retrieval and does not call the LLM.
"""

try:
    from .rag_utils import load_indexed_documents, load_vectorstore
except ImportError:
    from rag_utils import load_indexed_documents, load_vectorstore


if __name__ == "__main__":
    vectorstore = load_vectorstore()
    documents = load_indexed_documents(vectorstore)

    print(f"Total chunks in vector DB: {len(documents)}")

    for i, document in enumerate(documents, start=1):
        print(f"\n--- Chunk {i} ---")
        print(f"Metadata: {document.metadata}")
        print(document.page_content)
