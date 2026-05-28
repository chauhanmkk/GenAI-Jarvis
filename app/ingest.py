"""Rebuild the Chroma vector index from the knowledge file.

Run from the project root:

    .\\.venv\\Scripts\\python.exe app\\ingest.py

This script is intentionally small because the reusable ingestion logic lives
in `rag_utils.py`. Keeping scripts thin makes the project easier to scale.
"""

try:
    from .rag_utils import build_vectorstore
except ImportError:
    from rag_utils import build_vectorstore


if __name__ == "__main__":
    # reset=True gives a clean rebuild. This prevents stale or duplicate chunks
    # from silently affecting retrieval experiments.
    vectorstore, chunks = build_vectorstore(reset=True)

    print(f"Total chunks indexed: {len(chunks)}")
    print(f"Collection count: {vectorstore._collection.count()}")

    # Print a small preview so you can quickly verify that Markdown metadata is
    # being attached before moving on to retrieval tests.
    for i, chunk in enumerate(chunks[:3], start=1):
        print(f"\n--- Chunk {i} ---")
        print(chunk.metadata)
        print(chunk.page_content[:500])
