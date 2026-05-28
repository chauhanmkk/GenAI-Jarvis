"""Inspect hybrid retrieval results without calling the LLM.

This script is useful because retrieval and generation are separate problems.
If the right chunks are not shown here, fix retrieval first. If the right
chunks are shown here but the answer is bad, fix prompt/model behavior next.
"""

try:
    from .config import DEFAULT_TOP_K
    from .rag_utils import load_indexed_documents, load_vectorstore
    from .retrieval.hybrid import HybridRetriever
except ImportError:
    from config import DEFAULT_TOP_K
    from rag_utils import load_indexed_documents, load_vectorstore
    from retrieval.hybrid import HybridRetriever


if __name__ == "__main__":
    vectorstore = load_vectorstore()
    documents = load_indexed_documents(vectorstore)
    retriever = HybridRetriever(vectorstore, documents)

    queries = [
        "What is Mohit's fitness goal?",
        "What LLM topics has Mohit studied?",
        "What is Mohit's salary?",
        "What companies has Mohit worked at?",
    ]

    for query in queries:
        print(f"\n\nQUERY: {query}")
        results = retriever.retrieve(query, top_k=DEFAULT_TOP_K + 2)

        for i, doc in enumerate(results, start=1):
            print(f"\n--- Result {i} ---")
            print(doc.metadata)
            print(doc.page_content)
