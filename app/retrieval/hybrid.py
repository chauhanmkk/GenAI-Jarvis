"""Hybrid retrieval using Reciprocal Rank Fusion.

Hybrid retrieval combines two useful but different signals:

- Dense retrieval: semantic similarity from embeddings.
- BM25 retrieval: exact/lexical matching from query terms.

The two systems produce scores on different scales, so we do not directly add
their raw scores. Instead, we use Reciprocal Rank Fusion (RRF), which combines
rank positions. A document ranked #1 by BM25 and #3 by dense retrieval should
beat a document that appears weakly in only one list.
"""

from langchain_core.documents import Document

try:
    from ..config import (
        BM25_FETCH_K,
        BM25_RRF_WEIGHT,
        DENSE_FETCH_K,
        DENSE_RRF_WEIGHT,
        DEFAULT_TOP_K,
        RRF_K,
    )
    from .bm25 import BM25Retriever
    from .dense import DenseRetriever
except ImportError:
    from config import (
        BM25_FETCH_K,
        BM25_RRF_WEIGHT,
        DENSE_FETCH_K,
        DENSE_RRF_WEIGHT,
        DEFAULT_TOP_K,
        RRF_K,
    )
    from retrieval.bm25 import BM25Retriever
    from retrieval.dense import DenseRetriever


def document_key(document):
    """Return a stable key for de-duplicating chunks across retrievers."""

    return document.metadata.get("chunk_index", document.page_content[:120])


def clone_with_retrieval_metadata(document, score, matched_by):
    """Copy a document and attach debug-friendly retrieval metadata.

    We copy instead of mutating the original Chroma document because the same
    document object may be reused elsewhere. Metadata like `retrieval_score` is
    runtime/debug information, not source document information.
    """

    metadata = dict(document.metadata)
    metadata["retrieval_score"] = round(score, 6)
    metadata["matched_by"] = sorted(matched_by)
    return Document(page_content=document.page_content, metadata=metadata)


class HybridRetriever:
    """Combine dense and BM25 candidates into one ranked result list."""

    def __init__(
        self,
        vectorstore,
        documents,
        dense_fetch_k=DENSE_FETCH_K,
        bm25_fetch_k=BM25_FETCH_K,
    ):
        """Create dense and BM25 retrievers from shared indexed chunks."""

        self.dense = DenseRetriever(vectorstore)
        self.bm25 = BM25Retriever(documents)
        self.dense_fetch_k = dense_fetch_k
        self.bm25_fetch_k = bm25_fetch_k

    def retrieve(self, query, top_k=DEFAULT_TOP_K):
        """Retrieve chunks using dense + BM25 + RRF.

        Args:
            query: User question.
            top_k: Final number of chunks to return to the QA chain.

        Returns:
            A ranked list of `Document` objects. Each result includes metadata
            showing the fused retrieval score and which retrievers matched it.
        """

        dense_results = self.dense.retrieve(query, k=self.dense_fetch_k)
        bm25_results = self.bm25.retrieve(query, k=self.bm25_fetch_k)

        fused = {}

        # Each candidate contributes weight / (RRF_K + rank). Rank starts at 1.
        # This rewards documents that appear near the top of either list, and
        # rewards them more if both retrievers agree.
        ranked_lists = [
            ("dense", DENSE_RRF_WEIGHT, dense_results),
            ("bm25", BM25_RRF_WEIGHT, bm25_results),
        ]

        for retriever_name, weight, results in ranked_lists:
            for rank, document in enumerate(results, start=1):
                key = document_key(document)
                fused.setdefault(
                    key,
                    {
                        "document": document,
                        "score": 0.0,
                        "matched_by": set(),
                    },
                )
                fused[key]["score"] += weight / (RRF_K + rank)
                fused[key]["matched_by"].add(retriever_name)

        ranked = sorted(
            fused.values(),
            # Scores that differ only in small decimal places are
            # usually equivalent for a small learning corpus. Rounding creates
            # stable, readable ordering for related chunks, then `chunk_index`
            # keeps sections in the same order as the source document.
            key=lambda item: (
                -round(item["score"], 2),
                item["document"].metadata.get("chunk_index", 999999),
            ),
        )

        return [
            clone_with_retrieval_metadata(
                item["document"],
                score=item["score"],
                matched_by=item["matched_by"],
            )
            for item in ranked[:top_k]
        ]
