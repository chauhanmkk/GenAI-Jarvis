"""BM25 lexical retrieval.

BM25 is a classic search ranking algorithm. Unlike embeddings, it does not try
to understand meaning. It scores documents by how strongly query terms appear
in each document, while accounting for term frequency and document length.

Why add BM25 to this RAG app?
----------------------------
Dense retrieval can miss exact terms such as "LLM", "KV cache", "@Async", or
company/product names. BM25 is strong for those exact lexical matches, so it is
a good complement to vector search.
"""

import re

from rank_bm25 import BM25Okapi


TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9@+#.]+")


def tokenize(text):
    """Convert text into normalized BM25 tokens.

    This tokenizer is intentionally generic. It does not remove user-specific
    terms like names, because the retriever should work for any knowledge file.

    We keep tokens longer than 2 characters to reduce noise from tiny words like
    "is" or "to" without maintaining a hardcoded stopword list.
    """

    return [
        token.lower()
        for token in TOKEN_PATTERN.findall(text)
        if len(token) > 2
    ]


def document_search_text(document):
    """Build the text BM25 should index for one chunk.

    We include both page content and metadata. Metadata matters because
    Markdown splitting stores headings like `section`, `topic`, and `subtopic`;
    those headings are often exactly what users ask about.
    """

    metadata_text = " ".join(str(value) for value in document.metadata.values())
    return f"{document.page_content}\n{metadata_text}"


class BM25Retriever:
    """In-memory BM25 retriever built from Chroma's stored chunks."""

    def __init__(self, documents):
        """Create a BM25 index from already-indexed documents.

        The project knowledge base is small, so rebuilding BM25 at app startup
        is simple and fast. For a larger system, you might persist this index or
        use a real search engine such as Elasticsearch/OpenSearch.
        """

        self.documents = documents
        self.tokenized_documents = [
            tokenize(document_search_text(document))
            for document in documents
        ]
        self.index = BM25Okapi(self.tokenized_documents)

    def retrieve(self, query, k):
        """Return the top-k chunks ranked by BM25 lexical score."""

        query_tokens = tokenize(query)

        # Empty token lists can happen for very short/odd input. Returning no
        # BM25 results lets dense retrieval still handle the query.
        if not query_tokens:
            return []

        scores = self.index.get_scores(query_tokens)
        ranked_indexes = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True,
        )

        results = []
        for index in ranked_indexes:
            if scores[index] <= 0:
                continue

            # A single overlapping token can be very misleading. For example,
            # a generic word like "has" might appear in an unrelated chunk and
            # technically produce a BM25 score. Instead of maintaining a
            # hardcoded stopword list, we use a generic quality rule: BM25 only
            # contributes a result when at least two unique query tokens match
            # the document, unless the query itself has only one useful token.
            overlap = set(query_tokens) & set(self.tokenized_documents[index])
            if len(query_tokens) > 1 and len(overlap) < 2:
                continue

            results.append(self.documents[index])
            if len(results) == k:
                break

        return results
