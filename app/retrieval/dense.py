"""Dense/vector retrieval.

Dense retrieval means:

1. Convert the user query into an embedding vector.
2. Compare that vector with stored chunk vectors in Chroma.
3. Return chunks that are semantically close.

Dense retrieval is good for paraphrases. For example, "body recomposition goal"
can match text that says "lose belly fat and gain muscle" even if the exact
words differ. Its weakness is that exact terms and headings are sometimes
ranked worse than we expect, which is why we combine it with BM25.
"""


class DenseRetriever:
    """Small wrapper around Chroma vector search.

    Wrapping Chroma keeps the rest of the app independent from Chroma's exact
    method names. Later, you can replace Chroma with another vector DB and keep
    the hybrid retrieval interface mostly unchanged.
    """

    def __init__(self, vectorstore):
        """Store the already-open Chroma vector store."""

        self.vectorstore = vectorstore

    def retrieve(self, query, k):
        """Return the top-k semantically similar chunks for the query.

        Args:
            query: User question.
            k: Number of dense candidates to fetch before fusion.

        Returns:
            A list of LangChain `Document` objects ranked by Chroma.
        """

        return self.vectorstore.similarity_search(query, k=k)
