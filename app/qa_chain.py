"""Async QA service for retrieval-augmented generation.

This module is the "orchestration" layer of the RAG app:

1. Retrieve relevant chunks using hybrid retrieval.
2. Format those chunks into a clear context block for the LLM.
3. Stream the LLM answer token-by-token.
4. Measure useful latency numbers for learning and debugging.

The functions are written as async generators because both FastAPI and
Streamlit benefit from streaming partial output instead of waiting for the full
answer.
"""

import asyncio
import time

from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import ChatOllama

try:
    from .config import DEFAULT_TOP_K, LLM_MODEL
    from .rag_utils import load_indexed_documents, load_vectorstore
    from .retrieval.hybrid import HybridRetriever
except ImportError:
    from config import DEFAULT_TOP_K, LLM_MODEL
    from rag_utils import load_indexed_documents, load_vectorstore
    from retrieval.hybrid import HybridRetriever


PROMPT = ChatPromptTemplate.from_template(
    """
You are a helpful AI assistant.

Answer the question ONLY using the provided context.

Important answering rules:
- Use all relevant context chunks, not only the first matching chunk.
- For list-style questions, combine every relevant bullet from matching chunks.
- If several chunks have the same parent topic, treat them as one combined section.
- Do not use unrelated chunks just because they were retrieved.
- Do not infer a stronger relationship than the context states. For example,
  "companies discussed" or "opportunities explored" does not mean "worked at".
- If the answer is not present in context, say exactly:
  "I could not find that information in the knowledge base."

Context:
{context}

Question:
{question}
"""
)


def now_seconds():
    """Return a high-resolution timestamp for latency measurement."""

    return time.perf_counter()


def elapsed_ms(start, end=None):
    """Convert elapsed time to milliseconds with readable precision."""

    end = end or now_seconds()
    return round((end - start) * 1000, 2)


def format_doc_label(document):
    """Create a human-readable label from chunk metadata.

    The Markdown splitter stores hierarchy as `section`, `topic`, and
    `subtopic`. Showing that hierarchy in the prompt makes local LLMs less
    likely to ignore later chunks from the same parent section.
    """

    label_parts = [document.metadata.get("section", "Unknown section")]

    topic = document.metadata.get("topic")
    subtopic = document.metadata.get("subtopic")

    if topic:
        label_parts.append(topic)
    if subtopic:
        label_parts.append(subtopic)

    return " > ".join(label_parts)


def format_docs(documents):
    """Format retrieved chunks for the LLM prompt.

    Good context formatting matters. Instead of dumping raw text, we label each
    chunk with its Markdown hierarchy so the model can understand why multiple
    chunks belong together.
    """

    formatted = []
    for index, document in enumerate(documents, start=1):
        formatted.append(
            f"[Context chunk {index}: {format_doc_label(document)}]\n"
            f"{document.page_content}"
        )

    return "\n\n".join(formatted)


def serialize_document(document):
    """Convert a LangChain Document into JSON-safe source metadata.

    FastAPI and Streamlit should not need to know LangChain's internal object
    shape. This small serializer gives the UI exactly what it needs: metadata,
    readable label, and content preview/full content.
    """

    return {
        "label": format_doc_label(document),
        "metadata": dict(document.metadata),
        "content": document.page_content,
    }


class RAGService:
    """Reusable async service for retrieval + generation."""

    def __init__(self):
        """Load Chroma, build BM25, and initialize the LLM once.

        BM25 is built in memory from the chunks already stored in Chroma. That
        keeps Chroma as the source of truth for indexed chunks while still
        giving us lexical retrieval.
        """

        self.vectorstore = load_vectorstore()
        self.documents = load_indexed_documents(self.vectorstore)
        self.retriever = HybridRetriever(self.vectorstore, self.documents)
        self.llm = ChatOllama(model=LLM_MODEL)

    async def retrieve(self, question, top_k=DEFAULT_TOP_K):
        """Run hybrid retrieval without blocking the async event loop."""

        return await asyncio.to_thread(self.retriever.retrieve, question, top_k)

    async def stream(self, question, top_k=DEFAULT_TOP_K, include_sources=True):
        """Yield structured events for a streaming RAG answer.

        Event types:
        - retrieval_done: retrieval completed and sources are available.
        - token: one streamed piece of model output.
        - done: generation finished and final timing metrics are available.
        - error: caller-friendly failure event.
        """

        total_start = now_seconds()
        first_token_at = None
        token_count = 0
        answer_parts = []

        try:
            retrieval_start = now_seconds()
            documents = await self.retrieve(question, top_k=top_k)
            retrieval_ms = elapsed_ms(retrieval_start)

            sources = [serialize_document(document) for document in documents]
            yield {
                "event": "retrieval_done",
                "data": {
                    "retrieval_ms": retrieval_ms,
                    "top_k": top_k,
                    "sources": sources if include_sources else [],
                },
            }

            context = format_docs(documents)
            messages = PROMPT.format_messages(context=context, question=question)
            generation_start = now_seconds()

            async for chunk in self.llm.astream(messages):
                content = getattr(chunk, "content", "")
                if not content:
                    continue

                if first_token_at is None:
                    first_token_at = now_seconds()

                token_count += 1
                answer_parts.append(content)
                yield {
                    "event": "token",
                    "data": {
                        "text": content,
                    },
                }

            finished_at = now_seconds()
            first_token_ms = (
                elapsed_ms(generation_start, first_token_at)
                if first_token_at
                else None
            )

            yield {
                "event": "done",
                "data": {
                    "answer": "".join(answer_parts),
                    "timings": {
                        "retrieval_ms": retrieval_ms,
                        "first_token_ms": first_token_ms,
                        "generation_ms": elapsed_ms(generation_start, finished_at),
                        "total_ms": elapsed_ms(total_start, finished_at),
                    },
                    "token_events": token_count,
                },
            }

        except Exception as exc:
            yield {
                "event": "error",
                "data": {
                    "message": str(exc),
                    "type": exc.__class__.__name__,
                    "total_ms": elapsed_ms(total_start),
                },
            }


# A module-level service is fine for this learning app. It avoids rebuilding
# BM25 and reconnecting to Chroma for every request.
rag_service = RAGService()


async def stream_answer(question, top_k=DEFAULT_TOP_K, include_sources=True):
    """Convenience wrapper used by FastAPI and scripts."""

    async for event in rag_service.stream(
        question=question,
        top_k=top_k,
        include_sources=include_sources,
    ):
        yield event


async def run_demo_queries():
    """Small CLI demo for checking retrieval, streaming, and timing together."""

    queries = [
        "What is Mohit's fitness goal?",
        "What LLM and GenAI topics has Mohit studied?",
        "What is Mohit's salary?",
        "What companies has Mohit worked at?",
    ]

    for query in queries:
        print(f"\n\nQuestion: {query}\n")
        async for event in stream_answer(query):
            if event["event"] == "token":
                print(event["data"]["text"], end="", flush=True)
            elif event["event"] == "done":
                print(f"\n\nTimings: {event['data']['timings']}")
            elif event["event"] == "error":
                print(f"\nError: {event['data']}")


if __name__ == "__main__":
    asyncio.run(run_demo_queries())
