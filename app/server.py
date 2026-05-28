"""FastAPI server for the streaming RAG application.

The main endpoint is `POST /api/chat/stream`. It returns Server-Sent Events
(SSE), which lets a browser/UI receive retrieval metadata first, then answer
tokens as Gemma generates them, then final latency metrics.
"""

import json

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

try:
    from .config import DEFAULT_TOP_K
    from .qa_chain import stream_answer
except ImportError:
    from config import DEFAULT_TOP_K
    from qa_chain import stream_answer


app = FastAPI(title="Personal RAG API")


# CORS is permissive for this local learning project so Streamlit or a future
# browser UI can call the API without cross-origin friction.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatStreamRequest(BaseModel):
    """Request body for the streaming chat endpoint."""

    question: str = Field(..., min_length=1)
    top_k: int = Field(default=DEFAULT_TOP_K, ge=1, le=12)
    include_sources: bool = True


def sse_event(event_name, data):
    """Format one Server-Sent Event.

    SSE messages are plain text frames. The `event:` line names the event type,
    and the `data:` line carries JSON so clients can parse structured metadata.
    A blank line ends the event frame.
    """

    payload = json.dumps(data, ensure_ascii=False)
    return f"event: {event_name}\ndata: {payload}\n\n"


@app.get("/health")
async def health():
    """Simple health check for confirming the API process is alive."""

    return {"status": "ok"}


@app.post("/api/chat/stream")
async def chat_stream(request: ChatStreamRequest):
    """Stream a RAG answer as SSE JSON events."""

    async def event_generator():
        async for item in stream_answer(
            question=request.question,
            top_k=request.top_k,
            include_sources=request.include_sources,
        ):
            yield sse_event(item["event"], item["data"])

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
        },
    )
