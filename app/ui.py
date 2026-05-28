"""Streamlit UI for the streaming RAG API.

This UI intentionally calls FastAPI instead of importing the QA chain directly.
That teaches a realistic app shape:

Streamlit frontend -> FastAPI backend -> Retrieval + LLM streaming

Keeping UI and backend separated makes it easier to later replace Streamlit
with React, a mobile app, or another client without rewriting the RAG service.
"""

import json

import httpx
import streamlit as st

try:
    from .config import DEFAULT_TOP_K
except ImportError:
    from config import DEFAULT_TOP_K


DEFAULT_API_URL = "http://127.0.0.1:8000/api/chat/stream"


def parse_sse_lines(lines):
    """Parse Server-Sent Events from an iterator of response lines.

    FastAPI sends events like:

        event: token
        data: {"text": "hello"}

    A blank line means the event is complete. This parser turns those text
    frames back into Python dictionaries for the UI.
    """

    event_name = None
    data_lines = []

    for line in lines:
        if line == "":
            if event_name and data_lines:
                yield {
                    "event": event_name,
                    "data": json.loads("\n".join(data_lines)),
                }
            event_name = None
            data_lines = []
            continue

        if line.startswith("event: "):
            event_name = line.removeprefix("event: ").strip()
        elif line.startswith("data: "):
            data_lines.append(line.removeprefix("data: ").strip())


def stream_chat_events(api_url, question, top_k):
    """Call FastAPI and yield parsed SSE events.

    `timeout=None` is important for local LLMs because first-token latency can
    be slow on CPU-only machines. We want the UI to wait for the stream instead
    of timing out prematurely.
    """

    payload = {
        "question": question,
        "top_k": top_k,
        "include_sources": True,
    }

    with httpx.stream("POST", api_url, json=payload, timeout=None) as response:
        response.raise_for_status()
        yield from parse_sse_lines(response.iter_lines())


def render_sources(sources):
    """Render retrieved chunks in expandable panels."""

    if not sources:
        st.info("No sources returned.")
        return

    for index, source in enumerate(sources, start=1):
        metadata = source.get("metadata", {})
        score = metadata.get("retrieval_score")
        matched_by = ", ".join(metadata.get("matched_by", []))
        title = f"{index}. {source.get('label', 'Unknown source')}"

        if score is not None:
            title += f" | score={score}"
        if matched_by:
            title += f" | {matched_by}"

        with st.expander(title):
            st.json(metadata)
            st.markdown(source.get("content", ""))


def render_metrics(timings):
    """Show latency numbers returned by the backend."""

    if not timings:
        return

    columns = st.columns(4)
    columns[0].metric("Retrieval", f"{timings.get('retrieval_ms')} ms")
    columns[1].metric("First token", f"{timings.get('first_token_ms')} ms")
    columns[2].metric("Generation", f"{timings.get('generation_ms')} ms")
    columns[3].metric("Total", f"{timings.get('total_ms')} ms")


st.set_page_config(page_title="Personal RAG", layout="wide")
st.title("Personal RAG")

with st.sidebar:
    st.subheader("Backend")
    api_url = st.text_input("FastAPI stream URL", DEFAULT_API_URL)
    top_k = st.slider("Top K chunks", min_value=1, max_value=12, value=DEFAULT_TOP_K)
    st.caption("Start the API with: uvicorn app.server:app --reload")


if "messages" not in st.session_state:
    st.session_state.messages = []

if "last_sources" not in st.session_state:
    st.session_state.last_sources = []

if "last_timings" not in st.session_state:
    st.session_state.last_timings = {}


for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])


question = st.chat_input("Ask about the knowledge base")

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        answer_placeholder = st.empty()
        answer = ""
        sources = []
        timings = {}

        try:
            for event in stream_chat_events(api_url, question, top_k):
                event_type = event["event"]
                data = event["data"]

                if event_type == "retrieval_done":
                    sources = data.get("sources", [])

                elif event_type == "token":
                    answer += data.get("text", "")
                    answer_placeholder.markdown(answer)

                elif event_type == "done":
                    timings = data.get("timings", {})
                    answer = data.get("answer", answer)
                    answer_placeholder.markdown(answer)

                elif event_type == "error":
                    answer = f"Error: {data.get('message')}"
                    answer_placeholder.error(answer)

        except Exception as exc:
            answer = f"Could not reach streaming API: {exc}"
            answer_placeholder.error(answer)

        st.session_state.messages.append({"role": "assistant", "content": answer})
        st.session_state.last_sources = sources
        st.session_state.last_timings = timings


st.divider()
st.subheader("Latency")
render_metrics(st.session_state.last_timings)

st.subheader("Retrieved Sources")
render_sources(st.session_state.last_sources)
