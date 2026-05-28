# GenAI Learning Project — Hybrid RAG + Async Streaming

## Overview

This project is a learning-focused Retrieval-Augmented Generation (RAG) system.

You are building something very close to the architecture used in real production GenAI systems:

```text
Knowledge Base (Markdown)
        ↓
Chunking + Embeddings
        ↓
Chroma Vector DB
        ↓
Hybrid Retrieval
(Dense + BM25 + RRF)
        ↓
Prompt Construction
        ↓
LLM (Gemma via Ollama)
        ↓
Streaming Tokens
        ↓
FastAPI SSE
        ↓
Streamlit UI
```

This is already beyond a “basic tutorial RAG”.

You have:

* Persistent vector database
* Embeddings
* Hybrid retrieval
* BM25 lexical search
* Reciprocal Rank Fusion (RRF)
* Async streaming
* FastAPI backend
* Streamlit frontend
* Retrieval observability
* Latency instrumentation
* SSE streaming protocol

These are actual production-style concepts.

---

# High Level Architecture

## Components

| Component               | Responsibility                         |
| ----------------------- | -------------------------------------- |
| `knowledge/personal.md` | Source knowledge base                  |
| `ingest.py`             | Creates vector database                |
| `rag_utils.py`          | Chunking + embeddings + Chroma helpers |
| `retrieval/dense.py`    | Semantic vector retrieval              |
| `retrieval/bm25.py`     | Keyword lexical retrieval              |
| `retrieval/hybrid.py`   | Combines dense + BM25 using RRF        |
| `qa_chain.py`           | Main orchestration layer               |
| `server.py`             | FastAPI streaming backend              |
| `ui.py`                 | Streamlit frontend                     |
| `inspect_db.py`         | Debug vector database                  |
| `retrieve.py`           | Debug retrieval without LLM            |

---

# End-to-End Flow

# Stage 1 — Knowledge File

Your raw data lives here:

```text
knowledge/personal.md
```

This is the source of truth.

The LLM never directly reads this file.

Instead:

```text
Markdown file
→ chunking
→ embeddings
→ vector DB
→ retrieval
→ prompt context
→ LLM answer
```

---

# Stage 2 — Ingestion Pipeline

File:

```text
app/ingest.py
```

This script builds the vector database.

It calls:

```python
build_vectorstore(reset=True)
```

from:

```python
rag_utils.py
```

---

# Stage 3 — Chunking Logic

Inside:

```python
load_and_split_documents()
```

in:

```text
rag_utils.py
```

You are doing:

## Step 1 — Markdown-aware splitting

```python
MarkdownHeaderTextSplitter
```

This preserves structure like:

```markdown
# Fitness
## Diet
### Protein
```

Why this matters:

Without structural chunking:

```text
One chunk may contain unrelated topics.
```

With Markdown chunking:

```text
Chunks preserve semantic boundaries.
```

This is very important in production RAG.

---

## Step 2 — Recursive character splitting

After Markdown splitting:

```python
RecursiveCharacterTextSplitter
```

Why?

Some Markdown sections may still be too large.

So now:

```text
Large sections
→ further split into manageable chunks
```

Config:

```python
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
```

Meaning:

* Each chunk ≈ 900 chars
* Neighboring chunks overlap by 150 chars

Why overlap matters:

Without overlap:

```text
Important context may get cut between chunks.
```

Overlap preserves continuity.

---

# Stage 4 — Embeddings

Inside:

```python
get_embedding_model()
```

You use:

```python
OllamaEmbeddings(model="nomic-embed-text")
```

Meaning:

```text
Text chunk
→ embedding vector
→ stored in Chroma
```

Embedding vectors are high-dimensional numeric representations.

Semantic similarity works because:

```text
Similar meanings
→ nearby vectors
```

Example:

```text
"lose belly fat"
≈
"body recomposition"
```

Even without exact keyword matching.

---

# Stage 5 — Chroma Vector DB

Stored here:

```text
app/chroma_db/
```

This persists embeddings locally.

Without persistence:

```text
Every app restart would require re-embedding.
```

Chroma stores:

* embeddings
* metadata
* chunk text
* ids

You load it later using:

```python
load_vectorstore()
```

---

# Stage 6 — Retrieval

This is where your project becomes much more interesting.

You are NOT using naive vector search.

You are using:

# Hybrid Retrieval

```text
Dense Retrieval
+
BM25 Retrieval
+
RRF Fusion
```

This is very important industry knowledge.

---

# Dense Retrieval

File:

```text
retrieval/dense.py
```

This uses:

```python
vectorstore.similarity_search()
```

Flow:

```text
Question
→ embedding
→ compare against chunk embeddings
→ return semantically similar chunks
```

Strengths:

* understands meaning
* handles paraphrasing
* semantic matching

Weaknesses:

* weak exact keyword matching
* sometimes ignores acronyms
* poor for precise terms

---

# BM25 Retrieval

File:

```text
retrieval/bm25.py
```

BM25 is classic lexical search.

Flow:

```text
Question
→ tokenize words
→ keyword scoring
→ rank chunks
```

Strengths:

* excellent exact term matching
* good for:

  * APIs
  * model names
  * acronyms
  * company names
  * framework names

Weaknesses:

* no semantic understanding
* cannot understand paraphrases

---

# Why Hybrid Retrieval?

Because:

```text
Dense retrieval solves BM25 weaknesses.
BM25 solves dense retrieval weaknesses.
```

This is why production RAG systems commonly combine them.

---

# Reciprocal Rank Fusion (RRF)

Inside:

```text
retrieval/hybrid.py
```

You use:

```text
RRF = Reciprocal Rank Fusion
```

This combines rankings.

Important:

You DO NOT combine raw scores.

Why?

Because:

```text
BM25 score scale != vector similarity scale
```

Instead:

```text
Higher ranked docs contribute more.
```

Formula:

genui{"math_block_widget_always_prefetch_v3":{"content":"RRF(d)=\sum_{r \in R} \frac{1}{k+r(d)}"}}

Meaning:

* documents appearing high in multiple retrievers get boosted
* agreement between retrievers is rewarded

This is widely used in search systems.

---

# Stage 7 — QA Chain Orchestration

Main file:

```text
qa_chain.py
```

This is the heart of the application.

The flow:

```text
Question
→ retrieve chunks
→ build context
→ build prompt
→ call LLM
→ stream tokens
→ return metrics
```

---

# Prompt Construction

You build:

```python
PROMPT = ChatPromptTemplate.from_template(...)
```

This prompt is actually well designed.

Good things:

* grounded answering
* anti-hallucination instructions
* multi-chunk reasoning guidance
* list aggregation guidance
* explicit fallback response

This is a major production skill.

Most beginner RAG systems fail because of weak prompting.

---

# Context Formatting

Inside:

```python
format_docs()
```

You label chunks like:

```text
[Context chunk 1: Fitness > Diet]
```

Why this matters:

Local LLMs perform much better when context is structured.

This is subtle but important.

---

# Async Streaming

This is one of the best learning parts of your project.

Inside:

```python
async for chunk in self.llm.astream(messages)
```

This means:

```text
LLM generates token-by-token
```

instead of:

```text
wait for full response
```

This creates:

* lower perceived latency
* better UX
* production-like chat behavior

---

# Latency Instrumentation

You measure:

* retrieval latency
* first-token latency
* generation latency
* total latency

This is VERY important.

Most beginners completely skip observability.

Production GenAI systems are heavily measured.

---

# Stage 8 — FastAPI Backend

File:

```text
server.py
```

You expose:

```text
POST /api/chat/stream
```

This returns:

```text
Server-Sent Events (SSE)
```

---

# What is SSE?

SSE = Server-Sent Events

It is a lightweight streaming protocol.

Format:

```text
event: token
data: {"text": "hello"}
```

This allows frontend streaming.

---

# Why SSE instead of WebSockets?

For simple one-way LLM streaming:

```text
Backend → Frontend
```

SSE is simpler.

WebSockets are useful when:

```text
Bidirectional communication is needed.
```

Example:

* collaborative apps
* multiplayer systems
* voice streaming
* realtime cursor updates

For GenAI text streaming:

SSE is often enough.

---

# Stage 9 — Streamlit UI

File:

```text
ui.py
```

Architecture:

```text
Streamlit UI
→ HTTP request
→ FastAPI backend
→ stream events
→ render incrementally
```

This separation is excellent.

Many beginners tightly couple UI + backend.

You separated them correctly.

This makes migration easier later.

Example future upgrades:

* React frontend
* mobile app
* Electron app
* Slack bot
* Discord bot

without rewriting backend logic.

---

# Event Flow

Your backend emits:

## retrieval_done

Contains:

* sources
* retrieval latency

---

## token

Contains:

```json
{"text": "partial token"}
```

Frontend appends these incrementally.

---

## done

Contains:

* final answer
* metrics
* timing

---

# How To Run The Project

# Step 1 — Install Ollama

Install:

urlOllama[https://ollama.com](https://ollama.com)

Then pull models:

```bash
ollama pull gemma3:4b
ollama pull nomic-embed-text
```

---

# Step 2 — Create Virtual Environment

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
```

---

# Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Step 4 — Build Vector Database

From project root:

```bash
python app/ingest.py
```

This:

* loads markdown
* chunks documents
* creates embeddings
* stores vectors in Chroma

---

# Step 5 — Test Retrieval Only

```bash
python app/retrieve.py
```

This helps debug retrieval independently.

Very important debugging strategy:

```text
Retrieval problems
!=
LLM problems
```

Always isolate them separately.

---

# Step 6 — Start FastAPI Backend

```bash
uvicorn app.server:app --reload
```

Health check:

```text
http://127.0.0.1:8000/health
```

---

# Step 7 — Start Streamlit UI

In another terminal:

```bash
streamlit run app/ui.py
```

Now ask questions in the UI.

---

# How To Debug This Project

# If Retrieval Is Bad

Check:

```bash
python app/retrieve.py
```

Look at:

* chunk quality
* retrieval ranking
* metadata
* hybrid scoring

---

# If LLM Answer Is Bad

But retrieval is correct:

Problem is likely:

* prompt
* model quality
* context formatting
* too much context
* too little context

---

# Important Learning Concepts You Already Covered

You already touched:

* RAG pipeline
* embeddings
* chunking
* vector DBs
* dense retrieval
* BM25
* hybrid retrieval
* RRF
* async Python
* streaming
* FastAPI
* SSE
* observability
* latency instrumentation
* retrieval debugging
* orchestration layers
* prompt engineering
* modular architecture

This is already very solid GenAI systems engineering learning.

---

# What You Could Add Next

# 1. Reranking

Current:

```text
Retriever → directly to LLM
```

Future:

```text
Retriever
→ reranker model
→ best chunks
→ LLM
```

Examples:

* bge-reranker
* cross-encoder rerankers
* Cohere rerank

---

# 2. Query Rewriting

LLM rewrites bad user questions.

Example:

```text
"gym stuff"
→
"What are Mohit's fitness and workout goals?"
```

---

# 3. Parent-Child Retrieval

Retrieve:

* small child chunks
* return larger parent chunks

Very common production technique.

---

# 4. Multi-Query Retrieval

Generate multiple semantic variants:

```text
question
→ multiple reformulations
→ retrieve all
```

Improves recall.

---

# 5. Metadata Filtering

Example:

```text
Only retrieve:
section = "AI"
```

Important for enterprise RAG.

---

# 6. Conversation Memory

Right now:

```text
Stateless QA
```

Future:

```text
multi-turn conversational memory
```

---

# 7. Structured Outputs

Instead of plain text:

```json
{
  "answer": "...",
  "confidence": 0.82
}
```

---

# 8. Evaluation Framework

Measure:

* retrieval precision
* hallucinations
* latency
* groundedness
* faithfulness

Production systems heavily depend on evaluation.

---

# 9. Agentic RAG

Instead of:

```text
single retrieval
```

LLM decides:

* search again
* use tools
* summarize
* decompose question

---

# 10. Production Deployment

Future stack could become:

```text
Frontend:
React/Next.js

Backend:
FastAPI

Queue:
Redis/Kafka

Vector DB:
Qdrant/Weaviate/Pinecone

Observability:
LangSmith/OpenTelemetry

Deployment:
Docker + Kubernetes
```

---

# Most Important Understanding

This project is NOT mainly about LangChain.

The important learning is:

```text
System Design + Retrieval Architecture + Streaming + Orchestration
```

Frameworks change.

Core architecture concepts remain valuable.

That is the correct direction for becoming a GenAI systems engineer.
