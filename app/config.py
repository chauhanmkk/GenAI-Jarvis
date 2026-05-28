"""Shared configuration for the RAG learning project.

Keeping configuration in one module makes the project easier to evolve. When
you later change the LLM, embedding model, Chroma path, or retrieval weights,
you should not need to hunt through every script.
"""

from pathlib import Path


# Filesystem layout ---------------------------------------------------------
#
# APP_DIR points to the `app/` folder.
# PROJECT_DIR points to the project root (`GenAI/`).
# These absolute paths make scripts stable whether they are launched from the
# project root, from the app folder, or by uvicorn as an importable package.
APP_DIR = Path(__file__).resolve().parent
PROJECT_DIR = APP_DIR.parent
KNOWLEDGE_FILE = PROJECT_DIR / "knowledge" / "personal.md"
CHROMA_DIR = APP_DIR / "chroma_db"


# Model settings ------------------------------------------------------------
#
# Gemma answers the final question. Nomic creates embeddings used by Chroma.
LLM_MODEL = "gemma3:4b"
EMBEDDING_MODEL = "nomic-embed-text"


# Vector database settings --------------------------------------------------
#
# The collection name is explicit so future collections can live in the same
# Chroma directory without accidentally mixing documents.
COLLECTION_NAME = "personal_knowledge"


# Chunking settings ---------------------------------------------------------
#
# Markdown headers create semantic chunks first. These values only split large
# sections further, so they are larger than the first naive 500-char chunks.
CHUNK_SIZE = 900
CHUNK_OVERLAP = 150


# Retrieval settings --------------------------------------------------------
#
# DEFAULT_TOP_K is how many chunks the QA chain sends to the LLM.
# Dense and BM25 each fetch more candidates, then hybrid retrieval fuses them.
DEFAULT_TOP_K = 4
DENSE_FETCH_K = 8
BM25_FETCH_K = 8


# Reciprocal Rank Fusion settings ------------------------------------------
#
# RRF combines rankings without needing scores to be on the same scale. BM25
# gets a slightly higher weight because this project uses structured Markdown
# where headings and exact terms like "LLM" or "KV cache" are very meaningful.
RRF_K = 60
DENSE_RRF_WEIGHT = 0.8
BM25_RRF_WEIGHT = 1.4
