"""Retrieval package for the RAG application.

The retrieval layer is split into small modules so each retrieval idea can be
studied independently:

- dense.py: vector search using embeddings + Chroma.
- bm25.py: lexical search using exact-ish term matching with BM25.
- hybrid.py: combines dense and BM25 rankings with Reciprocal Rank Fusion.
"""
