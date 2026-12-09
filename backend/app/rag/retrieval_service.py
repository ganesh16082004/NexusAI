"""Hybrid retrieval combining vector search and keyword/BM25 search."""

import math
from typing import Optional
from sqlalchemy import text
from sqlalchemy.orm import Session
from app.models.document import DocumentChunk, Document
from app.core.config import settings
from app.rag.embedding_service import get_embedding_provider


def cosine_similarity(a: list[float], b: list[float]) -> float:
    """Compute cosine similarity between two vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    mag_a = math.sqrt(sum(x * x for x in a))
    mag_b = math.sqrt(sum(y * y for y in b))
    if mag_a == 0 or mag_b == 0:
        return 0.0
    return dot / (mag_a * mag_b)


async def vector_search(
    db: Session,
    query_embedding: list[float],
    top_k: int = 5,
    document_ids: Optional[list[str]] = None,
) -> list[dict]:
    """Perform vector similarity search against stored embeddings."""
    query = db.query(
        DocumentChunk,
        Document.filename.label("document_name"),
    ).join(Document, DocumentChunk.document_id == Document.id)

    if document_ids:
        query = query.filter(DocumentChunk.document_id.in_(document_ids))

    # Equal dimensions do not imply compatible embedding spaces. Untagged legacy vectors must be reindexed.
    space = get_embedding_provider().space_id
    query = query.filter(DocumentChunk.embedding.isnot(None), DocumentChunk.metadata_["embedding_space"].as_string() == space)

    results = query.all()

    scored = []
    for chunk, doc_name in results:
        if chunk.embedding is not None:
            embedding_raw = chunk.embedding
            # Handle different embedding formats (list, numpy array, string, bytes, etc.)
            if isinstance(embedding_raw, list):
                embedding = embedding_raw
            elif hasattr(embedding_raw, 'tolist'):
                embedding = embedding_raw.tolist()
            elif isinstance(embedding_raw, str):
                import json
                embedding = json.loads(embedding_raw)
            elif isinstance(embedding_raw, bytes):
                import json
                embedding = json.loads(embedding_raw.decode())
            else:
                try:
                    embedding = list(embedding_raw)
                except (TypeError, ValueError):
                    continue

            if len(embedding) != len(query_embedding):
                continue
            score = cosine_similarity(query_embedding, embedding)
            scored.append({
                "chunk": chunk,
                "document_name": doc_name,
                "vector_score": score,
            })

    scored.sort(key=lambda x: x["vector_score"], reverse=True)
    return scored[:top_k]


def keyword_search(
    db: Session,
    query: str,
    top_k: int = 5,
    document_ids: Optional[list[str]] = None,
) -> list[dict]:
    """Perform keyword-based search using simple term matching."""
    # Tokenize query into keywords (lowercase, unique)
    keywords = list(set(query.lower().split()))
    if not keywords:
        return []

    q = db.query(
        DocumentChunk,
        Document.filename.label("document_name"),
    ).join(Document, DocumentChunk.document_id == Document.id)

    if document_ids:
        q = q.filter(DocumentChunk.document_id.in_(document_ids))

    results = q.all()

    scored = []
    for chunk, doc_name in results:
        content_lower = chunk.content.lower()
        matches = sum(1 for kw in keywords if kw in content_lower)
        if matches > 0:
            score = matches / len(keywords)
            scored.append({
                "chunk": chunk,
                "document_name": doc_name,
                "keyword_score": score,
            })

    scored.sort(key=lambda x: x["keyword_score"], reverse=True)
    return scored[:top_k]


def fuse_scores(
    vector_results: list[dict],
    keyword_results: list[dict],
    vector_weight: Optional[float] = None,
    keyword_weight: Optional[float] = None,
    top_k: int = 5,
) -> list[dict]:
    """
    Combine vector and keyword search results using weighted score fusion.

    Returns a merged, re-ranked list.
    """
    vector_weight = vector_weight if vector_weight is not None else settings.HYBRID_VECTOR_WEIGHT
    keyword_weight = keyword_weight if keyword_weight is not None else settings.HYBRID_KEYWORD_WEIGHT

    # Build a combined map keyed by chunk_id
    combined: dict[str, dict] = {}

    for item in vector_results:
        cid = str(item["chunk"].id)
        combined[cid] = {
            "chunk": item["chunk"],
            "document_name": item["document_name"],
            "vector_score": item["vector_score"],
            "keyword_score": 0.0,
            "combined_score": item["vector_score"] * vector_weight,
        }

    for item in keyword_results:
        cid = str(item["chunk"].id)
        if cid in combined:
            combined[cid]["keyword_score"] = item["keyword_score"]
            combined[cid]["combined_score"] += item["keyword_score"] * keyword_weight
        else:
            combined[cid] = {
                "chunk": item["chunk"],
                "document_name": item["document_name"],
                "vector_score": 0.0,
                "keyword_score": item["keyword_score"],
                "combined_score": item["keyword_score"] * keyword_weight,
            }

    results = list(combined.values())
    results.sort(key=lambda x: x["combined_score"], reverse=True)
    return results[:top_k]


async def hybrid_retrieve(
    db: Session,
    query: str,
    top_k: Optional[int] = None,
    document_ids: Optional[list[str]] = None,
) -> list[dict]:
    """
    Main retrieval entry point. Generates query embedding, runs vector + keyword search,
    fuses scores, and returns top-ranked chunks with metadata.
    """
    top_k = top_k or settings.TOP_K
    provider = get_embedding_provider()
    query_embedding = await provider.embed_query(query)

    vector_results = await vector_search(db, query_embedding, top_k=top_k * 2, document_ids=document_ids)
    keyword_results = keyword_search(db, query, top_k=top_k * 2, document_ids=document_ids)

    fused = fuse_scores(vector_results, keyword_results, top_k=top_k)

    return fused
