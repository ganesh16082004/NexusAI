from typing import Optional
from uuid import UUID

from pydantic import BaseModel


class ChatQueryRequest(BaseModel):
    question: str
    document_ids: Optional[list[str]] = None
    top_k: int = 5


class CitationResponse(BaseModel):
    document_id: str
    document_name: str
    chunk_id: str
    page_number: Optional[int] = None
    quote: str
    relevance_score: float


class RetrievedChunkResponse(BaseModel):
    chunk_id: str
    document_id: str
    document_name: str
    page_number: Optional[int] = None
    content: str
    vector_score: float
    keyword_score: float
    combined_score: float


class ChatQueryResponse(BaseModel):
    answer: str
    citations: list[CitationResponse]
    retrieved_chunks: list[RetrievedChunkResponse]
    latency_ms: float
    token_usage: dict
    estimated_cost_usd: Optional[float]
