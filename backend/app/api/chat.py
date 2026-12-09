import time
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.models.document import QueryLog
from app.schemas.chat import ChatQueryRequest, ChatQueryResponse
from app.rag.answer_service import chat_query
from app.rag.llm_service import active_chat_model
from app.rag.provider_client import ProviderError

router = APIRouter(prefix="/chat", tags=["chat"])

COST_PER_1K = {
    "gpt-4o-mini": {"prompt": 0.00015, "completion": 0.0006},
    "gpt-4o": {"prompt": 0.0025, "completion": 0.01},
    "gpt-3.5-turbo": {"prompt": 0.0005, "completion": 0.0015},
}


def estimate_cost(model: str, token_usage: dict) -> float | None:
    pricing = COST_PER_1K.get(model)
    if pricing is None:
        return None
    prompt_cost = (token_usage.get("prompt", 0) / 1000) * pricing["prompt"]
    completion_cost = (token_usage.get("completion", 0) / 1000) * pricing["completion"]
    return round(prompt_cost + completion_cost, 6)


def log_query(
    db: Session,
    question: str,
    answer: str,
    document_ids: list[str] | None,
    retrieved_chunk_ids: list[str],
    latency_ms: float,
    token_usage: dict,
    estimated_cost_usd: float | None,
):
    log_entry = QueryLog(
        question=question,
        answer=answer,
        document_ids=document_ids,
        retrieved_chunk_ids=retrieved_chunk_ids,
        latency_ms=latency_ms,
        token_usage=token_usage,
        estimated_cost_usd=estimated_cost_usd,
    )
    db.add(log_entry)
    db.commit()


@router.post("/query", response_model=ChatQueryResponse)
async def query_chat(
    request: ChatQueryRequest,
    db: Session = Depends(get_db),
):
    start = time.time()

    try:
        result = await chat_query(
            db=db,
            question=request.question,
            document_ids=request.document_ids,
            top_k=request.top_k,
        )
    except ProviderError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except Exception:
        raise HTTPException(status_code=500, detail="Query processing failed") from None

    latency_ms = round((time.time() - start) * 1000, 2)

    estimated_cost = estimate_cost(active_chat_model(), result.get("token_usage", {}))

    # Extract chunk IDs for logging
    chunk_ids = [c.get("chunk_id", "") for c in result.get("retrieved_chunks", [])]

    log_query(
        db=db,
        question=request.question,
        answer=result["answer"],
        document_ids=request.document_ids,
        retrieved_chunk_ids=chunk_ids,
        latency_ms=latency_ms,
        token_usage=result.get("token_usage", {}),
        estimated_cost_usd=estimated_cost,
    )

    return ChatQueryResponse(
        answer=result["answer"],
        citations=result["citations"],
        retrieved_chunks=result["retrieved_chunks"],
        latency_ms=latency_ms,
        token_usage=result.get("token_usage", {}),
        estimated_cost_usd=estimated_cost,
    )
