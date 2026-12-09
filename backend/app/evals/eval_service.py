"""Evaluation service for RAG pipeline metrics."""

import time
from typing import Optional
from sqlalchemy.orm import Session
from app.models.document import EvaluationRun, EvaluationExample
from app.rag.answer_service import chat_query


async def compute_retrieval_relevance(
    db: Session,
    question: str,
    expected_keywords: list[str],
    top_k: int = 5,
) -> dict:
    """Check if retrieved chunks contain expected keywords."""
    result = await chat_query(db, question, top_k=top_k)

    hits = 0
    total_keywords = len(expected_keywords)
    retrieved_text = " ".join(
        c.get("content", "") for c in result.get("retrieved_chunks", [])
    ).lower()

    for kw in expected_keywords:
        if kw.lower() in retrieved_text:
            hits += 1

    relevance = hits / total_keywords if total_keywords > 0 else 0.0
    avg_score = 0.0
    if result["retrieved_chunks"]:
        avg_score = sum(
            c.get("combined_score", 0) for c in result["retrieved_chunks"]
        ) / len(result["retrieved_chunks"])

    return {
        "relevance_score": relevance,
        "average_combined_score": avg_score,
        "num_retrieved": len(result["retrieved_chunks"]),
    }


async def compute_citation_coverage(result: dict) -> float:
    """Compute how many citations were found vs how many chunks were retrieved."""
    num_citations = len(result.get("citations", []))
    num_retrieved = len(result.get("retrieved_chunks", []))
    if num_retrieved == 0:
        return 1.0  # No chunks means nothing to cite
    return min(num_citations / num_retrieved, 1.0)


async def compute_faithfulness_heuristic(answer: str, retrieved_chunks: list[dict]) -> float:
    """Heuristic faithfulness check: check if answer contains words from retrieved chunks."""
    if not answer or not retrieved_chunks:
        return 1.0

    retrieved_text = " ".join(
        c.get("content", "") for c in retrieved_chunks
    ).lower()

    # Count words in answer that appear in retrieved chunks
    answer_words = set(answer.lower().split())
    retrieved_words = set(retrieved_text.split())

    if not answer_words:
        return 1.0

    common = answer_words.intersection(retrieved_words)
    return len(common) / len(answer_words) if answer_words else 1.0


async def run_evaluation(db: Session, name: str = "baseline") -> dict:
    """Run full evaluation suite against stored examples."""
    examples = db.query(EvaluationExample).all()

    metrics_summary = {
        "num_examples": 0,
        "retrieval_hit_rate": 0.0,
        "average_relevance_score": 0.0,
        "average_combined_score": 0.0,
        "citation_coverage": 0.0,
        "faithfulness_score": 0.0,
        "average_latency_ms": 0.0,
    }

    if not examples:
        eval_run = EvaluationRun(name=name, metrics=metrics_summary)
        db.add(eval_run)
        db.commit()
        return metrics_summary

    total_relevance = 0.0
    total_combined = 0.0
    total_citation = 0.0
    total_faithfulness = 0.0
    total_latency = 0.0
    hit_count = 0

    for example in examples:
        start = time.time()

        result = await chat_query(
            db=db,
            question=example.question,
            top_k=5,
        )

        latency_ms = (time.time() - start) * 1000
        total_latency += latency_ms

        # Retrieval relevance
        relevance_result = await compute_retrieval_relevance(
            db, example.question,
            example.expected_chunk_keywords or [],
        )
        relevance = relevance_result["relevance_score"]
        total_relevance += relevance
        total_combined += relevance_result["average_combined_score"]

        if relevance > 0:
            hit_count += 1

        # Citation coverage
        citation = await compute_citation_coverage(result)
        total_citation += citation

        # Faithfulness
        faithfulness = await compute_faithfulness_heuristic(
            result["answer"],
            result["retrieved_chunks"],
        )
        total_faithfulness += faithfulness

    n = len(examples)
    metrics_summary = {
        "num_examples": n,
        "retrieval_hit_rate": round(hit_count / n, 4) if n > 0 else 0.0,
        "average_relevance_score": round(total_relevance / n, 4),
        "average_combined_score": round(total_combined / n, 4),
        "citation_coverage": round(total_citation / n, 4),
        "faithfulness_score": round(total_faithfulness / n, 4),
        "average_latency_ms": round(total_latency / n, 2),
    }

    eval_run = EvaluationRun(name=name, metrics=metrics_summary)
    db.add(eval_run)
    db.commit()

    return metrics_summary
