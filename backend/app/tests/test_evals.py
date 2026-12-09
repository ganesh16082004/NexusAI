"""Tests for evaluation system."""

import uuid
import pytest
from app.models.document import EvaluationExample


class TestEvalMetrics:
    @pytest.mark.asyncio
    async def test_retrieval_relevance(self, db_session):
        from app.evals.eval_service import compute_retrieval_relevance

        result = await compute_retrieval_relevance(
            db_session,
            "What is RAG?",
            expected_keywords=["RAG", "retrieval"],
        )
        assert "relevance_score" in result
        assert "num_retrieved" in result
        assert 0 <= result["relevance_score"] <= 1

    def test_citation_coverage_no_chunks(self):
        import asyncio
        from app.evals.eval_service import compute_citation_coverage

        result = asyncio.run(compute_citation_coverage({
            "answer": "test",
            "citations": [],
            "retrieved_chunks": [],
        }))
        assert result == 1.0

    @pytest.mark.asyncio
    async def test_citation_coverage_with_chunks(self):
        from app.evals.eval_service import compute_citation_coverage

        result = await compute_citation_coverage({
            "answer": "test",
            "citations": [{"a": 1}],
            "retrieved_chunks": [{"content": "x"}, {"content": "y"}],
        })
        assert result == 0.5

    @pytest.mark.asyncio
    async def test_faithfulness_heuristic(self):
        from app.evals.eval_service import compute_faithfulness_heuristic

        score = await compute_faithfulness_heuristic(
            "RAG is a retrieval augmented generation system",
            [{"content": "RAG stands for retrieval augmented generation. It combines search with LLMs."}],
        )
        assert score > 0.3

    @pytest.mark.asyncio
    async def test_faithfulness_empty_answer(self):
        from app.evals.eval_service import compute_faithfulness_heuristic

        score = await compute_faithfulness_heuristic("", [{"content": "Some text"}])
        assert score == 1.0


class TestEvaluationEndpoint:
    @pytest.mark.asyncio
    async def test_run_evals_empty(self, test_client, db_session):
        response = await test_client.post("/evals/run")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "completed"
        assert "metrics" in data
        assert data["metrics"]["num_examples"] == 0

    @pytest.mark.asyncio
    async def test_run_evals_with_examples(self, test_client, db_session):
        from app.models.document import EvaluationExample

        examples = [
            EvaluationExample(
                question="What is the capital of France?",
                expected_answer="Paris",
                expected_chunk_keywords=["Paris", "France", "capital"],
            ),
            EvaluationExample(
                question="Explain machine learning.",
                expected_chunk_keywords=["machine", "learning", "AI"],
            ),
        ]
        db_session.add_all(examples)
        db_session.commit()

        response = await test_client.post("/evals/run")
        assert response.status_code == 200
        data = response.json()
        metrics = data["metrics"]
        assert metrics["num_examples"] == 2
        assert "retrieval_hit_rate" in metrics
        assert "average_relevance_score" in metrics
        assert "citation_coverage" in metrics
        assert "faithfulness_score" in metrics
        assert "average_latency_ms" in metrics
