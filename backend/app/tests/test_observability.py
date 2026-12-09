"""Tests for observability and query logging."""

import uuid
import pytest
from app.models.document import QueryLog


class TestQueryLogging:
    @pytest.mark.asyncio
    async def test_chat_query_creates_log(self, test_client, db_session):
        response = await test_client.post(
            "/chat/query",
            json={"question": "Test question for logging"},
        )
        assert response.status_code == 200

        logs = db_session.query(QueryLog).all()
        assert len(logs) >= 1
        log = logs[-1]
        assert log.question == "Test question for logging"
        assert log.latency_ms is not None
        assert log.estimated_cost_usd is not None

    @pytest.mark.asyncio
    async def test_query_log_stores_metadata(self, test_client, db_session):
        response = await test_client.post(
            "/chat/query",
            json={
                "question": "What is RAG?",
                "document_ids": ["doc-1", "doc-2"],
            },
        )
        assert response.status_code == 200

        logs = db_session.query(QueryLog).all()
        log = logs[-1]
        assert log.question == "What is RAG?"
        assert log.document_ids == ["doc-1", "doc-2"]
        assert "answer" in response.json()

    def test_log_query_function(self, db_session):
        from app.api.chat import log_query

        doc_ids = ["doc-a", "doc-b"]
        chunk_ids = ["chunk-1", "chunk-2"]
        token_usage = {"prompt": 150, "completion": 50, "total": 200}

        log_query(
            db=db_session,
            question="Test question",
            answer="Test answer",
            document_ids=doc_ids,
            retrieved_chunk_ids=chunk_ids,
            latency_ms=1234.56,
            token_usage=token_usage,
            estimated_cost_usd=0.0025,
        )

        logs = db_session.query(QueryLog).all()
        assert len(logs) == 1
        log = logs[0]
        assert log.question == "Test question"
        assert log.answer == "Test answer"
        assert log.document_ids == doc_ids
        assert log.retrieved_chunk_ids == chunk_ids
        assert log.latency_ms == 1234.56
        assert log.token_usage == token_usage
        assert log.estimated_cost_usd == 0.0025

    @pytest.mark.asyncio
    async def test_chat_response_includes_latency(self, test_client, db_session):
        response = await test_client.post(
            "/chat/query",
            json={"question": "Latency check"},
        )
        data = response.json()
        assert "latency_ms" in data
        assert data["latency_ms"] >= 0

    @pytest.mark.asyncio
    async def test_chat_response_includes_token_usage(self, test_client, db_session):
        response = await test_client.post(
            "/chat/query",
            json={"question": "Token check"},
        )
        data = response.json()
        assert "token_usage" in data
        assert "estimated_cost_usd" in data
