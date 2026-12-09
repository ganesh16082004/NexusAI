"""Offline provider contract and embedding-space isolation tests."""
import math
from unittest.mock import AsyncMock

import pytest

from app.core.config import settings
from app.rag import embedding_service, llm_service
from app.rag.embedding_service import GeminiEmbeddingProvider, MockEmbeddingProvider, OpenAIEmbeddingProvider, VECTOR_DIMENSION, validated_vectors
from app.rag.provider_client import ProviderError


def test_explicit_provider_required(monkeypatch):
    monkeypatch.setattr(settings, "EMBEDDING_PROVIDER", "gemini")
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "")
    with pytest.raises(ProviderError, match="GEMINI_API_KEY"):
        embedding_service.get_embedding_provider()


def test_model_space_identity():
    a = OpenAIEmbeddingProvider("fake", "text-embedding-3-small")
    b = OpenAIEmbeddingProvider("fake", "text-embedding-3-large")
    g = GeminiEmbeddingProvider("fake", "gemini-embedding-2")
    assert len({a.space_id, b.space_id, g.space_id}) == 3
    assert a.dimension == b.dimension == g.dimension == VECTOR_DIMENSION


@pytest.mark.asyncio
@pytest.mark.parametrize("model", ["gemini-embedding-2", "gemini-embedding-001"])
async def test_gemini_embedding_request(monkeypatch, model):
    raw = [2.0] * VECTOR_DIMENSION
    mock = AsyncMock(return_value={"embeddings": [{"values": raw}]})
    monkeypatch.setattr(embedding_service, "gemini_request", mock)
    provider = GeminiEmbeddingProvider("fake", model)
    document = (await provider.embed_texts(["document text"]))[0]
    request = mock.call_args.args[3]["requests"][0]
    assert request["outputDimensionality"] == VECTOR_DIMENSION
    assert math.isclose(sum(x*x for x in document), 1.0)
    if model == "gemini-embedding-001":
        assert request["taskType"] == "RETRIEVAL_DOCUMENT"
    else:
        assert request["content"]["parts"][0]["text"].startswith("title: none")
    await provider.embed_query("a question")
    request = mock.call_args.args[3]["requests"][0]
    assert request.get("taskType") == "RETRIEVAL_QUERY" if model.endswith("001") else request["content"]["parts"][0]["text"].startswith("task: search result")
    await provider.embed_similarity(["sentence"])
    request = mock.call_args.args[3]["requests"][0]
    assert request.get("taskType") == "SEMANTIC_SIMILARITY" if model.endswith("001") else request["content"]["parts"][0]["text"].startswith("task: sentence similarity")


def test_invalid_vector_dimensions():
    with pytest.raises(ProviderError):
        validated_vectors([[1.0, 2.0]], 1, VECTOR_DIMENSION)


@pytest.mark.asyncio
async def test_gemini_generation(monkeypatch):
    monkeypatch.setattr(settings, "LLM_PROVIDER", "gemini")
    monkeypatch.setattr(settings, "GEMINI_API_KEY", "fake")
    mock = AsyncMock(return_value={
        "candidates": [{"content": {"parts": [{"text": "hidden", "thought": True}, {"text": "answer [1]"}]}}],
        "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 3, "thoughtsTokenCount": 2, "totalTokenCount": 17},
    })
    monkeypatch.setattr(llm_service, "gemini_request", mock)
    answer, usage = await llm_service.generate_completion("system rules", "context")
    assert answer == "answer [1]"
    assert usage["total"] == 17
    assert mock.call_args.args[3]["systemInstruction"]["parts"][0]["text"] == "system rules"


@pytest.mark.asyncio
async def test_vector_search_excludes_other_models(db_session):
    from app.models.document import Document, DocumentChunk
    from app.rag.retrieval_service import vector_search
    provider = MockEmbeddingProvider()
    embedding_service.set_embedding_provider(provider)
    doc = Document(filename="test.txt", status="indexed")
    db_session.add(doc)
    db_session.commit()
    vector = await provider.embed_query("matching")
    db_session.add_all([
        DocumentChunk(document_id=doc.id, chunk_index=0, content="matching", embedding=vector, metadata_={"embedding_space": provider.space_id}),
        DocumentChunk(document_id=doc.id, chunk_index=1, content="other model", embedding=vector, metadata_={"embedding_space": "other"}),
        DocumentChunk(document_id=doc.id, chunk_index=2, content="untagged", embedding=vector),
    ])
    db_session.commit()
    results = await vector_search(db_session, vector)
    assert [item["chunk"].content for item in results] == ["matching"]
