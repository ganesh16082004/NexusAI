"""Regression tests for the configurable chunking strategies."""
import pytest

from app.services.chunking_service import (
    ChunkingConfigError,
    chunk_document,
    chunk_document_async,
    count_tokens,
)


@pytest.mark.parametrize("strategy", ["fixed", "recursive"])
def test_token_budget_and_source_numbers(strategy):
    pages = ["alpha beta gamma delta epsilon " * 25, "", "A different page."]
    chunks = chunk_document(pages, 24, 4, strategy=strategy)
    assert {item["page_number"] for item in chunks} == {1, 3}
    assert all(0 < item["token_count"] <= 24 for item in chunks)
    assert all(item["metadata"]["chunking_strategy"] == strategy for item in chunks)


def test_fixed_overlap_and_unicode():
    from app.services.chunking_service import fixed_token_chunks, get_tokenizer
    text = "alpha beta gamma delta epsilon zeta eta theta iota kappa"
    chunks = fixed_token_chunks(text, 5, 2)
    assert len(chunks) > 1
    tokenizer = get_tokenizer()
    assert tokenizer.encode_ordinary(chunks[0])[-2:] == tokenizer.encode_ordinary(chunks[1])[:2]
    unicode_text = "中文🙂 français 한국어 " * 10
    chunks = fixed_token_chunks(unicode_text, 8, 0)
    assert "".join(chunks) == unicode_text
    assert all(count_tokens(chunk) <= 8 for chunk in chunks)


@pytest.mark.parametrize("size,overlap", [(0, 0), (20, 20), (20, -1)])
def test_invalid_options(size, overlap):
    with pytest.raises(ChunkingConfigError):
        chunk_document(["text"], size, overlap)


class TopicProvider:
    async def embed_texts(self, texts):
        return [[1.0, 0.0] if "apple" in text.lower() else [0.0, 1.0] for text in texts]


@pytest.mark.asyncio
async def test_semantic_topic_boundary():
    text = "Apple grows on trees. Apple is a fruit. Cars have wheels. Cars use roads."
    result = await chunk_document_async(
        [text], 50, strategy="semantic", provider=TopicProvider(), semantic_threshold=0.7,
    )
    assert [item["content"] for item in result] == [
        "Apple grows on trees. Apple is a fruit.",
        "Cars have wheels. Cars use roads.",
    ]
    assert result[0]["metadata"]["semantic_threshold"] == 0.7
    assert all(item["page_number"] == 1 for item in result)


@pytest.mark.asyncio
async def test_semantic_token_budget():
    text = "Apple trees grow slowly. " * 20
    result = await chunk_document_async(
        [text], 16, strategy="semantic", provider=TopicProvider(),
    )
    assert len(result) > 1
    assert all(0 < item["token_count"] <= 16 for item in result)


@pytest.mark.asyncio
async def test_semantic_overlap_rejected():
    with pytest.raises(ChunkingConfigError):
        await chunk_document_async(["text"], 50, 10, strategy="semantic", provider=TopicProvider())


@pytest.mark.asyncio
async def test_process_endpoint_records_strategy(test_client, db_session, monkeypatch, tmp_path):
    import io
    from app.services import document_service
    from app.rag.embedding_service import MockEmbeddingProvider, set_embedding_provider, reset_embedding_provider

    monkeypatch.setattr(document_service, "UPLOAD_DIR", tmp_path)
    set_embedding_provider(MockEmbeddingProvider())
    try:
        uploaded = await test_client.post(
            "/documents/upload",
            files={"file": ("chunking.txt", io.BytesIO(b"Apple grows. " * 100), "text/plain")},
        )
        assert uploaded.status_code == 200, uploaded.text
        document_id = uploaded.json()["document_id"]
        processed = await test_client.post(
            f"/documents/{document_id}/process?strategy=fixed&chunk_size=32&chunk_overlap=4"
        )
        assert processed.status_code == 200, processed.text
        chunks = (await test_client.get(f"/documents/{document_id}/chunks")).json()
        assert chunks
        assert all(chunk["metadata_"]["chunking_strategy"] == "fixed" for chunk in chunks)
        invalid = await test_client.post(
            f"/documents/{document_id}/process?strategy=fixed&chunk_size=32&chunk_overlap=32"
        )
        assert invalid.status_code == 422
        assert (await test_client.get(f"/documents/{document_id}")).json()["status"] == "indexed"
    finally:
        reset_embedding_provider()
