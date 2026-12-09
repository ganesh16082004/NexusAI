"""Tests for embedding service and ingestion pipeline."""

import pytest
import uuid


class TestMockEmbeddingProvider:
    @pytest.mark.asyncio
    async def test_embed_texts(self):
        from app.rag.embedding_service import MockEmbeddingProvider

        provider = MockEmbeddingProvider(dimension=1536)
        texts = ["Hello world", "RAG system"]
        embeddings = await provider.embed_texts(texts)

        assert len(embeddings) == 2
        assert len(embeddings[0]) == 1536
        assert len(embeddings[1]) == 1536
        assert embeddings[0] != embeddings[1]

    @pytest.mark.asyncio
    async def test_embed_query(self):
        from app.rag.embedding_service import MockEmbeddingProvider

        provider = MockEmbeddingProvider()
        embedding = await provider.embed_query("test query")

        assert len(embedding) == 1536

    @pytest.mark.asyncio
    async def test_deterministic(self):
        from app.rag.embedding_service import MockEmbeddingProvider

        provider = MockEmbeddingProvider()
        e1 = await provider.embed_query("same text")
        e2 = await provider.embed_query("same text")
        e3 = await provider.embed_query("different text")

        assert e1 == e2
        assert e1 != e3

    def test_dimension(self):
        from app.rag.embedding_service import MockEmbeddingProvider

        provider = MockEmbeddingProvider(dimension=768)
        assert provider.dimension == 768


class TestEmbeddingProviderSingleton:
    def test_set_and_get_provider(self):
        from app.rag.embedding_service import (
            set_embedding_provider,
            get_embedding_provider,
            reset_embedding_provider,
            MockEmbeddingProvider,
        )

        mock = MockEmbeddingProvider(dimension=128)
        set_embedding_provider(mock)

        provider = get_embedding_provider()
        assert provider is mock
        assert provider.dimension == 128

        reset_embedding_provider()


class TestIngestionPipeline:
    @pytest.mark.asyncio
    async def test_generate_and_store_embeddings(self, db_session):
        from app.rag.embedding_service import MockEmbeddingProvider, set_embedding_provider, reset_embedding_provider
        from app.rag.ingestion_pipeline import generate_and_store_embeddings
        from app.models.document import Document, DocumentChunk

        set_embedding_provider(MockEmbeddingProvider(dimension=1536))

        doc_id = uuid.uuid4()
        doc = Document(id=doc_id, filename="test.pdf", content_type="application/pdf", status="uploaded")
        db_session.add(doc)
        db_session.commit()

        chunk1 = DocumentChunk(document_id=doc_id, chunk_index=0, page_number=1, content="First chunk text")
        chunk2 = DocumentChunk(document_id=doc_id, chunk_index=1, page_number=1, content="Second chunk text")
        db_session.add_all([chunk1, chunk2])
        db_session.commit()

        result = await generate_and_store_embeddings(db_session, doc, [chunk1, chunk2])

        assert len(result) == 2
        for chunk in result:
            assert chunk.embedding is not None
            assert len(chunk.embedding) == 1536

        # Verify persistence
        db_session.expire_all()
        stored = db_session.query(DocumentChunk).filter_by(document_id=doc_id).all()
        for c in stored:
            assert c.embedding is not None

        reset_embedding_provider()

    @pytest.mark.asyncio
    async def test_run_full_ingestion(self, db_session, monkeypatch):
        from app.rag.embedding_service import MockEmbeddingProvider, set_embedding_provider, reset_embedding_provider
        from app.rag.ingestion_pipeline import run_full_ingestion
        from app.models.document import Document
        from app.services import document_service

        set_embedding_provider(MockEmbeddingProvider(dimension=1536))

        # Mock extract_pdf_text to return test content
        monkeypatch.setattr(
            document_service, "extract_pdf_text",
            lambda path: (["Page 1: This is test content about retrieval augmented generation. It explains vector databases and semantic search. RAG systems combine retrieval with generation for accurate answers."], 1)
        )

        doc_id = uuid.uuid4()
        doc = Document(
            id=doc_id,
            filename="ingestion_test.pdf",
            content_type="application/pdf",
            file_hash="test_hash_ingest",
            status="uploaded",
        )
        db_session.add(doc)
        db_session.commit()

        result = await run_full_ingestion(db_session, str(doc_id))

        assert result.status == "indexed"
        assert result.page_count == 1

        from app.models.document import DocumentChunk
        chunks = db_session.query(DocumentChunk).filter_by(document_id=doc_id).all()
        assert len(chunks) >= 1, f"Expected at least 1 chunk, got {len(chunks)}"
        assert chunks[0].embedding is not None

        reset_embedding_provider()

    @pytest.mark.asyncio
    async def test_ingestion_handles_failure(self, db_session):
        from app.rag.ingestion_pipeline import run_full_ingestion
        from app.models.document import Document

        doc_id = uuid.uuid4()
        doc = Document(
            id=doc_id,
            filename="nonexistent.pdf",
            content_type="application/pdf",
            file_hash="fake_hash_12345",
            status="uploaded",
        )
        db_session.add(doc)
        db_session.commit()

        try:
            await run_full_ingestion(db_session, str(doc_id))
        except Exception:
            pass

        db_session.refresh(doc)
        assert doc.status == "failed"
        assert doc.error_message is not None

    def test_nonexistent_document(self, db_session):
        import pytest as pt
        from app.rag.ingestion_pipeline import run_full_ingestion

        with pt.raises(ValueError):
            # Can't await sync function - use asyncio
            import asyncio
            asyncio.run(run_full_ingestion(db_session, str(uuid.uuid4())))
