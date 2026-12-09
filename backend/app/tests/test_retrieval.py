"""Tests for hybrid retrieval service."""

import uuid
import pytest


class TestCosineSimilarity:
    def test_identical_vectors(self):
        from app.rag.retrieval_service import cosine_similarity

        v = [1.0, 2.0, 3.0]
        sim = cosine_similarity(v, v)
        assert abs(sim - 1.0) < 1e-6

    def test_orthogonal_vectors(self):
        from app.rag.retrieval_service import cosine_similarity

        a = [1.0, 0.0, 0.0]
        b = [0.0, 1.0, 0.0]
        sim = cosine_similarity(a, b)
        assert abs(sim - 0.0) < 1e-6

    def test_opposite_vectors(self):
        from app.rag.retrieval_service import cosine_similarity

        a = [1.0, 0.0]
        b = [-1.0, 0.0]
        sim = cosine_similarity(a, b)
        assert abs(sim - (-1.0)) < 1e-6

    def test_empty_vector(self):
        from app.rag.retrieval_service import cosine_similarity

        assert cosine_similarity([], [1.0]) == 0.0
        assert cosine_similarity([1.0], []) == 0.0


class TestVectorSearch:
    @pytest.mark.asyncio
    async def test_finds_relevant_chunks(self, db_session):
        from app.rag.retrieval_service import vector_search
        from app.rag.embedding_service import MockEmbeddingProvider, set_embedding_provider, reset_embedding_provider
        from app.models.document import Document, DocumentChunk

        set_embedding_provider(MockEmbeddingProvider(dimension=1536))

        doc_id = uuid.uuid4()
        doc = Document(id=doc_id, filename="retrieval_test.pdf", content_type="application/pdf", status="indexed")
        db_session.add(doc)
        db_session.commit()

        provider = MockEmbeddingProvider(dimension=1536)

        # Create chunks with embeddings
        import asyncio
        chunk1_text = "The capital of France is Paris. It is known for the Eiffel Tower."
        chunk2_text = "Machine learning is a subset of artificial intelligence."
        chunk3_text = "France has a rich cultural history in art and cuisine."

        e1 = await provider.embed_texts([chunk1_text])
        e2 = await provider.embed_texts([chunk2_text])
        e3 = await provider.embed_texts([chunk3_text])

        chunks = [
            DocumentChunk(document_id=doc_id, chunk_index=0, content=chunk1_text, embedding=e1[0], metadata_={"embedding_space": provider.space_id}),
            DocumentChunk(document_id=doc_id, chunk_index=1, content=chunk2_text, embedding=e2[0], metadata_={"embedding_space": provider.space_id}),
            DocumentChunk(document_id=doc_id, chunk_index=2, content=chunk3_text, embedding=e3[0], metadata_={"embedding_space": provider.space_id}),
        ]
        db_session.add_all(chunks)
        db_session.commit()

        # Search for Paris-related content
        query_embedding = await provider.embed_query(chunk1_text)
        results = await vector_search(db_session, query_embedding, top_k=3)

        assert len(results) >= 1
        assert "Paris" in results[0]["chunk"].content

        reset_embedding_provider()


class TestKeywordSearch:
    def test_finds_keyword_matches(self, db_session):
        from app.rag.retrieval_service import keyword_search
        from app.models.document import Document, DocumentChunk

        doc_id = uuid.uuid4()
        doc = Document(id=doc_id, filename="kw_test.pdf", content_type="application/pdf", status="indexed")
        db_session.add(doc)
        db_session.commit()

        chunks = [
            DocumentChunk(document_id=doc_id, chunk_index=0, content="Python is a popular programming language for data science."),
            DocumentChunk(document_id=doc_id, chunk_index=1, content="Java is used for enterprise applications."),
            DocumentChunk(document_id=doc_id, chunk_index=2, content="Python supports multiple programming paradigms."),
        ]
        db_session.add_all(chunks)
        db_session.commit()

        results = keyword_search(db_session, "Python programming", top_k=3)
        assert len(results) >= 1
        content = results[0]["chunk"].content
        assert "Python" in content

    def test_no_match_returns_empty(self, db_session):
        from app.rag.retrieval_service import keyword_search
        from app.models.document import Document, DocumentChunk

        doc_id = uuid.uuid4()
        doc = Document(id=doc_id, filename="nomatch.pdf", content_type="application/pdf", status="indexed")
        db_session.add(doc)
        db_session.commit()

        chunk = DocumentChunk(document_id=doc_id, chunk_index=0, content="Some unrelated text content here.")
        db_session.add(chunk)
        db_session.commit()

        results = keyword_search(db_session, "xyzxyz noexist", top_k=3)
        assert len(results) == 0


class TestScoreFusion:
    def test_fuse_combines_scores(self, db_session):
        from app.rag.retrieval_service import fuse_scores
        from app.models.document import Document, DocumentChunk

        doc_id = uuid.uuid4()
        doc = Document(id=doc_id, filename="fuse.pdf", content_type="application/pdf", status="indexed")
        db_session.add(doc)
        db_session.commit()

        c1 = DocumentChunk(id=uuid.uuid4(), document_id=doc_id, chunk_index=0, content="A")
        c2 = DocumentChunk(id=uuid.uuid4(), document_id=doc_id, chunk_index=1, content="B")
        db_session.add_all([c1, c2])
        db_session.commit()

        vector_results = [
            {"chunk": c1, "document_name": "fuse.pdf", "vector_score": 0.9},
            {"chunk": c2, "document_name": "fuse.pdf", "vector_score": 0.3},
        ]
        keyword_results = [
            {"chunk": c2, "document_name": "fuse.pdf", "keyword_score": 0.9},
        ]

        fused = fuse_scores(vector_results, keyword_results, vector_weight=0.7, keyword_weight=0.3, top_k=5)

        assert len(fused) == 2
        # c1: 0.9*0.7 + 0 = 0.63, c2: 0.3*0.7 + 0.9*0.3 = 0.21 + 0.27 = 0.48
        assert fused[0]["chunk"].id == c1.id
        assert fused[1]["chunk"].id == c2.id

    def test_keyword_only_results_included(self, db_session):
        from app.rag.retrieval_service import fuse_scores
        from app.models.document import Document, DocumentChunk

        doc_id = uuid.uuid4()
        doc = Document(id=doc_id, filename="fuse2.pdf", content_type="application/pdf", status="indexed")
        db_session.add(doc)
        db_session.commit()

        c1 = DocumentChunk(id=uuid.uuid4(), document_id=doc_id, chunk_index=0, content="Only keyword match")
        db_session.add(c1)
        db_session.commit()

        vector_results = []
        keyword_results = [{"chunk": c1, "document_name": "fuse2.pdf", "keyword_score": 0.8}]

        fused = fuse_scores(vector_results, keyword_results, top_k=5)
        assert len(fused) == 1
        assert fused[0]["combined_score"] > 0


class TestHybridRetrieve:
    @pytest.mark.asyncio
    async def test_hybrid_retrieve_returns_results(self, db_session):
        from app.rag.retrieval_service import hybrid_retrieve
        from app.rag.embedding_service import MockEmbeddingProvider, set_embedding_provider, reset_embedding_provider
        from app.models.document import Document, DocumentChunk

        set_embedding_provider(MockEmbeddingProvider(dimension=1536))
        provider = MockEmbeddingProvider(dimension=1536)

        doc_id = uuid.uuid4()
        doc = Document(id=doc_id, filename="hybrid.pdf", content_type="application/pdf", status="indexed")
        db_session.add(doc)
        db_session.commit()

        e = await provider.embed_texts([
            "The weather in Paris is pleasant during spring.",
            "Machine learning models need training data.",
        ])

        chunks = [
            DocumentChunk(document_id=doc_id, chunk_index=0, content="The weather in Paris is pleasant during spring.", embedding=e[0], metadata_={"embedding_space": provider.space_id}),
            DocumentChunk(document_id=doc_id, chunk_index=1, content="Machine learning models need training data.", embedding=e[1], metadata_={"embedding_space": provider.space_id}),
        ]
        db_session.add_all(chunks)
        db_session.commit()

        results = await hybrid_retrieve(db_session, "weather in Paris", top_k=2)

        assert len(results) >= 1
        assert any("Paris" in item["chunk"].content for item in results)
        assert "vector_score" in results[0]
        assert "keyword_score" in results[0]
        assert "combined_score" in results[0]
        assert "document_name" in results[0]

        reset_embedding_provider()
