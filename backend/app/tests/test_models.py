"""Tests for database models and table creation."""


class TestDatabaseModels:
    def test_create_document(self, db_session):
        from app.models.document import Document
        import uuid

        doc = Document(
            id=uuid.uuid4(),
            filename="test.pdf",
            content_type="application/pdf",
            status="uploaded",
        )
        db_session.add(doc)
        db_session.commit()

        retrieved = db_session.query(Document).filter_by(filename="test.pdf").first()
        assert retrieved is not None
        assert retrieved.filename == "test.pdf"
        assert retrieved.status == "uploaded"

    def test_create_document_chunk(self, db_session):
        from app.models.document import Document, DocumentChunk
        import uuid

        doc_id = uuid.uuid4()
        doc = Document(
            id=doc_id,
            filename="test.pdf",
            content_type="application/pdf",
            status="uploaded",
        )
        db_session.add(doc)
        db_session.commit()

        chunk = DocumentChunk(
            document_id=doc_id,
            chunk_index=0,
            page_number=1,
            content="This is a test chunk.",
            token_count=5,
        )
        db_session.add(chunk)
        db_session.commit()

        retrieved = db_session.query(DocumentChunk).filter_by(document_id=doc_id).first()
        assert retrieved is not None
        assert retrieved.content == "This is a test chunk."
        assert retrieved.page_number == 1
        assert retrieved.chunk_index == 0

    def test_create_query_log(self, db_session):
        from app.models.document import QueryLog
        import uuid

        log = QueryLog(
            id=uuid.uuid4(),
            question="What is RAG?",
            answer="RAG stands for Retrieval-Augmented Generation.",
            latency_ms=500.0,
            token_usage={"prompt": 100, "completion": 50},
            estimated_cost_usd=0.0015,
        )
        db_session.add(log)
        db_session.commit()

        retrieved = db_session.query(QueryLog).filter_by(question="What is RAG?").first()
        assert retrieved is not None
        assert retrieved.latency_ms == 500.0
        assert retrieved.estimated_cost_usd == 0.0015

    def test_create_evaluation_run(self, db_session):
        from app.models.document import EvaluationRun
        import uuid

        run = EvaluationRun(
            id=uuid.uuid4(),
            name="v1 baseline",
            metrics={"retrieval_hit_rate": 0.85},
        )
        db_session.add(run)
        db_session.commit()

        retrieved = db_session.query(EvaluationRun).filter_by(name="v1 baseline").first()
        assert retrieved is not None
        assert retrieved.metrics["retrieval_hit_rate"] == 0.85

    def test_create_evaluation_example(self, db_session):
        from app.models.document import EvaluationExample
        import uuid

        ex = EvaluationExample(
            id=uuid.uuid4(),
            question="What is the capital of France?",
            expected_answer="Paris",
            expected_chunk_keywords=["capital", "France", "Paris"],
        )
        db_session.add(ex)
        db_session.commit()

        retrieved = db_session.query(EvaluationExample).filter_by(question="What is the capital of France?").first()
        assert retrieved is not None
        assert "Paris" in retrieved.expected_answer

    def test_document_chunk_cascade_delete(self, db_session):
        from app.models.document import Document, DocumentChunk
        import uuid

        doc_id = uuid.uuid4()
        doc = Document(id=doc_id, filename="test.pdf", content_type="application/pdf", status="uploaded")
        db_session.add(doc)
        db_session.commit()

        chunk = DocumentChunk(document_id=doc_id, chunk_index=0, content="chunk content")
        db_session.add(chunk)
        db_session.commit()

        db_session.delete(doc)
        db_session.commit()

        chunks = db_session.query(DocumentChunk).filter_by(document_id=doc_id).all()
        assert len(chunks) == 0
