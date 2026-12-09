"""Tests for document chunking pipeline."""

import pytest


class TestChunking:
    def test_count_tokens(self):
        from app.services.chunking_service import count_tokens

        n = count_tokens("Hello world")
        assert n >= 2

        n2 = count_tokens("")
        assert n2 == 0

        n3 = count_tokens("This is a longer sentence with more tokens to count.")
        assert n3 > 5

    def test_chunk_document_single_page(self):
        from app.services.chunking_service import chunk_document

        pages = ["This is page one. It has some content that will be chunked."]
        chunks = chunk_document(pages, chunk_size=100, chunk_overlap=20)

        assert len(chunks) >= 1
        assert chunks[0]["page_number"] == 1
        assert "page one" in chunks[0]["content"].lower() or "This is" in chunks[0]["content"]
        assert "token_count" in chunks[0]

    def test_chunk_document_multi_page(self):
        from app.services.chunking_service import chunk_document

        pages = [
            "Page one content about machine learning and artificial intelligence.",
            "Page two content about deep learning and neural networks.",
            "Page three content about natural language processing.",
        ]
        chunks = chunk_document(pages, chunk_size=100, chunk_overlap=20)

        assert len(chunks) >= 3
        # Verify different pages have correct page numbers
        page_numbers = {c["page_number"] for c in chunks}
        assert page_numbers.issubset({1, 2, 3})

    def test_chunk_document_empty_page_skipped(self):
        from app.services.chunking_service import chunk_document

        pages = ["Page one content.", "", "  "]
        chunks = chunk_document(pages, chunk_size=100, chunk_overlap=20)

        # Empty pages should be skipped
        page_numbers = [c["page_number"] for c in chunks]
        assert all(pn == 1 for pn in page_numbers)  # Only page 1 has content

    def test_chunk_document_large_text(self):
        from app.services.chunking_service import chunk_document

        paragraphs = ["This is paragraph %d with content about retrieval augmented generation systems and vector databases." % i for i in range(50)]
        pages = ["\n\n".join(paragraphs)]

        chunks = chunk_document(pages, chunk_size=300, chunk_overlap=30)

        assert len(chunks) > 1
        for chunk in chunks:
            assert chunk["token_count"] > 0

    def test_store_chunks(self, db_session):
        from app.services.chunking_service import chunk_document, store_chunks
        from app.models.document import Document
        import uuid

        doc_id = uuid.uuid4()
        doc = Document(
            id=doc_id,
            filename="chunk_test.pdf",
            content_type="application/pdf",
            status="uploaded",
            page_count=2,
        )
        db_session.add(doc)
        db_session.commit()

        pages = [
            "First page text about retrieval augmented generation.",
            "Second page text about vector embeddings.",
        ]
        chunks_data = chunk_document(pages, chunk_size=200, chunk_overlap=30)
        db_chunks = store_chunks(db_session, doc, chunks_data)

        assert len(db_chunks) >= 2
        assert all(c.document_id == doc_id for c in db_chunks)
        assert all(c.token_count > 0 for c in db_chunks)

    def test_chunk_ordering(self, db_session):
        from app.services.chunking_service import chunk_document, store_chunks
        from app.models.document import Document
        import uuid

        doc_id = uuid.uuid4()
        doc = Document(id=doc_id, filename="order_test.pdf", content_type="application/pdf", status="uploaded")
        db_session.add(doc)
        db_session.commit()

        pages = ["A B C D E F G H I J K L M N O P Q R S T U V W X Y Z"]
        chunks_data = chunk_document(pages, chunk_size=50, chunk_overlap=0)
        db_chunks = store_chunks(db_session, doc, chunks_data)

        for i, chunk in enumerate(db_chunks):
            assert chunk.chunk_index == i
