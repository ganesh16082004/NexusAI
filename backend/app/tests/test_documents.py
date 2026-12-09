"""Tests for document upload, PDF extraction, and document API endpoints."""

import io
import uuid

import pytest
from pypdf import PdfWriter


def create_simple_test_pdf() -> bytes:
    """Create a minimal valid test PDF."""
    writer = PdfWriter()
    writer.add_blank_page(width=612, height=792)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


class TestPDFExtraction:
    def test_extract_text_from_blank_pdf(self):
        from app.services.document_service import extract_pdf_text
        from pathlib import Path

        pdf_bytes = create_simple_test_pdf()
        tmp = Path("uploads") / "_test_blank.pdf"
        tmp.parent.mkdir(exist_ok=True)
        tmp.write_bytes(pdf_bytes)

        try:
            pages, count = extract_pdf_text(tmp)
            assert count == 1
            assert len(pages) == 1
            # Blank pages have no text, but extraction should succeed
        finally:
            tmp.unlink(missing_ok=True)

    def test_pdf_page_count(self):
        from app.services.document_service import extract_pdf_text
        from pathlib import Path

        pdf_bytes = create_simple_test_pdf()
        tmp = Path("uploads") / "_test_pagecount.pdf"
        tmp.parent.mkdir(exist_ok=True)
        tmp.write_bytes(pdf_bytes)

        try:
            pages, count = extract_pdf_text(tmp)
            assert count == 1
        finally:
            tmp.unlink(missing_ok=True)


class TestDocumentService:
    def test_compute_file_hash(self, db_session):
        from app.services.document_service import compute_file_hash

        hash1 = compute_file_hash(b"test content")
        hash2 = compute_file_hash(b"test content")
        hash3 = compute_file_hash(b"different content")

        assert hash1 == hash2
        assert hash1 != hash3
        assert len(hash1) == 64

    def test_create_document_record(self, db_session):
        from app.services.document_service import create_document_record
        from app.models.document import Document

        doc = create_document_record(
            db=db_session,
            filename="test.pdf",
            content_type="application/pdf",
            file_hash="abc123",
            page_count=5,
        )

        assert doc.id is not None
        assert doc.filename == "test.pdf"
        assert doc.page_count == 5
        assert doc.status == "uploaded"

        retrieved = db_session.query(Document).filter_by(id=doc.id).first()
        assert retrieved is not None

    def test_check_duplicate(self, db_session):
        from app.services.document_service import check_duplicate, create_document_record

        create_document_record(
            db=db_session,
            filename="dup.pdf",
            content_type="application/pdf",
            file_hash="unique_hash_123",
            page_count=2,
        )

        found = check_duplicate(db_session, "unique_hash_123")
        assert found is not None
        assert found.filename == "dup.pdf"

        not_found = check_duplicate(db_session, "nonexistent_hash")
        assert not_found is None


class TestDocumentAPI:
    @pytest.mark.asyncio
    async def test_upload_document(self, test_client, db_session, monkeypatch):
        from app.api import documents

        pdf_bytes = create_simple_test_pdf()

        async def mock_process(db, filename, content, content_type):
            from app.services.document_service import create_document_record, compute_file_hash
            file_hash = compute_file_hash(content)
            return create_document_record(
                db=db, filename=filename, content_type=content_type,
                file_hash=file_hash, page_count=1,
            )

        monkeypatch.setattr(documents, "process_document_upload", mock_process)

        response = await test_client.post(
            "/documents/upload",
            files={"file": ("test_api.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
        )
        assert response.status_code == 200
        data = response.json()
        assert data["filename"] == "test_api.pdf"
        assert data["status"] == "uploaded"
        assert "document_id" in data

    @pytest.mark.asyncio
    async def test_upload_rejects_unsupported_format(self, test_client, db_session):
        response = await test_client.post(
            "/documents/upload",
            files={"file": ("test.exe", io.BytesIO(b"not supported"), "application/octet-stream")},
        )
        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_upload_rejects_empty_file(self, test_client, db_session):
        response = await test_client.post(
            "/documents/upload",
            files={"file": ("empty.pdf", io.BytesIO(b""), "application/pdf")},
        )
        assert response.status_code == 400

    @pytest.mark.asyncio
    async def test_list_documents(self, test_client, db_session):
        from app.models.document import Document
        doc = Document(filename="list_test.pdf", content_type="application/pdf", status="uploaded", page_count=3)
        db_session.add(doc)
        db_session.commit()

        response = await test_client.get("/documents/")
        assert response.status_code == 200
        data = response.json()
        assert data["total"] >= 1
        filenames = [d["filename"] for d in data["documents"]]
        assert "list_test.pdf" in filenames

    @pytest.mark.asyncio
    async def test_get_document_by_id(self, test_client, db_session):
        from app.models.document import Document
        doc = Document(filename="get_test.pdf", content_type="application/pdf", status="uploaded", page_count=2)
        db_session.add(doc)
        db_session.commit()
        doc_id = str(doc.id)

        response = await test_client.get(f"/documents/{doc_id}")
        assert response.status_code == 200
        data = response.json()
        assert data["filename"] == "get_test.pdf"
        assert data["page_count"] == 2

    @pytest.mark.asyncio
    async def test_get_document_not_found(self, test_client, db_session):
        response = await test_client.get(f"/documents/{uuid.uuid4()}")
        assert response.status_code == 404
