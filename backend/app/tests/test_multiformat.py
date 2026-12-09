"""Multi-format extraction and upload regression tests."""
import io

import pytest
from docx import Document as WordDocument

from app.services.document_service import DocumentExtractionError, extract_document_text


def test_text_utf8_bom(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("Revenue increased.", encoding="utf-8-sig")
    assert extract_document_text(path) == (["Revenue increased."], 1)


def test_csv_preserves_column_meaning(tmp_path):
    path = tmp_path / "report.csv"
    path.write_text('department,revenue\n"Sales, West",1200\n', encoding="utf-8")
    sections, count = extract_document_text(path)
    assert count == 1
    assert "department: Sales, West" in sections[0]
    assert "revenue: 1200" in sections[0]


def test_csv_multiple_groups(tmp_path):
    path = tmp_path / "report.csv"
    path.write_text("id,value\n" + "\n".join(f"{i},{i * 2}" for i in range(51)), encoding="utf-8")
    sections, count = extract_document_text(path)
    assert count == 2
    assert "id: 50 | value: 100" in sections[1]


def test_docx_heading_and_table_order(tmp_path):
    path = tmp_path / "policy.docx"
    doc = WordDocument()
    doc.add_heading("Policy", level=1)
    doc.add_paragraph("Annual allowance")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Type"
    table.cell(0, 1).text = "Amount"
    table.cell(1, 0).text = "Travel"
    table.cell(1, 1).text = "500"
    doc.add_heading("Exceptions", level=1)
    doc.add_paragraph("Manager approval required.")
    doc.save(path)
    sections, count = extract_document_text(path)
    assert count == 2
    assert "Travel | 500" in sections[0]
    assert sections[0].index("Annual allowance") < sections[0].index("Travel | 500")
    assert sections[1].startswith("Exceptions")


@pytest.mark.parametrize("filename,content", [
    ("empty.txt", b"  "),
    ("invalid.docx", b"not a zip"),
    ("invalid.csv", b"a,b\n1,2,3"),
    ("invalid.txt", b"\xff"),
])
def test_invalid_documents(tmp_path, filename, content):
    path = tmp_path / filename
    path.write_bytes(content)
    with pytest.raises(DocumentExtractionError):
        extract_document_text(path)


@pytest.mark.asyncio
@pytest.mark.parametrize("filename,content", [
    ("notes.TXT", b"Annual leave is twenty days."),
    ("report.csv", b"name,amount\nTravel,500"),
])
async def test_upload_and_index(test_client, db_session, monkeypatch, tmp_path, filename, content):
    from app.services import document_service
    from app.rag.embedding_service import MockEmbeddingProvider, set_embedding_provider, reset_embedding_provider
    monkeypatch.setattr(document_service, "UPLOAD_DIR", tmp_path)
    set_embedding_provider(MockEmbeddingProvider())
    try:
        response = await test_client.post("/documents/upload", files={"file": (filename, io.BytesIO(content), "application/octet-stream")})
        assert response.status_code == 200, response.text
        document_id = response.json()["document_id"]
        response = await test_client.post(f"/documents/{document_id}/process")
        assert response.status_code == 200, response.text
        assert response.json()["status"] == "indexed"
        response = await test_client.get(f"/documents/{document_id}/chunks")
        assert response.status_code == 200
        assert response.json()
    finally:
        reset_embedding_provider()
