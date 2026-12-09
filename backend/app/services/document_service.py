import hashlib
import os
from pathlib import Path
from typing import Optional

import pypdf
from sqlalchemy.orm import Session

from app.models.document import Document
from app.services.document_extractors import SUPPORTED_TYPES, extract_non_pdf

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)


def compute_file_hash(content: bytes) -> str:
    return hashlib.sha256(content).hexdigest()


async def save_upload_file(filename: str, content: bytes) -> Path:
    """Save uploaded file to disk and return its path."""
    file_hash = compute_file_hash(content)
    ext = Path(filename).suffix or ".bin"
    safe_name = f"{file_hash}{ext}"
    file_path = UPLOAD_DIR / safe_name
    file_path.write_bytes(content)
    return file_path


def extract_pdf_text(file_path: Path) -> tuple[list[str], int]:
    """Extract text from a PDF file, returning list of page texts and page count."""
    reader = pypdf.PdfReader(str(file_path))
    pages = []
    for page in reader.pages:
        text = page.extract_text() or ""
        pages.append(text.strip())
    return pages, len(reader.pages)


class DocumentExtractionError(ValueError):
    """A user-supplied document could not be parsed."""


def extract_document_text(file_path: Path) -> tuple[list[str], int]:
    """Dispatch to the correct parser while retaining the existing PDF path."""
    suffix = file_path.suffix.lower()
    if suffix not in SUPPORTED_TYPES:
        raise DocumentExtractionError("Unsupported document format")
    try:
        if suffix == ".pdf":
            return extract_pdf_text(file_path)
        return extract_non_pdf(file_path)
    except Exception as exc:
        raise DocumentExtractionError(
            f"Unable to read {suffix[1:].upper()} document. Check the format and file contents."
        ) from exc


def create_document_record(
    db: Session,
    filename: str,
    content_type: str,
    file_hash: str,
    page_count: int,
) -> Document:
    """Create a Document record in the database."""
    doc = Document(
        filename=filename,
        content_type=content_type,
        file_hash=file_hash,
        page_count=page_count,
        status="uploaded",
    )
    db.add(doc)
    db.commit()
    db.refresh(doc)
    return doc


def check_duplicate(db: Session, file_hash: str) -> Optional[Document]:
    """Check if a file with the given hash already exists."""
    return db.query(Document).filter(Document.file_hash == file_hash).first()


async def process_document_upload(
    db: Session, filename: str, content: bytes, content_type: str = "application/pdf"
) -> Document:
    """Full document upload pipeline: save, hash, extract text, create record."""
    file_hash = compute_file_hash(content)

    existing = check_duplicate(db, file_hash)
    if existing:
        return existing

    file_path = await save_upload_file(filename, content)
    try:
        _, page_count = extract_document_text(file_path)
    except DocumentExtractionError:
        file_path.unlink(missing_ok=True)
        raise

    doc = create_document_record(
        db=db,
        filename=filename,
        content_type=content_type,
        file_hash=file_hash,
        page_count=page_count,
    )
    return doc


def run_chunking_pipeline(db: Session, document_id: str) -> Document:
    """Run chunking on a document: extract text, chunk, store chunks."""
    from app.services.chunking_service import chunk_document, store_chunks

    doc = db.query(Document).filter(Document.id == document_id).first()
    if not doc:
        raise ValueError("Document not found")

    doc.status = "processing"
    db.commit()

    try:
        from pathlib import Path
        # Determine file path from hash
        file_hash = doc.file_hash
        ext = Path(doc.filename).suffix or ".bin"
        file_path = UPLOAD_DIR / f"{file_hash}{ext}"

        pages, page_count = extract_document_text(file_path)
        chunks = chunk_document(pages)
        store_chunks(db, doc, chunks)

        doc.status = "indexed"
        doc.page_count = page_count
        db.commit()
        db.refresh(doc)
    except Exception as e:
        doc.status = "failed"
        doc.error_message = str(e)
        db.commit()
        raise

    return doc
