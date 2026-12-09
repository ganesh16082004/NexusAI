"""Full document ingestion pipeline: chunking + embedding."""

from sqlalchemy.orm import Session

from app.models.document import Document, DocumentChunk
from app.core.config import settings
from app.rag.embedding_service import get_embedding_provider


async def generate_and_store_embeddings(
    db: Session,
    document: Document,
    chunks: list[DocumentChunk],
) -> list[DocumentChunk]:
    """Generate embeddings for chunks and store them."""
    provider = get_embedding_provider()
    texts = [c.content for c in chunks]
    embeddings = await provider.embed_texts(texts)

    for chunk, embedding in zip(chunks, embeddings):
        chunk.embedding = embedding

    db.commit()
    return chunks


async def run_full_ingestion(db: Session, document_id: str) -> Document:
    """Run full ingestion: chunking + embedding generation."""
    from app.services.document_service import extract_pdf_text, UPLOAD_DIR
    from app.services.chunking_service import chunk_document, store_chunks

    doc = db.query(Document).filter(Document.id == document_id).first()
    if not doc:
        raise ValueError("Document not found")

    doc.status = "processing"
    db.commit()

    try:
        from pathlib import Path
        ext = Path(doc.filename).suffix or ".bin"
        file_path = UPLOAD_DIR / f"{doc.file_hash}{ext}"

        pages, page_count = extract_pdf_text(file_path)
        chunks_data = chunk_document(pages)
        db_chunks = store_chunks(db, doc, chunks_data)

        await generate_and_store_embeddings(db, doc, db_chunks)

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
