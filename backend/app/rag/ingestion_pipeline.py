"""Full document ingestion pipeline: chunking + embedding."""

from sqlalchemy.orm import Session

from app.models.document import Document, DocumentChunk
from app.core.config import settings
from app.rag.embedding_service import get_embedding_provider, validated_vectors, VECTOR_DIMENSION
from app.rag.provider_client import ProviderError


async def generate_and_store_embeddings(
    db: Session,
    document: Document,
    chunks: list[DocumentChunk],
    *,
    commit: bool = True,
) -> list[DocumentChunk]:
    """Generate embeddings for chunks and store them."""
    provider = get_embedding_provider()
    if provider.dimension != VECTOR_DIMENSION:
        raise ProviderError(f"Database requires {VECTOR_DIMENSION}-dimensional embeddings.")
    texts = [c.content for c in chunks]
    embeddings = await provider.embed_texts(texts)

    validated_vectors(embeddings, len(chunks), VECTOR_DIMENSION)

    for chunk, embedding in zip(chunks, embeddings):
        chunk.embedding = embedding
        chunk.metadata_ = {**(chunk.metadata_ or {}), "embedding_space": provider.space_id}

    if commit:
        db.commit()
    return chunks


async def run_full_ingestion(
    db: Session,
    document_id: str,
    *,
    strategy: str = "recursive",
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    semantic_threshold: float = 0.65,
) -> Document:
    """Run full ingestion: chunking + embedding generation."""
    from app.services.document_service import DocumentExtractionError, extract_document_text, UPLOAD_DIR
    from app.services.chunking_service import chunk_document_async, resolve_chunking_options, store_chunks

    doc = db.query(Document).filter(Document.id == document_id).first()
    if not doc:
        raise ValueError("Document not found")

    size, overlap = resolve_chunking_options(strategy, chunk_size, chunk_overlap, semantic_threshold)

    doc.status = "processing"
    doc.error_message = None
    db.commit()

    try:
        from pathlib import Path
        ext = Path(doc.filename).suffix or ".bin"
        file_path = UPLOAD_DIR / f"{doc.file_hash}{ext}"

        pages, page_count = extract_document_text(file_path)
        chunks_data = await chunk_document_async(
            pages, size, overlap, strategy=strategy, semantic_threshold=semantic_threshold,
        )
        if not chunks_data:
            raise DocumentExtractionError("No indexable text found in the document")

        # Replace previous chunks atomically, including on retry.
        db.query(DocumentChunk).filter(DocumentChunk.document_id == doc.id).delete(synchronize_session=False)
        db_chunks = store_chunks(db, doc, chunks_data, commit=False)
        await generate_and_store_embeddings(db, doc, db_chunks, commit=False)

        doc.status = "indexed"
        doc.page_count = page_count
        db.commit()
        db.refresh(doc)
    except Exception as e:
        db.rollback()
        doc.status = "failed"
        doc.error_message = str(e)
        db.commit()
        raise

    return doc
