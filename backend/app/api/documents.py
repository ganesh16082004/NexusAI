from pathlib import Path

from fastapi import APIRouter, UploadFile, File, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.models.document import Document, DocumentChunk
from app.schemas.document import (
    DocumentResponse,
    DocumentListResponse,
    DocumentChunkResponse,
    UploadResponse,
)
from app.services.document_service import DocumentExtractionError, process_document_upload
from app.services.document_extractors import SUPPORTED_TYPES
from app.rag.ingestion_pipeline import run_full_ingestion
from app.rag.provider_client import ProviderError
from app.services.chunking_service import ChunkingConfigError, ChunkingStrategy

router = APIRouter(prefix="/documents", tags=["documents"])
MAX_UPLOAD_BYTES = 20 * 1024 * 1024


@router.post("/upload", response_model=UploadResponse)
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    suffix = Path(file.filename or "").suffix.lower()
    if suffix not in SUPPORTED_TYPES:
        raise HTTPException(status_code=400, detail="Supported formats: PDF, DOCX, TXT, CSV")

    content = await file.read(MAX_UPLOAD_BYTES + 1)
    if not content:
        raise HTTPException(status_code=400, detail="Empty file")
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Maximum file size is 20 MB")

    try:
        doc = await process_document_upload(
            db=db,
            filename=file.filename,
            content=content,
            content_type=SUPPORTED_TYPES[suffix],
        )
    except DocumentExtractionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return UploadResponse(
        document_id=doc.id,
        filename=doc.filename,
        status=doc.status,
        page_count=doc.page_count,
        message="Document uploaded successfully",
    )


@router.get("/", response_model=DocumentListResponse)
def list_documents(db: Session = Depends(get_db)):
    docs = db.query(Document).order_by(Document.created_at.desc()).all()
    return DocumentListResponse(
        documents=[DocumentResponse.model_validate(d) for d in docs],
        total=len(docs),
    )


@router.get("/{document_id}", response_model=DocumentResponse)
def get_document(document_id: str, db: Session = Depends(get_db)):
    doc = db.query(Document).filter(Document.id == document_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    return DocumentResponse.model_validate(doc)


@router.get("/{document_id}/chunks", response_model=list[DocumentChunkResponse])
def get_document_chunks(document_id: str, db: Session = Depends(get_db)):
    doc = db.query(Document).filter(Document.id == document_id).first()
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    chunks = (
        db.query(DocumentChunk)
        .filter(DocumentChunk.document_id == document_id)
        .order_by(DocumentChunk.chunk_index)
        .all()
    )
    return [DocumentChunkResponse.model_validate(c) for c in chunks]


@router.post("/{document_id}/process", response_model=DocumentResponse)
async def process_document(
    document_id: str,
    db: Session = Depends(get_db),
    strategy: ChunkingStrategy = "recursive",
    chunk_size: int | None = Query(None, ge=16, le=4096),
    chunk_overlap: int | None = Query(None, ge=0, le=4095),
    semantic_threshold: float = Query(0.65, ge=0, le=1),
):
    try:
        doc = await run_full_ingestion(
            db, document_id, strategy=strategy, chunk_size=chunk_size,
            chunk_overlap=chunk_overlap, semantic_threshold=semantic_threshold,
        )
        return DocumentResponse.model_validate(doc)
    except ProviderError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e
    except (DocumentExtractionError, ChunkingConfigError) as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e)) from e
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
