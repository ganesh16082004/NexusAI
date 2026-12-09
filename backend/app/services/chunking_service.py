import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy.orm import Session

from app.models.document import Document, DocumentChunk
from app.core.config import settings


def get_tokenizer():
    """Get tiktoken tokenizer for GPT models."""
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    """Count tokens in a text string using tiktoken."""
    try:
        tokenizer = get_tokenizer()
        return len(tokenizer.encode(text))
    except Exception:
        # Fallback: approximate token count (~1 token per 4 chars)
        return len(text) // 4


def chunk_document(
    pages: list[str],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[dict]:
    """
    Chunk a document's pages into smaller pieces with page metadata.

    Returns a list of dicts with keys: content, page_number, token_count
    """
    chunk_size = chunk_size if chunk_size is not None else settings.CHUNK_SIZE
    chunk_overlap = chunk_overlap if chunk_overlap is not None else settings.CHUNK_OVERLAP

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=count_tokens,
    )

    chunks = []
    for page_idx, page_text in enumerate(pages):
        if not page_text.strip():
            continue
        page_chunks = text_splitter.split_text(page_text)
        for chunk_text in page_chunks:
            chunks.append({
                "content": chunk_text,
                "page_number": page_idx + 1,  # 1-based page numbers
                "token_count": count_tokens(chunk_text),
            })

    return chunks


def store_chunks(
    db: Session,
    document: Document,
    chunks: list[dict],
    *,
    commit: bool = True,
) -> list[DocumentChunk]:
    """Store chunks in the database for a given document."""
    db_chunks = []
    for idx, chunk_data in enumerate(chunks):
        chunk = DocumentChunk(
            document_id=document.id,
            chunk_index=idx,
            page_number=chunk_data["page_number"],
            content=chunk_data["content"],
            token_count=chunk_data["token_count"],
        )
        db.add(chunk)
        db_chunks.append(chunk)

    if commit:
        db.commit()
    else:
        db.flush()
    return db_chunks
