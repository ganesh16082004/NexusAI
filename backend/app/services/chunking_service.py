"""Page-aware fixed-token, recursive and embedding-based semantic chunking."""
import math
import re
from bisect import bisect_left, bisect_right
from typing import Literal

import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter
from sqlalchemy.orm import Session

from app.models.document import Document, DocumentChunk
from app.core.config import settings
from app.rag.embedding_service import BaseEmbeddingProvider, get_embedding_provider

ChunkingStrategy = Literal["fixed", "recursive", "semantic"]


class ChunkingConfigError(ValueError):
    """Invalid chunking parameters."""


def get_tokenizer():
    return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(get_tokenizer().encode_ordinary(text))


def resolve_chunking_options(strategy="recursive", chunk_size=None, chunk_overlap=None, semantic_threshold=0.65):
    size = settings.CHUNK_SIZE if chunk_size is None else chunk_size
    overlap = (0 if strategy == "semantic" else settings.CHUNK_OVERLAP) if chunk_overlap is None else chunk_overlap
    if strategy not in ("fixed", "recursive", "semantic"):
        raise ChunkingConfigError("Unknown chunking strategy")
    if not 1 <= size <= 4096 or not 0 <= overlap < size:
        raise ChunkingConfigError("Chunk size must be 1–4096 tokens; overlap must be smaller than size")
    if not 0 <= semantic_threshold <= 1:
        raise ChunkingConfigError("Semantic similarity threshold must be between 0 and 1")
    if strategy == "semantic" and overlap:
        raise ChunkingConfigError("Semantic chunking uses zero overlap")
    return size, overlap


def fixed_token_chunks(text: str, size: int, overlap: int) -> list[str]:
    """Slice token windows without splitting a UTF-8 code point."""
    tokenizer = get_tokenizer()
    tokens = tokenizer.encode_ordinary(text)
    if not tokens:
        return []
    raw = text.encode("utf-8")
    offsets = [0]
    for token in tokens:
        offsets.append(offsets[-1] + len(tokenizer.decode_single_token_bytes(token)))
    # A boundary is valid when it is not followed by a UTF-8 continuation byte.
    boundaries = [i for i, offset in enumerate(offsets)
                  if offset == len(raw) or raw[offset] & 0xC0 != 0x80]
    result = []
    start = 0
    while start < len(tokens):
        end = boundaries[bisect_right(boundaries, start + size) - 1]
        if end <= start:
            raise ChunkingConfigError("Chunk size is too small for a complete Unicode character")
        piece = raw[offsets[start]:offsets[end]].decode("utf-8")
        # Re-tokenization can differ at the boundaries of a window.
        while count_tokens(piece) > size:
            end = boundaries[bisect_left(boundaries, end) - 1]
            if end <= start:
                raise ChunkingConfigError("Chunk size is too small for the input")
            piece = raw[offsets[start]:offsets[end]].decode("utf-8")
        if piece.strip():
            result.append(piece)
        if end == len(tokens):
            break
        start = boundaries[bisect_left(boundaries, max(start + 1, end - overlap))]
    return result


def recursive_chunks(text: str, size: int, overlap: int) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=size,
        chunk_overlap=overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=count_tokens,
    )
    result = []
    for piece in splitter.split_text(text):
        if count_tokens(piece) > size:
            result.extend(fixed_token_chunks(piece, size, overlap))
        else:
            result.append(piece)
    return result


def _record(text, page, strategy, size, overlap, threshold=None):
    metadata = {"chunking_strategy": strategy, "chunk_size": size, "chunk_overlap": overlap}
    if threshold is not None:
        metadata["semantic_threshold"] = threshold
    return {"content": text, "page_number": page, "token_count": count_tokens(text), "metadata": metadata}


def chunk_document(
    pages: list[str],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    *,
    strategy: ChunkingStrategy = "recursive",
) -> list[dict]:
    """Synchronous fixed/recursive splitting. Page numbers remain 1-based."""
    size, overlap = resolve_chunking_options(strategy, chunk_size, chunk_overlap)
    if strategy == "semantic":
        raise ChunkingConfigError("Use chunk_document_async for semantic chunking")
    splitter = fixed_token_chunks if strategy == "fixed" else recursive_chunks
    return [
        _record(piece, page, strategy, size, overlap)
        for page, text in enumerate(pages, start=1) if text.strip()
        for piece in splitter(text, size, overlap) if piece.strip()
    ]


def _sentence_units(text: str, size: int) -> list[str]:
    """Preserve source order and whitespace while splitting at sentence/line boundaries."""
    units = []
    start = 0
    for match in re.finditer(r"(?<=[.!?])\s+|\n+", text):
        end = match.end()
        if text[start:end].strip():
            units.append(text[start:end])
            start = end
    if text[start:].strip():
        units.append(text[start:])
    # Long sentences still need to respect the maximum token budget.
    return [piece for unit in units for piece in (
        fixed_token_chunks(unit, size, 0) if count_tokens(unit) > size else [unit]
    )]


def _cosine(a: list[float], b: list[float]) -> float:
    if len(a) != len(b):
        raise RuntimeError("Semantic embedding dimensions do not match")
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return sum(x * y for x, y in zip(a, b)) / norm if norm else 0.0


async def semantic_chunks(text: str, size: int, threshold: float, provider: BaseEmbeddingProvider) -> list[str]:
    """Group neighboring sentences until similarity drops or token budget is reached."""
    units = _sentence_units(text, size)
    if len(units) <= 1:
        return [unit.strip() for unit in units if unit.strip()]
    vectors = []
    for i in range(0, len(units), 64):
        batch = units[i:i + 64]
        embed = getattr(provider, "embed_similarity", provider.embed_texts)
        result = await embed([unit.strip() for unit in batch])
        if len(result) != len(batch):
            raise RuntimeError("Semantic embedding provider returned an unexpected number of vectors")
        vectors.extend(result)
    chunks = []
    current = units[0]
    for i in range(1, len(units)):
        candidate = current + units[i]
        if _cosine(vectors[i - 1], vectors[i]) < threshold or count_tokens(candidate) > size:
            if current.strip():
                chunks.append(current.strip())
            current = units[i]
        else:
            current = candidate
    if current.strip():
        chunks.append(current.strip())
    return chunks


async def chunk_document_async(
    pages: list[str],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
    *,
    strategy: ChunkingStrategy = "recursive",
    semantic_threshold: float = 0.65,
    provider: BaseEmbeddingProvider | None = None,
) -> list[dict]:
    size, overlap = resolve_chunking_options(strategy, chunk_size, chunk_overlap, semantic_threshold)
    if strategy != "semantic":
        return chunk_document(pages, size, overlap, strategy=strategy)
    provider = provider or get_embedding_provider()
    chunks = []
    for page, text in enumerate(pages, start=1):
        if not text.strip():
            continue
        for piece in await semantic_chunks(text, size, semantic_threshold, provider):
            chunks.append(_record(piece, page, strategy, size, overlap, semantic_threshold))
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
            metadata_=chunk_data.get("metadata"),
        )
        db.add(chunk)
        db_chunks.append(chunk)

    if commit:
        db.commit()
    else:
        db.flush()
    return db_chunks
