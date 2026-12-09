"""Citation-grounded answer generation service."""

from typing import Optional
from app.core.config import settings
from app.rag.retrieval_service import hybrid_retrieve


SYSTEM_PROMPT = """You are a helpful, precise document assistant. Answer the user's question using ONLY the provided context chunks below.

RULES:
1. Base your answer strictly on the provided context. Do NOT use outside knowledge.
2. Cite sources inline using bracket notation: [1], [2], etc.
3. Each citation [N] must reference the corresponding chunk number from the context.
4. If the context does NOT contain enough information to answer, respond with:
   "I could not find enough information in the uploaded documents to answer this."
5. Be concise but complete.
6. Do not make up information or guess.
7. Always cite at least one source if you provide an answer."""

USER_PROMPT_TEMPLATE = """Context chunks:

{context}

Question: {question}

Answer:"""


def build_context_text(retrieved_chunks: list[dict]) -> str:
    """Build a formatted context string from retrieved chunks."""
    lines = []
    for i, item in enumerate(retrieved_chunks, 1):
        chunk = item["chunk"]
        location = "Page" if item["document_name"].lower().endswith(".pdf") else "Section"
        lines.append(f"[{i}] (Document: {item['document_name']}, {location}: {chunk.page_number or 'N/A'})")
        lines.append(chunk.content)
        lines.append("")
    return "\n".join(lines)


async def generate_answer(
    question: str,
    retrieved_chunks: list[dict],
    model: Optional[str] = None,
) -> dict:
    """Generate a citation-grounded answer using the LLM."""
    model = model or settings.OPENAI_CHAT_MODEL
    api_key = settings.OPENAI_API_KEY

    context_text = build_context_text(retrieved_chunks)

    if not context_text.strip():
        return {
            "answer": "I could not find enough information in the uploaded documents to answer this.",
            "citations": [],
        }

    user_prompt = USER_PROMPT_TEMPLATE.format(context=context_text, question=question)

    try:
        from openai import AsyncOpenAI

        client = AsyncOpenAI(api_key=api_key)
        response = await client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.1,
        )

        answer = response.choices[0].message.content or ""
        token_usage = {
            "prompt": response.usage.prompt_tokens if response.usage else 0,
            "completion": response.usage.completion_tokens if response.usage else 0,
            "total": response.usage.total_tokens if response.usage else 0,
        }

        citations = extract_citations(answer, retrieved_chunks)

        return {
            "answer": answer,
            "citations": citations,
            "token_usage": token_usage,
        }

    except Exception:
        # Fallback: return a no-context message if LLM call fails
        return {
            "answer": "I could not find enough information in the uploaded documents to answer this.",
            "citations": [],
            "token_usage": {"prompt": 0, "completion": 0, "total": 0},
        }


def extract_citations(answer: str, retrieved_chunks: list[dict]) -> list[dict]:
    """Extract citation references from the answer and map them to source chunks."""
    import re
    citations = []
    seen_citation_ids = set()

    # Find [N] patterns in the answer
    matches = re.findall(r'\[(\d+)\]', answer)
    for match in matches:
        idx = int(match) - 1
        if 0 <= idx < len(retrieved_chunks) and idx not in seen_citation_ids:
            item = retrieved_chunks[idx]
            chunk = item["chunk"]
            citation = {
                "document_id": str(chunk.document_id),
                "document_name": item["document_name"],
                "chunk_id": str(chunk.id),
                "page_number": chunk.page_number,
                "quote": chunk.content[:200] + ("..." if len(chunk.content) > 200 else ""),
                "relevance_score": item.get("combined_score", item.get("vector_score", 0)),
            }
            citations.append(citation)
            seen_citation_ids.add(idx)

    return citations


async def chat_query(
    db,
    question: str,
    document_ids: Optional[list[str]] = None,
    top_k: Optional[int] = None,
    model: Optional[str] = None,
) -> dict:
    """Full RAG query pipeline: retrieve -> generate answer -> attach citations."""
    retrieved = await hybrid_retrieve(db, question, top_k=top_k, document_ids=document_ids)

    generation = await generate_answer(question, retrieved, model=model)

    return {
        "answer": generation["answer"],
        "citations": generation.get("citations", []),
        "retrieved_chunks": [
            {
                "chunk_id": str(item["chunk"].id),
                "document_id": str(item["chunk"].document_id),
                "document_name": item["document_name"],
                "page_number": item["chunk"].page_number,
                "content": item["chunk"].content,
                "vector_score": item.get("vector_score", 0),
                "keyword_score": item.get("keyword_score", 0),
                "combined_score": item.get("combined_score", 0),
            }
            for item in retrieved
        ],
        "token_usage": generation.get("token_usage", {}),
    }
