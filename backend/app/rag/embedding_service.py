"""Configurable embedding providers with a stable 1536-dimensional storage contract."""
from abc import ABC, abstractmethod
import hashlib
import math
from typing import Optional

from app.core.config import settings
from app.rag.provider_client import ProviderError, gemini_request, require_key

VECTOR_DIMENSION = 1536
OPENAI_MODELS = {"text-embedding-3-small", "text-embedding-3-large"}
GEMINI_MODELS = {"gemini-embedding-2", "gemini-embedding-001"}


def validated_vectors(vectors, count: int, dimension: int) -> list[list[float]]:
    if len(vectors) != count:
        raise ProviderError("Embedding response count does not match input count.")
    for vector in vectors:
        if len(vector) != dimension or not all(isinstance(x, (int, float)) and math.isfinite(x) for x in vector):
            raise ProviderError("Embedding response contains an invalid vector.")
        if not any(vector):
            raise ProviderError("Embedding response contains a zero vector.")
    return vectors


class BaseEmbeddingProvider(ABC):
    @abstractmethod
    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        ...

    @abstractmethod
    async def embed_query(self, query: str) -> list[float]:
        ...

    @property
    @abstractmethod
    def dimension(self) -> int:
        ...

    @property
    def space_id(self) -> str:
        return f"{type(self).__name__}:{self.dimension}"

    async def embed_similarity(self, texts: list[str]) -> list[list[float]]:
        return await self.embed_texts(texts)


class OpenAIEmbeddingProvider(BaseEmbeddingProvider):
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self._api_key = require_key(api_key if api_key is not None else settings.OPENAI_API_KEY, "OPENAI_API_KEY")
        self._model = model or settings.OPENAI_EMBEDDING_MODEL
        if self._model not in OPENAI_MODELS:
            raise ProviderError("Unsupported OpenAI embedding model; choose text-embedding-3-small or text-embedding-3-large.")

    @property
    def dimension(self):
        return VECTOR_DIMENSION

    @property
    def space_id(self):
        return f"openai:{self._model}:{self.dimension}:v1"

    async def embed_texts(self, texts):
        from openai import AsyncOpenAI

        results = []
        try:
            async with AsyncOpenAI(api_key=self._api_key, timeout=90.0) as client:
                for i in range(0, len(texts), 64):
                    batch = texts[i:i + 64]
                    response = await client.embeddings.create(
                        model=self._model, input=batch, dimensions=self.dimension,
                    )
                    items = sorted(response.data, key=lambda item: item.index)
                    if [item.index for item in items] != list(range(len(batch))):
                        raise ProviderError("OpenAI returned invalid embedding indices.")
                    results.extend(validated_vectors([item.embedding for item in items], len(batch), self.dimension))
        except ProviderError:
            raise
        except Exception:
            raise ProviderError("OpenAI embedding request failed. Check key, model and quota.") from None
        return results

    async def embed_query(self, query):
        return (await self.embed_texts([query]))[0]


class GeminiEmbeddingProvider(BaseEmbeddingProvider):
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self._api_key = require_key(api_key if api_key is not None else settings.GEMINI_API_KEY, "GEMINI_API_KEY")
        self._model = model or settings.GEMINI_EMBEDDING_MODEL
        if self._model not in GEMINI_MODELS:
            raise ProviderError("Unsupported Gemini embedding model; choose gemini-embedding-2 or gemini-embedding-001.")

    @property
    def dimension(self):
        return VECTOR_DIMENSION

    @property
    def space_id(self):
        return f"gemini:{self._model}:{self.dimension}:retrieval-v1"

    def _request(self, text, purpose):
        request = {"model": f"models/{self._model}", "outputDimensionality": self.dimension}
        if self._model == "gemini-embedding-001":
            request["taskType"] = {"document": "RETRIEVAL_DOCUMENT", "query": "RETRIEVAL_QUERY", "similarity": "SEMANTIC_SIMILARITY"}[purpose]
        else:
            prefixes = {"document": "title: none | text: ", "query": "task: search result | query: ", "similarity": "task: sentence similarity | query: "}
            text = prefixes[purpose] + text
        request["content"] = {"parts": [{"text": text}]}
        return request

    async def _embed(self, texts, purpose):
        results = []
        for i in range(0, len(texts), 32):
            batch = texts[i:i + 32]
            response = await gemini_request(self._api_key, self._model, "batchEmbedContents",
                {"requests": [self._request(text, purpose) for text in batch]})
            try:
                vectors = [item["values"] for item in response["embeddings"]]
                validated_vectors(vectors, len(batch), self.dimension)
            except (KeyError, TypeError, ValueError):
                raise ProviderError("Gemini returned malformed embeddings.") from None
            # Normalize consistently, including reduced-dimension Embedding 001.
            for vector in vectors:
                norm = math.sqrt(sum(value * value for value in vector))
                results.append([value / norm for value in vector])
        return results

    async def embed_texts(self, texts):
        return await self._embed(texts, "document")

    async def embed_query(self, query):
        return (await self._embed([query], "query"))[0]

    async def embed_similarity(self, texts):
        return await self._embed(texts, "similarity")


class MockEmbeddingProvider(BaseEmbeddingProvider):
    """Deterministic test vectors. Not semantically meaningful."""
    def __init__(self, dimension: int = VECTOR_DIMENSION):
        self._dimension = dimension

    @property
    def dimension(self):
        return self._dimension

    @property
    def space_id(self):
        return f"mock:sha256:{self.dimension}:v1"

    async def embed_texts(self, texts):
        results = []
        for text in texts:
            digest = hashlib.sha256(text.encode()).digest()
            results.append([float(digest[i % len(digest)]) / 256.0 for i in range(self._dimension)])
        return results

    async def embed_query(self, query):
        return (await self.embed_texts([query]))[0]


_embedding_provider: Optional[BaseEmbeddingProvider] = None


def get_embedding_provider() -> BaseEmbeddingProvider:
    global _embedding_provider
    if _embedding_provider is None:
        if settings.EMBEDDING_PROVIDER == "openai":
            _embedding_provider = OpenAIEmbeddingProvider()
        elif settings.EMBEDDING_PROVIDER == "gemini":
            _embedding_provider = GeminiEmbeddingProvider()
        elif settings.EMBEDDING_PROVIDER == "mock":
            _embedding_provider = MockEmbeddingProvider()
        else:
            raise ProviderError("Unsupported embedding provider.")
    return _embedding_provider


def set_embedding_provider(provider: BaseEmbeddingProvider):
    global _embedding_provider
    _embedding_provider = provider


def reset_embedding_provider():
    global _embedding_provider
    _embedding_provider = None
