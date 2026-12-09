from abc import ABC, abstractmethod
from typing import Optional

from app.core.config import settings


class BaseEmbeddingProvider(ABC):
    """Abstract base for embedding providers (OpenAI, Gemini, etc.)."""

    @abstractmethod
    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a list of text strings."""
        ...

    @abstractmethod
    async def embed_query(self, query: str) -> list[float]:
        """Generate an embedding for a single query string."""
        ...

    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return the embedding dimension."""
        ...


class OpenAIEmbeddingProvider(BaseEmbeddingProvider):
    """OpenAI embedding provider using text-embedding-3-small."""

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        self._api_key = api_key or settings.OPENAI_API_KEY
        self._model = model or settings.OPENAI_EMBEDDING_MODEL

    @property
    def dimension(self) -> int:
        return 1536  # text-embedding-3-small

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        from langchain_openai import OpenAIEmbeddings

        embeddings = OpenAIEmbeddings(
            openai_api_key=self._api_key,
            model=self._model,
        )
        result = embeddings.embed_documents(texts)
        return result

    async def embed_query(self, query: str) -> list[float]:
        from langchain_openai import OpenAIEmbeddings

        embeddings = OpenAIEmbeddings(
            openai_api_key=self._api_key,
            model=self._model,
        )
        result = embeddings.embed_query(query)
        return result


class MockEmbeddingProvider(BaseEmbeddingProvider):
    """Mock embedding provider for testing. Returns deterministic vectors."""

    def __init__(self, dimension: int = 1536):
        self._dimension = dimension

    @property
    def dimension(self) -> int:
        return self._dimension

    async def embed_texts(self, texts: list[str]) -> list[list[float]]:
        import hashlib

        results = []
        for text in texts:
            # Generate a deterministic vector from the text hash
            h = hashlib.sha256(text.encode()).digest()
            vec = []
            for i in range(self._dimension):
                byte_idx = i % len(h)
                vec.append(float(h[byte_idx]) / 256.0)
            results.append(vec)
        return results

    async def embed_query(self, query: str) -> list[float]:
        results = await self.embed_texts([query])
        return results[0]


# Singleton pattern for the embedding provider
_embedding_provider: Optional[BaseEmbeddingProvider] = None


def get_embedding_provider() -> BaseEmbeddingProvider:
    global _embedding_provider
    if _embedding_provider is None:
        api_key = settings.OPENAI_API_KEY
        if api_key:
            _embedding_provider = OpenAIEmbeddingProvider(api_key=api_key)
        else:
            _embedding_provider = MockEmbeddingProvider()
    return _embedding_provider


def set_embedding_provider(provider: BaseEmbeddingProvider):
    global _embedding_provider
    _embedding_provider = provider


def reset_embedding_provider():
    global _embedding_provider
    _embedding_provider = None
