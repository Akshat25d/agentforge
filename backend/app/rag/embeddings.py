"""Embedding models: turn text into lists of numbers where similar meaning means similar numbers.

Same idea as the chat model adapter: the rest of the app only sees `EmbeddingProvider`.
- fastembed: small models that run on your own computer (free, no key, downloads once)
- ollama:    embedding models served by your local Ollama
- fake:      a simple word-hashing stand-in for tests (no download, no network)
"""

import hashlib
import math
import re
from abc import ABC, abstractmethod
from pathlib import Path

import httpx

from app.config import ROOT_DIR, Settings
from app.config import settings as default_settings
from app.models.base import LLMError, post_json

DEFAULT_MODELS = {
    "fastembed": "BAAI/bge-small-en-v1.5",  # 384 numbers per text, about 67 MB
    "ollama": "nomic-embed-text",
    "fake": "fake-hash-256",
}


class EmbeddingProvider(ABC):
    name: str = "base"

    def __init__(self, model: str) -> None:
        self.model = model

    @property
    @abstractmethod
    def dimension(self) -> int:
        """How many numbers each embedding has."""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed pieces of text that will be searched."""

    def embed_query(self, text: str) -> list[float]:
        """Embed a search question. Some models treat questions differently from passages."""
        return self.embed_documents([text])[0]


# ---------------------------------------------------------------- fake (tests)


class FakeEmbeddingProvider(EmbeddingProvider):
    """Hashes words into a fixed-size vector. Texts that share words end up close together."""

    name = "fake"

    def __init__(self, model: str = "fake-hash-256", dimension: int = 256) -> None:
        super().__init__(model)
        self._dimension = dimension
        self.calls = 0

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        return [self._embed(text) for text in texts]

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self._dimension
        for word in re.findall(r"[a-z0-9]+", text.lower()):
            digest = hashlib.md5(word.encode()).digest()
            slot = int.from_bytes(digest[:4], "big") % self._dimension
            vector[slot] += 1.0 if digest[4] % 2 == 0 else -1.0
        length = math.sqrt(sum(value * value for value in vector))
        return [value / length for value in vector] if length else vector


# ---------------------------------------------------------------- fastembed (local)


class FastEmbedProvider(EmbeddingProvider):
    name = "fastembed"

    def __init__(self, model: str, batch_size: int = 32, cache_dir: str | None = None) -> None:
        super().__init__(model)
        self._batch_size = batch_size
        self._cache_dir = cache_dir
        self._engine = None

    @staticmethod
    def _library():
        try:
            from fastembed import TextEmbedding
        except ImportError as error:
            raise LLMError("fastembed is not installed. Run: pip install fastembed") from error
        return TextEmbedding

    @property
    def dimension(self) -> int:
        for entry in self._library().list_supported_models():
            if entry["model"] == self.model:
                return int(entry["dim"])
        raise LLMError(
            f"fastembed does not support the model '{self.model}'. "
            f"Try {DEFAULT_MODELS['fastembed']}."
        )

    def _load(self):
        if self._engine is None:
            library = self._library()
            try:
                self._engine = library(model_name=self.model, cache_dir=self._cache_dir)
            except Exception as error:
                raise LLMError(
                    f"The embedding model '{self.model}' could not be loaded. "
                    f"The first use needs an internet download: {error}"
                ) from error
        return self._engine

    def _run(self, method_name: str, texts: list[str]) -> list[list[float]]:
        engine = self._load()
        try:
            method = getattr(engine, method_name)
            return [[float(x) for x in vector] for vector in method(texts)]
        except LLMError:
            raise
        except Exception as error:
            raise LLMError(f"Embedding failed: {error}") from error

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            vectors.extend(self._run("passage_embed", texts[start : start + self._batch_size]))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._run("query_embed", [text])[0]


# ---------------------------------------------------------------- Ollama (local server)


class OllamaEmbeddingProvider(EmbeddingProvider):
    name = "ollama"

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        batch_size: int = 32,
        timeout: float = 120.0,
        client: httpx.Client | None = None,
    ) -> None:
        super().__init__(model)
        self._url = base_url.rstrip("/") + "/api/embed"
        self._batch_size = batch_size
        self._client = client or httpx.Client(timeout=timeout)
        self._dimension: int | None = None

    @property
    def dimension(self) -> int:
        if self._dimension is None:  # found out by embedding one short text
            self._dimension = len(self._embed(["dimension probe"], "")[0])
        return self._dimension

    def _prefix(self, kind: str) -> str:
        # nomic models are trained with these markers in front of the text.
        if self.model.startswith("nomic-embed-text"):
            return "search_query: " if kind == "query" else "search_document: "
        return ""

    def _embed(self, texts: list[str], prefix: str) -> list[list[float]]:
        payload = {"model": self.model, "input": [prefix + text for text in texts]}
        data = post_json(self._client, self._url, payload)
        try:
            vectors = data["embeddings"]
        except (KeyError, TypeError) as error:
            raise LLMError(f"Unexpected Ollama embedding reply: {str(data)[:200]}") from error
        if len(vectors) != len(texts):
            raise LLMError("Ollama returned a different number of embeddings than texts sent.")
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self._batch_size):
            batch = texts[start : start + self._batch_size]
            vectors.extend(self._embed(batch, self._prefix("document")))
        return vectors

    def embed_query(self, text: str) -> list[float]:
        return self._embed([text], self._prefix("query"))[0]


# ---------------------------------------------------------------- factory


def get_embedding_provider(settings: Settings | None = None) -> EmbeddingProvider:
    s = settings or default_settings
    name = s.embedding_provider.strip().lower()
    if name not in DEFAULT_MODELS:
        raise LLMError(
            f"Unknown EMBEDDING_PROVIDER '{s.embedding_provider}'. Use: fastembed, ollama or fake."
        )
    model = s.embedding_model or DEFAULT_MODELS[name]

    if name == "fake":
        return FakeEmbeddingProvider(model)
    if name == "ollama":
        return OllamaEmbeddingProvider(
            model, base_url=s.ollama_base_url, batch_size=s.embedding_batch_size
        )
    cache = s.embedding_cache_dir or str(Path(ROOT_DIR) / "data" / "models")
    return FastEmbedProvider(model, batch_size=s.embedding_batch_size, cache_dir=cache)
