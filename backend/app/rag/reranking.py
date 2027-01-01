"""Re-ranking: a second model reads the question and each candidate chunk TOGETHER.

Search finds candidates quickly by comparing numbers. A re-ranker (a cross-encoder) is slower
but much better at judging "does this passage really answer this question?", so it is only
used on the few best candidates.
"""

from abc import ABC, abstractmethod
from pathlib import Path

from app.config import ROOT_DIR, Settings
from app.config import settings as default_settings
from app.models.base import LLMError
from app.rag.keyword_search import tokenize

DEFAULT_MODELS = {
    "fastembed": "Xenova/ms-marco-MiniLM-L-6-v2",  # English, about 80 MB
    "fake": "fake-overlap",
}


class Reranker(ABC):
    name: str = "base"

    def __init__(self, model: str) -> None:
        self.model = model

    @abstractmethod
    def rerank(self, query: str, texts: list[str]) -> list[float]:
        """One relevance score per text, in the same order. Higher means more relevant."""


class FakeReranker(Reranker):
    """For tests: the share of the question's words that appear in the text."""

    name = "fake"

    def __init__(self, model: str = "fake-overlap") -> None:
        super().__init__(model)

    def rerank(self, query: str, texts: list[str]) -> list[float]:
        wanted = set(tokenize(query))
        if not wanted:
            return [0.0 for _ in texts]
        return [len(wanted & set(tokenize(text))) / len(wanted) for text in texts]


class FastEmbedReranker(Reranker):
    name = "fastembed"

    def __init__(self, model: str, cache_dir: str | None = None) -> None:
        super().__init__(model)
        self._cache_dir = cache_dir
        self._engine = None

    def _load(self):
        if self._engine is None:
            try:
                from fastembed.rerank.cross_encoder import TextCrossEncoder
            except ImportError as error:
                raise LLMError("fastembed is not installed. Run: pip install fastembed") from error
            try:
                self._engine = TextCrossEncoder(model_name=self.model, cache_dir=self._cache_dir)
            except Exception as error:
                raise LLMError(
                    f"The re-ranking model '{self.model}' could not be loaded. "
                    f"The first use needs an internet download: {error}"
                ) from error
        return self._engine

    def rerank(self, query: str, texts: list[str]) -> list[float]:
        engine = self._load()
        try:
            return [float(score) for score in engine.rerank(query, texts)]
        except Exception as error:
            raise LLMError(f"Re-ranking failed: {error}") from error


def get_reranker(settings: Settings | None = None) -> Reranker | None:
    """None means re-ranking is switched off."""
    s = settings or default_settings
    name = s.reranker_provider.strip().lower()
    if name in ("none", ""):
        return None
    if name not in DEFAULT_MODELS:
        raise LLMError(
            f"Unknown RERANKER_PROVIDER '{s.reranker_provider}'. Use: fastembed, fake or none."
        )
    model = s.reranker_model or DEFAULT_MODELS[name]
    if name == "fake":
        return FakeReranker(model)
    cache = s.embedding_cache_dir or str(Path(ROOT_DIR) / "data" / "models")
    return FastEmbedReranker(model, cache_dir=cache)
