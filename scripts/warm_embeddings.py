"""Download the embedding model (first time only) and check that it works.

Run from the project root:  python scripts/warm_embeddings.py
"""

import math
import sys

sys.path.insert(0, "backend")  # lets this script import the `app` package

from app.models.base import LLMError  # noqa: E402
from app.rag.embeddings import get_embedding_provider  # noqa: E402


def cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    return dot / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)))


try:
    provider = get_embedding_provider()
    print(f"provider={provider.name} model={provider.model}")
    print("loading the model (the first run downloads it, please wait)...")
    texts = [
        "How do I reset the router to factory settings?",
        "Press and hold the Reset button for 10 seconds to restore the default settings.",
        "The warranty lasts 24 months from the date of purchase.",
        "Banana bread needs ripe bananas, flour and sugar.",
    ]
    vectors = provider.embed_documents(texts)
except LLMError as error:
    print(f"FAILED: {error}")
    sys.exit(1)

question = provider.embed_query(texts[0])
print(f"numbers per embedding: {len(vectors[0])} (expected {provider.dimension})")
print()
print("How close is each text to the question 'How do I reset the router to factory settings?'")
for text, vector in zip(texts[1:], vectors[1:], strict=True):
    print(f"  {cosine(question, vector):.3f}  {text}")
print()
print("A good model gives the reset instructions the highest number and banana bread the lowest.")
