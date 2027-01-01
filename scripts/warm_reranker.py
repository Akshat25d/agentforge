"""Download the re-ranking model (first time only) and check that it works.

Run from the project root:  python scripts/warm_reranker.py
"""

import sys

sys.path.insert(0, "backend")  # lets this script import the `app` package

from app.models.base import LLMError  # noqa: E402
from app.rag.reranking import get_reranker  # noqa: E402

reranker = get_reranker()
if reranker is None:
    sys.exit("RERANKER_PROVIDER is 'none', so there is nothing to download.")

question = "How do I reset the router to factory settings?"
passages = [
    "The warranty lasts 24 months from the date of purchase.",
    "Press and hold the Reset button for 10 seconds to restore the default settings.",
    "Banana bread needs ripe bananas, flour and sugar.",
    "The router has four Gigabit LAN ports and one USB port.",
]

print(f"provider={reranker.name} model={reranker.model}")
print("loading the model (the first run downloads it, please wait)...")
try:
    scores = reranker.rerank(question, passages)
except LLMError as error:
    sys.exit(f"FAILED: {error}")

print()
print(f"Question: {question}")
for score, passage in sorted(zip(scores, passages, strict=True), reverse=True):
    print(f"  {score:8.3f}  {passage}")
print()
print("A good re-ranker puts the Reset button passage first. The numbers are not percentages.")
