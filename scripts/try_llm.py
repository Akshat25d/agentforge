"""Send one prompt to the model chosen in .env.

Run from the project root:  python scripts/try_llm.py "Explain RAG in two sentences"
"""

import sys

sys.path.insert(0, "backend")  # lets this script import the `app` package

from app.models.base import LLMError  # noqa: E402
from app.models.factory import get_provider  # noqa: E402

prompt = " ".join(sys.argv[1:]) or "Say hello in one short sentence."

try:
    provider = get_provider()
    result = provider.generate(prompt, system="You are a helpful assistant. Be brief.")
except LLMError as error:
    print(f"FAILED: {error}")
    sys.exit(1)

print(f"[{result.provider} / {result.model}]  {result.latency_ms} ms")
print(f"tokens in/out: {result.input_tokens}/{result.output_tokens}")
print()
print(result.text)
