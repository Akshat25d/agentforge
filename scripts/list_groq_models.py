"""List the model names your Groq key can use.

Run from the project root:  python scripts/list_groq_models.py
"""

import sys

import httpx

sys.path.insert(0, "backend")  # lets this script import the `app` package

from app.config import settings  # noqa: E402

if not settings.groq_api_key:
    sys.exit("GROQ_API_KEY is empty. Add it to .env first.")

response = httpx.get(
    "https://api.groq.com/openai/v1/models",
    headers={"Authorization": f"Bearer {settings.groq_api_key}"},
    timeout=30,
)
response.raise_for_status()

for model_id in sorted(model["id"] for model in response.json()["data"]):
    print(model_id)