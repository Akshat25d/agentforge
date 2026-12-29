"""List the Gemini models your key can use for text chat.

Run from the project root:  python scripts/list_gemini_models.py
"""

import sys

import httpx

sys.path.insert(0, "backend")  # lets this script import the `app` package

from app.config import settings  # noqa: E402

if not settings.gemini_api_key:
    sys.exit("GEMINI_API_KEY is empty. Add it to .env first.")

names: list[str] = []
page_token = ""
while True:
    params = {"pageSize": 100}
    if page_token:
        params["pageToken"] = page_token
    response = httpx.get(
        "https://generativelanguage.googleapis.com/v1beta/models",
        headers={"x-goog-api-key": settings.gemini_api_key},
        params=params,
        timeout=30,
    )
    response.raise_for_status()
    data = response.json()
    for model in data.get("models", []):
        if "generateContent" in model.get("supportedGenerationMethods", []):
            names.append(model["name"].removeprefix("models/"))
    page_token = data.get("nextPageToken", "")
    if not page_token:
        break

for name in sorted(names):
    print(name)