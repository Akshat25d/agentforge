# AgentForge

![CI](https://github.com/Akshat25d/agentforge/actions/workflows/ci.yml/badge.svg)

A platform to create AI agents, give them documents and tools, run them safely with human approval, and measure their quality, speed and cost.

> **Status: work in progress (week 1 of about 18).** The foundation is in place. Document search, agents, safety checks and the dashboard come next. See [`ROADMAP.md`](ROADMAP.md).

## What works today

- **Model adapter:** one interface for Groq, Gemini and Ollama (local), plus a fake model for tests. Switch the main model with one line in `.env`.
- **Reliability:** automatic retries for temporary errors (rate limits, timeouts, server errors) and automatic fallback to a backup provider.
- **API (FastAPI):**
  - `GET /health` checks that the service is alive.
  - `POST /llm/ping` sends one short prompt through the model chain. It is switched off when `APP_ENV=production`.
- **Observability basics:** every request gets an ID (`X-Request-ID`) that appears in all its log lines. API keys are removed from logs. Logs can be printed as JSON.
- **Safe errors:** every failure returns the same JSON shape with a request ID, and never exposes provider details or secrets.
- **Local services:** Postgres, Qdrant and Redis start with one Docker command.
- **Quality checks:** lint and tests run automatically on every pull request (GitHub Actions).

## Quick start (Windows PowerShell)

Requirements: Python 3.12, Git, Docker Desktop (for the databases).

```powershell
git clone https://github.com/Akshat25d/agentforge.git
cd agentforge
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r backend/requirements-dev.txt
copy .env.example .env
```

On macOS or Linux, use `python3.12 -m venv .venv`, `source .venv/bin/activate` and `cp .env.example .env`.

Open `.env` and fill in at least one model provider:

| Setting | Meaning |
|---|---|
| `LLM_PROVIDER` | Main model: `groq`, `gemini`, `ollama` or `fake` |
| `LLM_FALLBACK_PROVIDERS` | Backups tried in order, for example `gemini,ollama` |
| `GROQ_API_KEY`, `GROQ_MODEL` | Groq key and a model name from its console |
| `GEMINI_API_KEY`, `GEMINI_MODEL` | Gemini key and a model name from Google AI Studio |
| `OLLAMA_MODEL` | A model you pulled with `ollama pull` |

Never commit `.env`. It is ignored by Git.

### Start the databases

```powershell
docker compose up -d
python scripts/check_services.py
```

Postgres is exposed on host port **5433** (not 5432), so it does not clash with a Postgres installed on your computer.

### Run the API

```powershell
cd backend
uvicorn app.main:app --reload
```

- Health check: http://127.0.0.1:8000/health
- Interactive docs: http://127.0.0.1:8000/docs
- Try the model chain from a second terminal:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/llm/ping -ContentType "application/json" -Body '{"prompt":"Say hello in one short sentence."}'
```

### Run the checks

```powershell
ruff check .
pytest -q
```

The tests need no internet, no API keys and no Docker.

## Project layout

```
backend/app/
  api/          routes only (no business logic)
  agents/       agent workflows (coming)
  rag/          document ingestion and search (coming)
  models/       model adapter: providers, retry, fallback
  guards/       safety checks (coming)
  tools/        tools agents can use (coming)
  config.py     settings from .env
  errors.py     one safe error format for the whole API
  logging_config.py, middleware.py, request_context.py
backend/tests/  automated tests
evals/          quality test sets (coming)
mcp_servers/    MCP tool servers (coming)
scripts/        small helper scripts
docs/           PRD.md and ARCHITECTURE.md
```

## Design rules

1. Every model call goes through the adapter, so providers can be swapped without touching other code.
2. Temporary failures are retried. Permanent ones fail fast. A backup provider takes over when the main one is down.
3. Callers get short, safe error messages. Full details stay in the logs, linked by request ID.
4. Logs never contain API keys, prompts or documents.
5. Everything runs on free tiers.

## Documentation

- [`docs/PRD.md`](docs/PRD.md): what we build and why
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md): how it is built
- [`ROADMAP.md`](ROADMAP.md): plan and progress log

## Known limits

- Free API tiers have rate limits that can change.
- Local open models are weaker than hosted ones. Evaluation results will show this honestly later.
- Free hosting may sleep when unused (applies once deployed).
