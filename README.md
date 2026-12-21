# AgentForge

![CI](https://github.com/YOUR_USERNAME/agentforge/actions/workflows/ci.yml/badge.svg)

A platform to create AI agents, run them safely with human approval,
and measure their quality, speed and cost.

> Work in progress. See `docs/PRD.md` and `docs/ARCHITECTURE.md`.

## Quick start (backend)

```bash
cd backend
python -m venv ../.venv
# Windows: ..\.venv\Scripts\activate     Mac/Linux: source ../.venv/bin/activate
pip install -r requirements-dev.txt
cp ../.env.example ../.env
uvicorn app.main:app --reload
```

Open http://127.0.0.1:8000/health and http://127.0.0.1:8000/docs
