# ARCHITECTURE: AgentForge

> This document says **how** the system is built. For **what** and **why**, see `PRD.md`.

---

## 1. Big picture

```
                    ┌───────────────┐
                    │   Frontend    │  Next.js / React
                    │ (chat, admin, │
                    │  dashboard)   │
                    └──────┬────────┘
                           │ HTTPS (REST + streaming)
                    ┌──────▼────────┐
                    │  API Gateway  │  FastAPI
                    │ auth, limits  │
                    └──────┬────────┘
          ┌────────────────┼──────────────────┐
          │                │                  │
   ┌──────▼──────┐  ┌──────▼───────┐   ┌──────▼───────┐
   │ Agent Engine│  │ Ingestion    │   │ Eval Runner  │
   │ (LangGraph) │  │ Worker       │   │ (test sets)  │
   └──────┬──────┘  └──────┬───────┘   └──────┬───────┘
          │                │                  │
   ┌──────▼─────────────────▼──────────────────▼───────┐
   │ Postgres  │  Vector DB (Qdrant)  │  Redis (queue,  │
   │ (users,   │  (document chunks)   │  cache)         │
   │ runs)     │                      │                 │
   └───────────────────────────────────────────────────┘
          │
   ┌──────▼──────────┐      ┌──────────────────┐
   │ Model Adapter   │─────▶│ LLM providers    │ (free API or Ollama)
   └─────────────────┘      └──────────────────┘
          │
   ┌──────▼──────────┐
   │ MCP Tool Servers│  (email draft, order lookup, files)
   └─────────────────┘

   Tracing and metrics from every part go to Langfuse and Grafana.
```

## 2. Components

| Component | Job |
|---|---|
| **Frontend** | Login, upload, agent builder, chat, approval inbox, dashboard |
| **API (FastAPI)** | Auth, workspaces, endpoints, rate limits, streaming answers |
| **Agent Engine** | Runs the LangGraph workflow for each question |
| **Ingestion Worker** | Reads files, cleans text, hides personal data, splits into chunks, creates embeddings |
| **Eval Runner** | Runs a test set against an agent and stores scores |
| **Model Adapter** | One interface for every model, so models can be swapped by config |
| **MCP Servers** | Safe, separate tools that agents may call |
| **Observability** | Traces, logs, cost and latency metrics |

## 3. How one question flows

1. User sends a question.
2. **Input guard:** hide personal data, check for prompt-injection patterns.
3. **Planner:** decides if documents, tools, or both are needed.
4. **Researcher:** hybrid search (keyword + vector), then re-rank. May call MCP tools.
5. **Checker:** is the draft answer supported by the retrieved sources? If not, retry (max 2) or answer "I don't know".
6. **Writer:** final answer with citations (document and page).
7. **Action gate:** if the answer includes a risky action, save it as "pending" and wait for human approval.
8. **Output guard:** final scan for personal data or policy breaks.
9. Everything is traced: steps, time, tokens, cost.

## 4. Data model (main tables)

| Table | Important fields |
|---|---|
| `users` | id, email, password_hash, role |
| `workspaces` | id, name, owner_id |
| `documents` | id, workspace_id, filename, type, status |
| `chunks` | id, document_id, text, page, vector_id |
| `agents` | id, workspace_id, name, instructions, tools_allowed, model |
| `runs` | id, agent_id, question, answer, status, latency_ms, cost |
| `run_steps` | id, run_id, step_name, input, output, duration_ms |
| `approvals` | id, run_id, action, status, reviewed_by |
| `eval_sets` | id, agent_id, name |
| `eval_cases` | id, eval_set_id, question, expected_source, should_refuse |
| `eval_results` | id, eval_set_id, score, details, created_at |
| `audit_log` | id, user_id, action, time |

Every table that holds user data has a `workspace_id`. Every query filters by it.

## 5. Main API endpoints

```
POST /auth/signup        POST /auth/login
POST /documents          GET  /documents
POST /agents             PUT  /agents/{id}
POST /agents/{id}/run    (streams the answer)
GET  /runs/{id}          (steps, cost, sources)
GET  /approvals          POST /approvals/{id}/decision
POST /evals/{id}/run     GET  /evals/{id}/results
DELETE /workspace/data   (delete all my data)
GET  /health
```

## 6. Tech stack (all free-tier friendly)

| Layer | Choice |
|---|---|
| Frontend | Next.js + Tailwind, hosted on Vercel |
| Backend | FastAPI (Python), Docker |
| Agents | LangGraph (CrewAI as an optional second workflow) |
| Tools | MCP servers (Python SDK) |
| Vector DB | Qdrant |
| Database | Postgres (Supabase or Neon free tier) |
| Queue and cache | Redis (Upstash free tier) |
| Embeddings | Open model via sentence-transformers |
| LLM | Groq or Gemini free API, plus Ollama locally |
| OCR and vision | Multimodal model, Tesseract as fallback |
| Tracing | Langfuse |
| Metrics | Grafana Cloud free tier |
| CI/CD | GitHub Actions |
| Hosting | Hugging Face Spaces or Render, or an Always Free cloud VM |

## 7. Security and privacy design

- Passwords hashed. Login with JWT. Short-lived tokens.
- Workspace isolation on every query.
- Personal data hidden before any text reaches a model.
- Agents can use only the tools ticked for them. Tools run with the minimum rights.
- Text from documents and the web is treated as untrusted. It can never change an agent's rules.
- Risky actions need human approval. Every approval is saved in the audit log.
- Users can delete their data.
- Secrets live in environment variables only, never in Git.

## 8. Reliability design

- Timeouts and retries with back-off on every model call.
- Fallback model if the main provider fails or hits its limit.
- Cache for repeated questions and embeddings.
- Background queue for slow work (file ingestion, evaluation).
- `/health` endpoint and container health checks.

## 9. Evaluation design

- Each agent has a test set: normal questions, out-of-scope questions, and attack questions.
- Metrics: source accuracy, correct refusals, attack block rate, latency, cost.
- CI runs a small test set on every pull request. The build fails if the score drops below the set threshold.
- A larger set runs nightly and results go on the dashboard.

## 10. Deployment

| Environment | Purpose |
|---|---|
| Local | `docker compose up` runs the full stack with a local model |
| Staging | Auto-deploys from the `develop` branch |
| Production | Deploys from `main` after CI passes |

## 11. Key decisions (short log)

| Decision | Reason |
|---|---|
| Model adapter layer | Avoid lock-in, survive free-tier limit changes |
| LangGraph for the main workflow | Clear state, retries and human-in-the-loop support |
| Qdrant | Free, fast, easy to run in Docker, supports hybrid search |
| Separate MCP servers | Tools stay isolated, reusable by other agents |
| Checker agent | Reduces made-up answers |
| Evaluation in CI | Quality is proven, not claimed |

*Add new decisions here as they are made.*
