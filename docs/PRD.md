# PRD: AgentForge (working name)

> Product Requirements Document. It says **what** we are building and **why**. How we build it is in `ARCHITECTURE.md`.

**Owner:** Akshat
**Status:** Draft v0.1
**Last updated:** Dec 2026

---

## 1. One-line summary

AgentForge is a web platform where a team can create AI agents, give them documents and tools, run them safely with human approval, and measure how good, fast and costly they are.

## 2. Problem

- Anyone can make an AI demo in an afternoon. Very few demos are safe, tested or measured.
- Teams do not know if their agent is getting better or worse after a change.
- Agents can leak personal data, follow tricked instructions, or take risky actions without anyone checking.

## 3. Goals

1. Let a user create a working agent in under 10 minutes without writing code.
2. Every answer shows its source, or says "I don't know".
3. Risky actions always wait for human approval.
4. Every change to the code runs an automatic quality test.
5. Every run shows time taken, steps taken and cost.
6. The whole project runs on free tiers and is deployed publicly.

## 4. Non-goals (not in version 1)

- No payments or billing.
- No mobile app.
- No custom model training or fine-tuning.
- No enterprise single sign-on.
- No claim of legal compliance with any specific law.

## 5. Users

| User | What they want |
|---|---|
| **Builder** (main user) | Create an agent, upload documents, pick tools, test it |
| **Reviewer** | Approve or reject risky actions the agent wants to take |
| **Viewer** | See the dashboard and results, no editing |

## 6. Demo use case

**Customer support agent** for a made-up electronics company. It answers questions from manuals and policy PDFs, reads scanned receipts, and drafts refund emails that a human approves. The platform itself stays general. The demo is only one example.

## 7. User stories

- As a builder, I can sign up and get a private workspace.
- As a builder, I can upload PDFs, images and web links as knowledge.
- As a builder, I can create an agent from a template and edit its instructions.
- As a builder, I can choose which tools the agent may use.
- As a user, I can chat with the agent and see the sources of every answer.
- As a reviewer, I can approve or reject an action the agent paused on.
- As a builder, I can run a test set and see a quality score.
- As a viewer, I can see accuracy, speed and cost on a dashboard.
- As a builder, I can switch the AI model without changing anything else.

## 8. Features

### MVP (must have)
- Login and private workspaces
- Document upload (PDF, image, URL) and search (RAG with hybrid search and re-ranking)
- Multi-agent workflow: Planner, Researcher, Checker, Writer
- Source citations and "I don't know" behaviour
- Human approval step for risky actions
- Personal-data hiding before text reaches the model
- Automatic evaluation (test set, score)
- Run tracing (steps, time, cost)
- Dashboard
- Docker setup and public deployment

### Version 2 (nice to have)
- Custom MCP tool servers (email, calendar, database)
- Memory that learns from human corrections
- Model comparison page (free API model vs local open model)
- Multiple languages (English, Hindi, Marathi first)

## 9. Success metrics

| Metric | Target |
|---|---|
| Answers backed by a correct source | 85% or more on the test set |
| Answers where the agent correctly says "I don't know" | 90% or more on the out-of-scope questions |
| Prompt-injection test attacks blocked | 90% or more |
| Median response time | Under 8 seconds |
| Cost per 100 questions | Shown on the dashboard |
| Test set runs on every pull request | Yes |
| Public live demo link | Yes |

(Targets are starting points. We replace them with real measured numbers.)

## 10. Constraints

- Budget: zero rupees. Free tiers and open-source tools only.
- One developer, part-time, alongside college and GATE preparation.
- Free AI APIs have limits, so the model must be swappable.
- Free hosting may sleep. The README must say so.

## 11. Risks

| Risk | Plan |
|---|---|
| Free API limits run out | Model adapter, local model fallback, response caching |
| Scope grows too big | Only MVP first. Version 2 only after MVP is live |
| Weak local models give low scores | Report honestly. Make it a model comparison result |
| Time runs short | Build in layers, each layer is demo-ready |

## 12. Definition of done (version 1)

- Live public link with a demo login
- All MVP features working
- Evaluation numbers published in the README
- Architecture diagram and 3-minute demo video
- CI passes and tests exist for core logic
- Clear README with setup steps and known limits
