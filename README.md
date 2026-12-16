# Hiring Agent

A resume-screening service that ranks candidates with a transparent scorecard, pauses for a
person whenever a ranking looks risky, and writes interview plans with an LLM that can fail
safely. Built with LangGraph, an MCP tool server and FastAPI. Runs fully offline by default.

[![ci](https://github.com/ahsanKhan-7/hiring-agent/actions/workflows/ci.yml/badge.svg)](https://github.com/ahsanKhan-7/hiring-agent/actions/workflows/ci.yml)

## The problem

Recruiters skim a pile of resumes and keyword filters reward whoever pastes the JD into a
skills list. LLM rankers are worse for this job: the order changes between calls, the reason
is hidden, and text in a resume can steer them. This project ranks with a fixed formula that
shows its working, flags what needs a human, and keeps the human decision in an audit trail.

## Results

Measured on 2026-12-16, 4 vCPU Intel Xeon 2.10GHz, Python 3.13. Commands to reproduce are below.

| What | Result |
|---|---|
| Ranking quality, NDCG@3 on a 24-resume graded set | **1.000** (TF-IDF only 0.761, keyword overlap 0.813) |
| Keyword-stuffed resumes, average rank of 8 | 5.0 (both baselines: 2.0) |
| Scoring 100 resumes, P50 / P95 / P99 | 24.5 / 25.8 / 26.3 ms |
| `POST /v1/screenings`, 8 resumes, one client, P50 / P95 / P99 | 17.1 / 23.0 / 24.9 ms |
| Throughput, one uvicorn worker | about 60 screenings per second |
| Tests | 71 passing, 95% line and branch coverage |

The eval set is small, synthetic and written by the author, so treat the ranking number as a
design check, not proof of real-world accuracy. Details: [`eval/RESULTS.md`](eval/RESULTS.md),
[`bench/RESULTS.md`](bench/RESULTS.md). LLM latency and cost with a real model are not
measured here.

## How it works

```mermaid
flowchart LR
    A[analyze_jd] --> B[rank]
    B --> C[critic]
    C -- no flags --> E[shortlist]
    C -- flags raised --> D{{human_review<br/>interrupt}}
    D -- approve / exclude --> E
    D -- reject --> G[finalize]
    E --> F[interview_plan<br/>LLM + fallback]
    F --> G
```

| Step | What it actually is |
|---|---|
| `analyze_jd`, `rank` | Deterministic tool calls: extract skills, then a weighted scorecard (25% TF-IDF, 55% evidence-weighted skills, 20% experience). In-process or over MCP. |
| `critic` | A **rule-based** reviewer, not an LLM. Flags keyword stuffing, a close call at the shortlist cutoff, and a JD with too few known skills. |
| `human_review` | A real LangGraph `interrupt`. The run is checkpointed and resumes with a person's decision, even after a restart. |
| `interview_plan` | The only LLM step, with timeout, retries and a template fallback, so a plan is never short or empty. |

This is a workflow with specialised steps, not a set of autonomous agents. Why:
[`docs/adr/0001-deterministic-scoring.md`](docs/adr/0001-deterministic-scoring.md).

## Project map

```mermaid
flowchart TB
    subgraph Entry["How you use it"]
        API["api.py<br/>FastAPI service"]
        DEMO["examples/demo.py"]
        MCPS["mcp_server.py<br/>MCP tool server"]
    end
    subgraph Core["hiring_agent/"]
        G["graph.py<br/>LangGraph state machine"]
        TC["tools_client.py<br/>in-process or over MCP"]
        S["scoring.py<br/>skills + weighted scorecard"]
        L["llm.py<br/>interview questions + fallback"]
    end
    DB[("SQLite checkpoints<br/>pause and resume")]
    API --> G
    DEMO --> G
    G --> TC --> S
    MCPS --> S
    G --> L
    G <--> DB
    T["tests/"] -.-> Core
    CI["GitHub Actions CI"] -.-> T
```

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
python examples/demo.py                                   # one screening, no server
uvicorn hiring_agent.api:app_factory --factory --port 8000
```

```bash
curl -s localhost:8000/v1/screenings -H 'content-type: application/json' -d '{
  "jd_text": "Backend developer: python, fastapi, postgresql, docker, git",
  "resumes": [{"name": "c1", "text": "Experience\n2020 - 2024 Backend Engineer\npython fastapi postgresql docker git"}],
  "top_k": 1}'
```

With Docker (non-root image with a health check):

```bash
docker build -t hiring-agent .
docker run -p 8000:8000 -e API_KEY=change-me -v hiring-data:/data hiring-agent
```

## API

All routes are under `/v1`; the unprefixed paths still work for older clients.

| Endpoint | Purpose |
|---|---|
| `POST /v1/screenings` | Run a screening. Returns `completed`, or `awaiting_review` with the critic's flags. Send `Idempotency-Key` to make retries safe. |
| `GET /v1/screenings/{id}` | State, ranking with per-signal breakdown, shortlist, interview plans, trace. |
| `POST /v1/screenings/{id}/review` | Resume a paused run: `{"approve": true, "exclude": ["c2"], "note": "...", "reviewer": "sam"}`. `409` if not waiting. |
| `DELETE /v1/screenings/{id}` | Erase the run's checkpoints. `204`. |
| `GET /health` | Liveness. |
| `GET /ready` | Readiness: the checkpoint store answers. `503` otherwise. |
| `GET /metrics` | Prometheus metrics (needs the API key): requests, latency, LLM calls, tokens, cost. |

Every response carries `X-Request-ID`. Errors: `401` bad key, `411` chunked body, `413` body
too large, `422` validation, `429` rate limited with `Retry-After`.

## Configuration

Copy [`.env.example`](.env.example). Everything is optional.

| Variable | Default | Meaning |
|---|---|---|
| `API_KEY` | empty | Required `X-API-Key`. Empty disables auth, for local use only. |
| `CHECKPOINT_DB` | `checkpoints.db` | SQLite file for paused and finished runs |
| `MCP_SERVER_URL` | empty | Call a remote MCP tool server instead of in-process tools |
| `GEMINI_API_KEY`, `GEMINI_MODEL` | empty, `gemini-2.5-flash` | Real LLM for interview plans (`pip install -e ".[llm]"`) |
| `LLM_TIMEOUT_S`, `LLM_MAX_RETRIES` | 20, 2 | LLM call limits |
| `LLM_PRICE_IN_PER_1K`, `LLM_PRICE_OUT_PER_1K` | 0 | Prices used only for the cost metric |
| `RATE_LIMIT_PER_MINUTE` | 60 | Per client, on screening routes |
| `MAX_BODY_BYTES` | 2000000 | Request body cap |
| `LOG_LEVEL` | INFO | JSON logs to stdout |

## MCP server

`hiring_agent/mcp_server.py` exposes `extract_skills` and `score_resumes` (MCP 2.x
`MCPServer`). Use it from any MCP client; [`examples/mcp_client_config.json`](examples/mcp_client_config.json)
is a ready stdio config. A test asserts results are identical in-process and over MCP.
Inputs are capped at 50 resumes of 20,000 characters.

## Evaluation, tests and benchmarks

```bash
pytest -q --cov                 # 71 tests, no network, no keys, fails under 85% coverage
python eval/run_eval.py         # NDCG@3, Precision@3, MRR against two baselines
python bench/run_bench.py       # scorer and HTTP latency, prints your hardware
ruff check . && mypy            # lint and types
```

The tests cover scoring and blind mode, each critic rule, every graph path (clean, pause,
approve, reject, exclude), garbage input, broken and junk LLM output, retries and timeouts,
prompt injection through the JD, the MCP server, every API route and error code, idempotency,
erasure, restart-safe resume with the real SQLite saver, and counterfactual fairness (names,
contact details and pronouns do not change a score).

CI runs all of this on Python 3.11 to 3.13, plus `pip-audit`, a full-history gitleaks scan
and a Docker build that must become healthy as a non-root user.

## Security and responsible use

Summary in [`SECURITY.md`](SECURITY.md), full analysis in
[`docs/threat-model.md`](docs/threat-model.md), and the scorer's limits in
[`docs/scoring-card.md`](docs/scoring-card.md). In short: the LLM never ranks and never sees
resume text, inputs are capped, logs carry no resume content, and runs can be erased.

Hiring tools are regulated in some places (for example NYC Local Law 144 and the EU AI Act).
This tool is built to help a person prioritise, never to auto-reject. Audit outcomes on your
own data before real use.

## Limitations

- Keyword and TF-IDF scoring with a 90-skill vocabulary; no embeddings, so synonyms outside
  the alias list are missed.
- Not validated on real hiring outcomes; the eval set is synthetic.
- One shared API key, no per-user roles. Rate limit is per process.
- SQLite allows one writer, so one worker; resume text is stored unencrypted until deleted.
- The Gemini path is not exercised in CI because it needs a key.

## Roadmap

1. A held-out labelled set written by someone else, with inter-rater agreement.
2. A hybrid scorer with embeddings, kept only if it beats the current one on that set.
3. Per-user authentication and roles; Postgres checkpoints for more than one replica.
4. Automatic retention and encryption at rest.

## More

- [`INTERVIEW_GUIDE.md`](INTERVIEW_GUIDE.md): 20 design questions with answers.
- [`docs/adr/`](docs/adr): architecture decisions.
- [`CHANGELOG.md`](CHANGELOG.md), [`CONTRIBUTING.md`](CONTRIBUTING.md).
