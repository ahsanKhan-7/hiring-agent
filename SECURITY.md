# Security policy

## Reporting a vulnerability

Please do not open a public issue for a security problem. Use GitHub's private
vulnerability reporting on this repository (Security tab, "Report a vulnerability").
I aim to reply within 7 days. Include the version or commit, the steps to reproduce,
and what an attacker could do.

## Supported versions

Only the latest commit on `main` gets fixes. This is a portfolio project, not a product
with release branches.

## What the service does to protect itself

| Area | Control | Where |
|---|---|---|
| Authentication | Shared `X-API-Key`, compared in constant time; `/metrics` is protected too | `api.py` |
| Abuse | Per-client sliding-window rate limit on screening routes, `429` with `Retry-After` | `ratelimit.py` |
| Input size | Body cap (`MAX_BODY_BYTES`, `413`), chunked uploads refused (`411`), max 50 resumes of 20,000 characters, JD capped | `api.py`, `mcp_server.py` |
| Prompt injection | JD text is flattened to one line, delimiter characters removed, wrapped as data; candidate labels sanitised; LLM output lines over 300 characters dropped; the LLM only writes interview questions and never changes a ranking | `llm.py` |
| Runaway graphs | LangGraph recursion limit 25; LLM calls have a timeout and bounded retries | `api.py`, `llm.py` |
| Personal data | Blind mode strips name line, email, phone and URLs before scoring; `DELETE /v1/screenings/{id}` erases a run's checkpoints | `scoring.py`, `api.py` |
| Logs | JSON logs carry route templates, status and timing, never resume or JD text | `observability.py` |
| Container | Multi-stage image, runs as uid 10001, no build tools in the final stage, health check | `Dockerfile` |
| Supply chain | `pip-audit` and a full-history `gitleaks` scan in CI, Dependabot for pip, Actions and Docker | `.github/` |

## Known gaps

- One shared API key, no per-user identity or roles. Put the service behind a gateway with
  real authentication before it holds anyone's data.
- The rate limiter is in memory and per process (see `docs/adr/0003-in-memory-rate-limit.md`).
- Resume text is stored in the SQLite checkpoint file unencrypted. Use disk encryption and
  delete runs you no longer need.
- See `docs/threat-model.md` for the full list.
