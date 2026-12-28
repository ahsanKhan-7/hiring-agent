# Changelog

Format based on Keep a Changelog. Versions follow semantic versioning.

## [0.2.0] - unreleased

### Added
- Versioned API under `/v1` (unprefixed routes kept for compatibility).
- `DELETE /v1/screenings/{id}` erases a run's checkpoints.
- `Idempotency-Key` header on `POST /screenings` returns the existing run on retry.
- `reviewer` and a UTC timestamp recorded with every human review decision.
- `/ready` (checks the checkpoint store) and `/metrics` (Prometheus text format, key protected).
- Request ids (`X-Request-ID`), JSON logs, per-client rate limit, body size cap.
- LLM timeout, bounded retries with jittered backoff, token and cost counters, prompt version.
- Graded ranking evaluation with two baselines (`eval/`) and counterfactual fairness tests.
- Latency benchmark for the scorer and the HTTP API (`bench/`).
- Multi-stage non-root Docker image with a health check.
- CI: ruff, mypy, coverage gate at 85%, eval run, pip-audit, gitleaks, Docker image test.
- `SECURITY.md`, threat model, ADRs, scoring card, interview guide, `.env.example`, pre-commit.

### Fixed
- Blind mode dropped a resume's first line even when it was a section header such as
  `Skills`, which let keyword-stuffed resumes rank second. Found by the new eval.
- Skill regexes were recompiled on every call; caching them roughly halves scoring time.

### Changed
- Example MCP client config renamed to `examples/mcp_client_config.json`.

## [0.1.0]

- LangGraph screening workflow with human review interrupt, MCP tool server, FastAPI service,
  SQLite checkpoints, 41 tests.
