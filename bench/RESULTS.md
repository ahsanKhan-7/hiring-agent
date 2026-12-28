# Benchmark results

Measured on 2026-12-16 with `python bench/run_bench.py` (and `--concurrency 1 --requests 200`
for the single-client row).

**Hardware:** 4 vCPU Intel Xeon @ 2.10GHz, 15 GB RAM, Linux, Python 3.13.18, one uvicorn worker,
SQLite checkpoints on local disk, template LLM (no model calls, so no provider latency).
Numbers on other machines will differ; rerun the script to compare.

## Scoring engine, in-process (50 runs each)

| Resumes per call | Before P50 / P95 / P99 ms | After P50 / P95 / P99 ms |
|---:|---:|---:|
| 10 | 7.0 / 7.3 / 8.4 | 3.6 / 4.0 / 4.2 |
| 100 | 44.2 / 50.7 / 55.4 | 24.5 / 25.8 / 26.3 |
| 1000 | 388.8 / 452.2 / 459.9 | 220.5 / 232.3 / 265.5 |

"After" is one change: the per-skill regex is now compiled once and cached (`_pat` in
`scoring.py`). A profile showed 59% of the time going to recompiling the same 90 patterns.
Between runs the 1000-resume P50 moved between 182 and 221 ms, so read these as rough.

## HTTP API, `POST /v1/screenings` with 8 resumes, real uvicorn on localhost

| Clients in parallel | Requests | P50 ms | P95 ms | P99 ms | Throughput | Errors |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 200 | 17.1 | 23.0 | 24.9 | 56.8 req/s | 0 |
| 8 | 300 | 126.0 | 141.4 | 144.2 | 62.5 req/s | 0 |

Throughput is flat from 1 to 8 clients, so a single worker saturates near 60 requests a
second; extra clients only queue. Each request runs the whole graph and writes several
checkpoints to SQLite. Scaling past this needs more workers and a shared checkpoint store
(Postgres), which is noted in `docs/adr/0002-sqlite-checkpoints.md`.

## Not measured

- Latency with a real Gemini model (needs a key and costs money; add `GEMINI_API_KEY` and rerun).
- Memory use under load, cold start time of the container, and behaviour across a network.
