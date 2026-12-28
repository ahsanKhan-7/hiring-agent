# ADR 0002: SQLite for LangGraph checkpoints

Status: accepted

## Context

A screening can pause for human review for hours and must survive a restart.

## Decision

Use LangGraph's `AsyncSqliteSaver` with a file on a mounted volume (`CHECKPOINT_DB`).

## Consequences

- Zero extra infrastructure, one file to back up or delete.
- One writer process. The benchmark shows one worker saturates near 60 screenings a second
  on 4 vCPU (`bench/RESULTS.md`). Running several replicas needs a shared store; the
  Postgres saver is the drop-in path.
- Resume text sits in the file unencrypted. `DELETE /v1/screenings/{id}` removes a run.
