# ADR 0003: In-memory sliding-window rate limit

Status: accepted

## Context

Screening routes run the whole workflow, so a burst of requests is expensive. The service
has no Redis or gateway today.

## Decision

A per-process sliding-window limiter keyed by API key, or client address when auth is off.
Default 60 requests a minute, `429` with `Retry-After`. The table of clients is capped at
10,000 with oldest-first eviction so it cannot grow without bound.

## Consequences

- No dependency, easy to test with an injected clock.
- With N worker processes the real limit is N times the setting, and a restart resets it.
  For more than one replica, enforce limits at a gateway or move the counter to Redis.
