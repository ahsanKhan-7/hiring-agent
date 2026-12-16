"""Sliding-window rate limiter, in memory, one bucket per client.

Good enough for a single process. With several replicas every replica keeps its own window,
so the effective limit multiplies; at that point the same interface should be backed by Redis.
That trade-off is recorded in docs/adr/0003-in-memory-rate-limit.md.
"""
from __future__ import annotations

import threading
import time
from collections import deque


class SlidingWindowLimiter:
    def __init__(self, limit: int, window_s: float = 60.0, clock=time.monotonic, max_clients: int = 10_000):
        self.limit = limit
        self.window_s = window_s
        self.clock = clock
        self.max_clients = max_clients
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, client: str) -> tuple[bool, float]:
        """Record a hit. Returns (allowed, seconds_until_next_slot)."""
        if self.limit <= 0:
            return True, 0.0
        now = self.clock()
        with self._lock:
            if client not in self._hits and len(self._hits) >= self.max_clients:
                self._evict(now)
            hits = self._hits.setdefault(client, deque())
            while hits and now - hits[0] >= self.window_s:
                hits.popleft()
            if len(hits) >= self.limit:
                return False, max(self.window_s - (now - hits[0]), 0.0)
            hits.append(now)
            return True, 0.0

    def _evict(self, now: float) -> None:
        stale = [k for k, h in self._hits.items() if not h or now - h[-1] >= self.window_s]
        for k in stale:
            del self._hits[k]
        if len(self._hits) >= self.max_clients:  # still full: drop the oldest client
            oldest = min(self._hits, key=lambda k: self._hits[k][-1])
            del self._hits[oldest]
