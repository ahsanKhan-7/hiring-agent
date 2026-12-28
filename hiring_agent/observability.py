"""Structured logging, request correlation IDs and a small Prometheus-format metrics registry.

Why not OpenTelemetry or prometheus_client: this service is a single process, and the goal is
to show the signals that matter (latency, errors, LLM calls, tokens, cost) without adding
dependencies. The text format below is the standard Prometheus exposition format, so a real
Prometheus server can scrape `/metrics` unchanged.

Privacy rule: request and response bodies are never logged. They contain resumes.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
import uuid
from collections import defaultdict
from contextvars import ContextVar

request_id_var: ContextVar[str] = ContextVar("request_id", default="-")
_SAFE_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")
LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0)


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        data = {
            "ts": round(record.created, 3),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
            "request_id": request_id_var.get(),
        }
        extra = getattr(record, "fields", None)
        if isinstance(extra, dict):
            data.update(extra)
        if record.exc_info:
            data["exc"] = self.formatException(record.exc_info)
        return json.dumps(data, default=str)


def configure_logging(level: str = "INFO") -> None:
    root = logging.getLogger("hiring_agent")
    if not any(isinstance(h.formatter, JsonFormatter) for h in root.handlers):
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        root.addHandler(handler)
    root.setLevel(level.upper())
    root.propagate = False


def new_request_id(incoming: str | None) -> str:
    """Reuse a caller's X-Request-ID only if it is short and safe to log, else mint one."""
    if incoming and _SAFE_ID.match(incoming):
        return incoming
    return uuid.uuid4().hex


class Metrics:
    """Thread-safe counters and histograms rendered in Prometheus text format."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.counters: dict[tuple[str, tuple[tuple[str, str], ...]], float] = defaultdict(float)
        self.hist: dict[tuple[str, tuple[tuple[str, str], ...]], list[float]] = {}

    def inc(self, name: str, value: float = 1.0, **labels: str) -> None:
        key = (name, tuple(sorted(labels.items())))
        with self._lock:
            self.counters[key] += value

    def observe(self, name: str, seconds: float, **labels: str) -> None:
        key = (name, tuple(sorted(labels.items())))
        with self._lock:
            buckets = self.hist.setdefault(key, [0.0] * (len(LATENCY_BUCKETS) + 2))  # buckets, +Inf, sum
            for i, edge in enumerate(LATENCY_BUCKETS):
                if seconds <= edge:
                    buckets[i] += 1
            buckets[-2] += 1
            buckets[-1] += seconds

    def get(self, name: str, **labels: str) -> float:
        return self.counters.get((name, tuple(sorted(labels.items()))), 0.0)

    @staticmethod
    def _labels(pairs: tuple[tuple[str, str], ...], extra: str = "") -> str:
        parts = [f'{k}="{v}"' for k, v in pairs]
        if extra:
            parts.append(extra)
        return "{" + ",".join(parts) + "}" if parts else ""

    def render(self) -> str:
        lines: list[str] = []
        with self._lock:
            for (name, pairs), value in sorted(self.counters.items()):
                lines.append(f"{name}{self._labels(pairs)} {value}")
            for (name, pairs), b in sorted(self.hist.items()):
                for i, edge in enumerate(LATENCY_BUCKETS):
                    le = 'le="' + str(edge) + '"'
                    lines.append(f"{name}_bucket{self._labels(pairs, le)} {b[i]}")
                inf = 'le="+Inf"'
                lines.append(f"{name}_bucket{self._labels(pairs, inf)} {b[-2]}")
                lines.append(f"{name}_count{self._labels(pairs)} {b[-2]}")
                lines.append(f"{name}_sum{self._labels(pairs)} {round(b[-1], 6)}")
        return "\n".join(lines) + "\n"


METRICS = Metrics()


class Timer:
    def __enter__(self) -> Timer:
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc: object) -> None:
        self.elapsed = time.perf_counter() - self.start
