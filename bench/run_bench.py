"""Latency benchmark: the scoring engine in-process, and the HTTP API through a real uvicorn server.

    python bench/run_bench.py                 # both parts, prints a markdown table
    python bench/run_bench.py --skip-api      # scoring only

The API part starts uvicorn on 127.0.0.1 with a temporary SQLite checkpoint file and the
template LLM (no network, no key), so it measures this service and not a model provider.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import platform
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hiring_agent.scoring import score_resumes  # noqa: E402

DATA = json.loads((ROOT / "eval" / "dataset.json").read_text())


def pct(samples: list[float], p: float) -> float:
    s = sorted(samples)
    i = min(len(s) - 1, max(0, round(p / 100 * (len(s) - 1))))
    return s[i]


def summary(ms: list[float]) -> dict:
    return {"n": len(ms), "p50": pct(ms, 50), "p95": pct(ms, 95), "p99": pct(ms, 99), "mean": statistics.fmean(ms)}


def resumes(n: int) -> list[dict]:
    pool = [r for jd in DATA["jds"] for r in jd["resumes"]]
    return [{"name": f"r{i}", "text": pool[i % len(pool)]["text"]} for i in range(n)]


def bench_scoring(sizes: tuple[int, ...], reps: int) -> dict:
    jd = DATA["jds"][0]["text"]
    out = {}
    for n in sizes:
        batch = resumes(n)
        score_resumes(jd, batch)  # warm the skill list cache and sklearn imports
        ms = []
        for _ in range(reps):
            t = time.perf_counter()
            score_resumes(jd, batch)
            ms.append((time.perf_counter() - t) * 1000)
        out[n] = summary(ms)
    return out


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def _api(base: str, requests: int, concurrency: int) -> dict:
    import httpx
    body = {"jd_text": DATA["jds"][0]["text"], "resumes": resumes(8), "top_k": 3}
    ms: list[float] = []
    errors = 0
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(base_url=base, timeout=30) as c:
        for _ in range(10):
            await c.post("/v1/screenings", json=body)

        async def one():
            nonlocal errors
            async with sem:
                t = time.perf_counter()
                r = await c.post("/v1/screenings", json=body)
                ms.append((time.perf_counter() - t) * 1000)
                errors += r.status_code != 200

        t0 = time.perf_counter()
        await asyncio.gather(*(one() for _ in range(requests)))
        wall = time.perf_counter() - t0
    return {**summary(ms), "errors": errors, "throughput_rps": requests / wall, "concurrency": concurrency}


def bench_api(requests: int, concurrency: int) -> dict:
    port = free_port()
    with tempfile.TemporaryDirectory() as tmp:
        env = {**os.environ, "CHECKPOINT_DB": str(Path(tmp) / "bench.db"), "API_KEY": "", "GEMINI_API_KEY": "",
               "RATE_LIMIT_PER_MINUTE": "1000000", "LOG_LEVEL": "WARNING", "MCP_SERVER_URL": ""}
        proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "hiring_agent.api:app_factory", "--factory",
                                 "--host", "127.0.0.1", "--port", str(port), "--log-level", "warning"],
                                cwd=ROOT, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        try:
            import httpx
            for _ in range(100):
                try:
                    if httpx.get(f"http://127.0.0.1:{port}/ready", timeout=1).status_code == 200:
                        break
                except httpx.HTTPError:
                    pass
                time.sleep(0.1)
            else:
                raise RuntimeError("server did not become ready")
            return asyncio.run(_api(f"http://127.0.0.1:{port}", requests, concurrency))
        finally:
            proc.terminate()
            proc.wait(timeout=10)


def hardware() -> str:
    cpu = platform.processor() or platform.machine()
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return f"{os.cpu_count()} vCPU, {cpu}, Python {platform.python_version()}, {platform.system()}"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--requests", type=int, default=300)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--skip-api", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args(argv)
    res: dict = {"hardware": hardware(), "scoring_ms": bench_scoring((10, 100, 1000), a.reps)}
    if not a.skip_api:
        res["api_post_screenings_ms"] = bench_api(a.requests, a.concurrency)
    if a.json:
        print(json.dumps(res, indent=2))
        return 0
    print(f"Hardware: {res['hardware']}\n")
    print("| Workload | n | P50 ms | P95 ms | P99 ms |\n|---|---:|---:|---:|---:|")
    for size, s in res["scoring_ms"].items():
        print(f"| score_resumes, {size} resumes | {s['n']} | {s['p50']:.1f} | {s['p95']:.1f} | {s['p99']:.1f} |")
    if "api_post_screenings_ms" in res:
        s = res["api_post_screenings_ms"]
        print(f"| POST /v1/screenings, 8 resumes, concurrency {s['concurrency']} | {s['n']} | {s['p50']:.1f} | "
              f"{s['p95']:.1f} | {s['p99']:.1f} |")
        print(f"\nThroughput {s['throughput_rps']:.1f} req/s, errors {s['errors']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
