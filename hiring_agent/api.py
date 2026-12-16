"""FastAPI service around the screening workflow.

POST   /v1/screenings                run the workflow; returns a finished result or `awaiting_review`
GET    /v1/screenings/{id}           current state of a run
POST   /v1/screenings/{id}/review    resume a paused run with a human decision
DELETE /v1/screenings/{id}           erase a run and the resumes stored in its checkpoints
GET    /health                       liveness (process is up)
GET    /ready                        readiness (graph built and checkpoint store answers)
GET    /metrics                      Prometheus text format

The unversioned /screenings paths still work so existing clients do not break.
Configuration is read by `hiring_agent.config.Settings.from_env` (see .env.example).
"""
from __future__ import annotations

import hashlib
import hmac
import logging
import re
import uuid
from contextlib import asynccontextmanager

from fastapi import APIRouter, Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, PlainTextResponse
from langgraph.types import Command
from pydantic import BaseModel, Field

from hiring_agent import __version__
from hiring_agent.config import Settings
from hiring_agent.graph import build_graph, initial_state
from hiring_agent.llm import GeminiLLM, ResilientLLM, TemplateLLM
from hiring_agent.observability import METRICS, Timer, configure_logging, new_request_id, request_id_var
from hiring_agent.ratelimit import SlidingWindowLimiter
from hiring_agent.tools_client import LocalTools, McpTools

log = logging.getLogger("hiring_agent.api")
THREAD_ID = re.compile(r"^[0-9a-f]{32}$")
RECURSION_LIMIT = 25  # the graph is a DAG of 7 nodes; this only guards against future cycles


class ResumeIn(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    text: str = Field(min_length=1, max_length=20_000)


class ScreeningIn(BaseModel):
    jd_text: str = Field(min_length=20, max_length=20_000)
    resumes: list[ResumeIn] = Field(min_length=1, max_length=50)
    top_k: int = Field(default=3, ge=1, le=10)


class ReviewIn(BaseModel):
    approve: bool
    exclude: list[str] = Field(default_factory=list, max_length=50)
    note: str = Field(default="", max_length=500)
    reviewer: str = Field(default="", max_length=100, description="Who made the decision, kept in the audit trail.")


def _view(thread_id: str, snap) -> dict:
    values = snap.values or {}
    pending = [i.value for t in snap.tasks for i in t.interrupts]
    status = "awaiting_review" if pending else values.get("status", "running")
    return {
        "id": thread_id,
        "status": status,
        "pending_review": pending[0] if pending else None,
        "jd_skills": values.get("jd_skills", []),
        "flags": values.get("flags", []),
        "ranking": [{k: c[k] for k in ("rank", "name", "score", "contributions", "matched_skills",
                                       "missing_skills", "experience_years")} for c in values.get("ranking", [])],
        "shortlist": [c["name"] for c in values.get("shortlist", [])],
        "interview_plans": values.get("interviews", {}),
        "review": values.get("review"),
        "trace": values.get("trace", []),
    }


def build_llm(settings: Settings):
    if not settings.gemini_api_key:
        return TemplateLLM()
    return ResilientLLM(GeminiLLM(settings.gemini_api_key, settings.gemini_model),
                        timeout_s=settings.llm_timeout_s, max_retries=settings.llm_max_retries,
                        price_in_per_1k=settings.llm_price_in_per_1k, price_out_per_1k=settings.llm_price_out_per_1k)


def _client_id(request: Request, api_key_header: str) -> str:
    if api_key_header:  # bucket per key, hashed so the key never sits in memory as a dict key
        return "key:" + hashlib.sha256(api_key_header.encode()).hexdigest()[:16]
    return "ip:" + (request.client.host if request.client else "unknown")


def create_app(graph=None, api_key: str | None = None, settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    api_key = api_key if api_key is not None else settings.api_key
    configure_logging(settings.log_level)
    limiter = SlidingWindowLimiter(settings.rate_limit_per_minute)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if graph is not None:
            app.state.graph = graph
            yield
            return
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
        tools = McpTools(settings.mcp_server_url) if settings.mcp_server_url else LocalTools()
        llm = build_llm(settings)
        async with AsyncSqliteSaver.from_conn_string(settings.checkpoint_db) as saver:
            app.state.graph = build_graph(tools=tools, llm=llm, checkpointer=saver)
            log.info("ready", extra={"fields": {"llm": type(llm).__name__, "version": __version__}})
            yield
        log.info("shutdown complete")

    app = FastAPI(title="Hiring Agent", version=__version__, lifespan=lifespan)

    @app.middleware("http")
    async def guard_and_observe(request: Request, call_next):
        rid = new_request_id(request.headers.get("x-request-id"))
        token = request_id_var.set(rid)
        route = request.scope.get("path", "")
        try:
            length = request.headers.get("content-length")
            if length is not None and (not length.isdigit() or int(length) > settings.max_body_bytes):
                return _error(413, "Request body is too large.", rid)
            if request.method != "GET" and request.headers.get("transfer-encoding", "").lower() == "chunked":
                return _error(411, "Send a Content-Length header.", rid)
            if route.startswith(("/screenings", "/v1/")):
                allowed, retry = limiter.check(_client_id(request, request.headers.get("x-api-key", "")))
                if not allowed:
                    METRICS.inc("rate_limited_total")
                    resp = _error(429, "Too many requests. Slow down and retry.", rid)
                    resp.headers["Retry-After"] = str(int(retry) + 1)
                    return resp
            with Timer() as t:
                response = await call_next(request)
            label = _route_label(request, route)
            METRICS.inc("http_requests_total", method=request.method, route=label, status=str(response.status_code))
            METRICS.observe("http_request_seconds", t.elapsed, route=label)
            log.info("request", extra={"fields": {"method": request.method, "route": label,
                                                  "status": response.status_code, "ms": round(t.elapsed * 1000, 1)}})
            response.headers["X-Request-ID"] = rid
            return response
        finally:
            request_id_var.reset(token)

    async def require_key(x_api_key: str = Header(default="")):
        if api_key and not hmac.compare_digest(x_api_key.encode(), api_key.encode()):
            raise HTTPException(401, "Invalid or missing API key.")

    def _cfg(thread_id: str) -> dict:
        if not THREAD_ID.match(thread_id):
            raise HTTPException(404, "Unknown screening.")
        return {"configurable": {"thread_id": thread_id}, "recursion_limit": RECURSION_LIMIT}

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/ready")
    async def ready(request: Request):
        g = getattr(request.app.state, "graph", None)
        if g is None:
            return JSONResponse({"status": "starting"}, status_code=503)
        try:
            await g.aget_state(_cfg("0" * 32))
        except Exception:  # noqa: BLE001  any storage failure means not ready
            log.exception("readiness check failed")
            return JSONResponse({"status": "checkpoint store unavailable"}, status_code=503)
        return {"status": "ready", "version": __version__}

    @app.get("/metrics", response_class=PlainTextResponse, dependencies=[Depends(require_key)])
    async def metrics():
        return METRICS.render()

    router = APIRouter(dependencies=[Depends(require_key)])

    @router.post("/screenings")
    async def create_screening(body: ScreeningIn, request: Request,
                               idempotency_key: str = Header(default="", max_length=128)):
        if idempotency_key:  # same key, same caller, same run: a retried POST does not screen twice
            seed = f"{request.headers.get('x-api-key', '')}:{idempotency_key}".encode()
            thread_id = hashlib.sha256(seed).hexdigest()[:32]
            existing = await request.app.state.graph.aget_state(_cfg(thread_id))
            if existing.values:
                return _view(thread_id, existing)
        else:
            thread_id = uuid.uuid4().hex
        cfg = _cfg(thread_id)
        state = initial_state(body.jd_text, [r.model_dump() for r in body.resumes], body.top_k)
        await request.app.state.graph.ainvoke(state, cfg)
        view = _view(thread_id, await request.app.state.graph.aget_state(cfg))
        METRICS.inc("screenings_total", status=view["status"])
        METRICS.inc("candidates_screened_total", len(body.resumes))
        return view

    @router.get("/screenings/{thread_id}")
    async def get_screening(thread_id: str, request: Request):
        cfg = _cfg(thread_id)
        snap = await request.app.state.graph.aget_state(cfg)
        if not snap.values:
            raise HTTPException(404, "Unknown screening.")
        return _view(thread_id, snap)

    @router.post("/screenings/{thread_id}/review")
    async def review(thread_id: str, body: ReviewIn, request: Request):
        cfg = _cfg(thread_id)
        g = request.app.state.graph
        snap = await g.aget_state(cfg)
        if not snap.values:
            raise HTTPException(404, "Unknown screening.")
        if not any(t.interrupts for t in snap.tasks):
            raise HTTPException(409, "This screening is not waiting for review.")
        await g.ainvoke(Command(resume=body.model_dump()), cfg)
        view = _view(thread_id, await g.aget_state(cfg))
        METRICS.inc("reviews_total", decision="approve" if body.approve else "reject")
        return view

    @router.delete("/screenings/{thread_id}", status_code=204)
    async def delete_screening(thread_id: str, request: Request):
        cfg = _cfg(thread_id)
        g = request.app.state.graph
        if not (await g.aget_state(cfg)).values:
            raise HTTPException(404, "Unknown screening.")
        await g.checkpointer.adelete_thread(thread_id)
        log.info("screening deleted", extra={"fields": {"thread": thread_id}})

    app.include_router(router, prefix="/v1")
    app.include_router(router)  # legacy unversioned paths
    return app


def _route_label(request: Request, raw_path: str) -> str:
    """Route template such as /v1/screenings/{thread_id}, so metrics stay low-cardinality."""
    template = getattr(request.scope.get("route"), "path", None)
    if template is None:
        return "unmatched"
    if raw_path.startswith("/v1/") and not template.startswith("/v1/"):
        template = "/v1" + template
    return template


def _error(status: int, message: str, rid: str) -> JSONResponse:
    return JSONResponse({"detail": message}, status_code=status, headers={"X-Request-ID": rid})


def app_factory() -> FastAPI:  # uvicorn hiring_agent.api:app_factory --factory
    return create_app()
