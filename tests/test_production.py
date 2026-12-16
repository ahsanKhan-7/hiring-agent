"""Production behaviour of the API: correlation ids, limits, readiness, metrics, erasure, idempotency."""
import pytest
from conftest import CLEAN_SET, GOOD, JD, OFF, STUFFER
from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import MemorySaver

from hiring_agent.api import create_app
from hiring_agent.config import Settings
from hiring_agent.graph import build_graph


def make_client(**overrides):
    settings = Settings(**{"rate_limit_per_minute": 1000, **overrides})
    app = create_app(graph=build_graph(checkpointer=MemorySaver()), api_key=overrides.get("api_key", ""),
                     settings=settings)
    return TestClient(app)


@pytest.fixture()
def client():
    with make_client() as c:
        yield c


def body(resumes, top_k=2):
    return {"jd_text": JD, "resumes": resumes, "top_k": top_k}


def test_every_response_carries_a_request_id(client):
    rid = client.get("/health").headers["x-request-id"]
    assert len(rid) == 32
    assert client.get("/health", headers={"X-Request-ID": "trace-123"}).headers["x-request-id"] == "trace-123"


def test_unsafe_request_ids_are_replaced(client):
    rid = client.get("/health", headers={"X-Request-ID": "bad id\n<script>"}).headers["x-request-id"]
    assert rid != "bad id\n<script>" and len(rid) == 32


def test_oversized_bodies_are_rejected_before_parsing():
    with make_client(max_body_bytes=100) as c:
        r = c.post("/v1/screenings", json=body(CLEAN_SET))
        assert r.status_code == 413 and "x-request-id" in r.headers


def test_rate_limit_returns_429_with_retry_after():
    with make_client(rate_limit_per_minute=2) as c:
        assert c.get("/v1/screenings/" + "0" * 32).status_code == 404
        assert c.get("/v1/screenings/" + "0" * 32).status_code == 404
        r = c.get("/v1/screenings/" + "0" * 32)
        assert r.status_code == 429 and int(r.headers["retry-after"]) >= 1
        assert c.get("/health").status_code == 200  # probes are never rate limited


def test_versioned_and_legacy_paths_both_work(client):
    v1 = client.post("/v1/screenings", json=body(CLEAN_SET)).json()
    assert client.get(f"/screenings/{v1['id']}").json()["status"] == "completed"


def test_ready_reports_ready(client):
    assert client.get("/ready").json()["status"] == "ready"


def test_ready_is_503_when_the_checkpoint_store_fails():
    class Broken:
        async def aget_state(self, cfg):
            raise OSError("disk gone")

    with TestClient(create_app(graph=Broken(), api_key="", settings=Settings())) as c:
        assert c.get("/ready").status_code == 503


def test_metrics_are_exposed_and_protected():
    with make_client(api_key="k") as c:
        assert c.get("/metrics").status_code == 401
        c.post("/v1/screenings", json=body(CLEAN_SET), headers={"X-API-Key": "k"})
        text = c.get("/metrics", headers={"X-API-Key": "k"}).text
        assert "http_requests_total" in text and 'route="/v1/screenings"' in text
        assert "screenings_total" in text and "http_request_seconds_bucket" in text


def test_delete_erases_the_screening(client):
    sid = client.post("/v1/screenings", json=body([GOOD, STUFFER, OFF])).json()["id"]
    assert client.delete(f"/v1/screenings/{sid}").status_code == 204
    assert client.get(f"/v1/screenings/{sid}").status_code == 404
    assert client.delete(f"/v1/screenings/{sid}").status_code == 404


def test_idempotency_key_returns_the_same_run(client):
    h = {"Idempotency-Key": "upload-42"}
    first = client.post("/v1/screenings", json=body([GOOD, STUFFER, OFF]), headers=h).json()
    client.post(f"/v1/screenings/{first['id']}/review", json={"approve": True})
    again = client.post("/v1/screenings", json=body([GOOD, STUFFER, OFF]), headers=h).json()
    assert again["id"] == first["id"] and again["status"] == "completed"  # not re-run, still the reviewed run
    other = client.post("/v1/screenings", json=body([GOOD, STUFFER, OFF]), headers={"Idempotency-Key": "x"}).json()
    assert other["id"] != first["id"]


def test_review_records_who_decided_and_when(client):
    sid = client.post("/v1/screenings", json=body([GOOD, STUFFER, OFF])).json()["id"]
    done = client.post(f"/v1/screenings/{sid}/review",
                       json={"approve": True, "exclude": ["stuffer"], "reviewer": "hm@example.com"}).json()
    assert done["review"]["reviewer"] == "hm@example.com"
    assert done["review"]["at"].endswith("+00:00")


def test_review_field_limits_are_enforced(client):
    sid = client.post("/v1/screenings", json=body([GOOD, STUFFER, OFF])).json()["id"]
    assert client.post(f"/v1/screenings/{sid}/review", json={"approve": True, "reviewer": "x" * 101}).status_code == 422


def test_settings_reject_bad_numbers(monkeypatch):
    monkeypatch.setenv("RATE_LIMIT_PER_MINUTE", "lots")
    with pytest.raises(ValueError, match="RATE_LIMIT_PER_MINUTE"):
        Settings.from_env()
