"""Recent requests and latency per model (issue #17): bounded buffer, summary numbers, bodies only on opt-in."""
import httpx
import pytest

from systemone_gateway.app import create_app
from systemone_gateway.config import Config
from systemone_gateway.recent import RecentRequests, percentile

LOCAL = "http://127.0.0.1:8700"
REQ = {"state": "I was charged twice for order 1182.",
       "questions": {"team": {"type": "choice", "criteria": {"billing": "refunds", "shipping": None}}}}


def make(**server):
    cfg = Config.model_validate({"server": {"log_dir": "", **server},
                                 "models": {"mock": {"backend": "mock"}, "other": {"backend": "mock"}}})
    return create_app(cfg)


def client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=LOCAL)


def test_buffer_is_bounded_and_newest_first():
    r = RecentRequests(size=3)
    for i in range(5):
        r.record("m", 200, i, f"id{i}")
    assert len(r) == 3
    assert [e["id"] for e in r.list()] == ["id4", "id3", "id2"]
    assert [e["id"] for e in r.list(limit=1)] == ["id4"]


def test_percentile_nearest_rank():
    assert percentile([], 50) is None
    vals = list(range(1, 101))                     # 1..100
    assert percentile(vals, 50) == 50 and percentile(vals, 95) == 95 and percentile(vals, 100) == 100
    assert percentile([7], 95) == 7
    assert percentile([10, 20, 30, 40], 50) == 20 and percentile([10, 20, 30, 40], 95) == 40


def test_summary_numbers():
    r = RecentRequests()
    for ms in (10, 20, 30, 40):
        r.record("a", 200, ms, "x")
    r.record("a", 503, 1000, "x", "down")
    r.record("b", 422, 5, "y")
    r.record(None, 422, 1, "z")                    # invalid body, no model: not in the summary
    s = r.summary()
    assert set(s) == {"a", "b"}
    assert s["a"]["count"] == 5 and s["a"]["errors"] == 1 and s["a"]["error_rate"] == 0.2
    assert s["a"]["p50_ms"] == 30 and s["a"]["p95_ms"] == 1000
    assert s["b"] == {**s["b"], "count": 1, "errors": 1, "error_rate": 1.0, "p50_ms": 5, "p95_ms": 5}


async def test_gateway_records_systemone_requests_only():
    app = make()
    async with client(app) as c:
        assert (await c.post("/v1/systemone", json={**REQ, "model": "mock"})).status_code == 200
        assert (await c.post("/v1/systemone", json={**REQ, "model": "nope"})).status_code == 404
        await c.get("/v1/models")
        await c.get("/healthz")
        r = await c.get("/admin/api/requests")
    assert r.status_code == 200, r.text
    data = r.json()
    assert data["size"] == 500 and data["keeps_bodies"] is False
    rows = data["requests"]
    assert [(x["model"], x["status"]) for x in rows] == [("nope", 404), ("mock", 200)]
    assert rows[0]["error"].startswith("unknown model") and len(rows[0]["id"]) == 32
    assert all("body" not in x for x in rows)
    assert data["summary"]["mock"]["count"] == 1 and data["summary"]["nope"]["errors"] == 1


async def test_bodies_not_kept_by_default():
    app = make()
    async with client(app) as c:
        await c.post("/v1/systemone", json={**REQ, "model": "mock"})
    assert app.state.recent._buf[-1].body is None
    assert "charged twice" not in str(app.state.recent.list())


async def test_bodies_kept_when_flag_set():
    app = make(keep_request_bodies=True)
    async with client(app) as c:
        await c.post("/v1/systemone", json={**REQ, "model": "mock"})
        rows = (await c.get("/admin/api/requests")).json()
    assert rows["keeps_bodies"] is True
    assert rows["requests"][0]["body"]["state"] == REQ["state"]


async def test_filter_and_limit():
    app = make()
    async with client(app) as c:
        for m in ("mock", "other", "mock"):
            await c.post("/v1/systemone", json={**REQ, "model": m})
        assert len((await c.get("/admin/api/requests", params={"model": "mock"})).json()["requests"]) == 2
        assert len((await c.get("/admin/api/requests", params={"limit": 1})).json()["requests"]) == 1
        assert (await c.get("/admin/api/requests", params={"limit": 0})).status_code == 422


async def test_overview_shows_requests():
    app = make()
    async with client(app) as c:
        assert 'hx-get="/ui/partials/requests"' in (await c.get("/ui")).text
        assert "No requests since" in (await c.get("/ui/partials/requests")).text
        await c.post("/v1/systemone", json={**REQ, "model": "mock"})
        await c.post("/v1/systemone", json={**REQ, "model": "nope"})
        html = (await c.get("/ui/partials/requests")).text
    assert 'href="/ui/models#model-mock"' in html and "p95" in html
    assert "unknown model" in html and "/ui/logs?name=gateway.log" in html


async def test_requests_need_key_when_set():
    cfg = Config.model_validate({"server": {"log_dir": ""}, "models": {"mock": {"backend": "mock"}}})
    async with client(create_app(cfg, api_key="k")) as c:
        assert (await c.get("/admin/api/requests")).status_code == 401
        assert (await c.get("/ui/partials/requests")).status_code == 401
        assert (await c.get("/admin/api/requests", headers={"authorization": "Bearer k"})).status_code == 200
