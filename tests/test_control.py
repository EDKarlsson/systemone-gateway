"""Load, unload, start and stop from the dashboard (issue #15). Upstreams are tests/fake_upstream.py, not models."""
import asyncio
import sys

import httpx
import pytest

from test_gateway import FAKE, REQ, free_port
from systemone_gateway.app import create_app
from systemone_gateway.config import Config

LOCAL = "http://127.0.0.1:8700"


def launched(port: int, **extra) -> dict:
    return {"base_url": f"http://127.0.0.1:{port}",
            "launch": {"command": [sys.executable, FAKE, str(port)], "startup_timeout_s": 20}, **extra}


def app_for(upstreams: dict, models: dict, api_key=""):
    return create_app(Config.model_validate({"server": {"log_dir": ""}, "upstreams": upstreams, "models": models}),
                      api_key=api_key)


class Client:
    """An admin client on a loopback Host that carries the CSRF cookie and header, as the dashboard does."""

    def __init__(self, app):
        self.c = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=LOCAL)

    async def __aenter__(self):
        r = await self.c.get("/admin/api/csrf")
        self.h = {"x-csrf-token": r.json()["csrf_token"], "origin": LOCAL}
        return self

    async def __aexit__(self, *a):
        await self.c.aclose()

    async def act(self, path):
        return await self.c.post(path, headers=self.h)

    async def get(self, path):
        return await self.c.get(path)


async def started_by_hand(port):
    p = await asyncio.create_subprocess_exec(sys.executable, FAKE, str(port))
    for _ in range(50):
        try:
            httpx.get(f"http://127.0.0.1:{port}/v1/models")
            return p
        except httpx.HTTPError:
            await asyncio.sleep(0.1)
    raise RuntimeError("fake upstream did not start")


async def test_load_marks_resident_and_second_large_model_evicts_first():
    pa, pb = free_port(), free_port()
    app = app_for({"a": launched(pa), "b": launched(pb)}, {
        "big-a": {"backend": "systemone_http", "upstream": "a", "large": True},
        "big-b": {"backend": "systemone_http", "upstream": "b", "large": True},
    })
    ups = app.state.upstreams
    async with app.router.lifespan_context(app):
        async with Client(app) as c:
            r = await c.act("/admin/api/models/big-a/load")
            assert r.status_code == 200, r.text
            assert r.json() == {"model": "big-a", "how": "started", "resident": "big-a"}
            assert ups["a"].proc.returncode is None
            r = await c.act("/admin/api/models/big-b/load")
            assert r.status_code == 200 and r.json()["resident"] == "big-b"
            assert ups["a"].proc is None                                  # evicted by the one-large-model rule
            info = (await c.get("/v1/models")).json()
            assert info["large_model"]["last_eviction"] == {"model": "big-a", "for": "big-b", "how": "stopped upstream"}


async def test_load_path_posts_the_upstream_model_and_already_loaded_is_ok():
    port = free_port()
    app = app_for({"router": launched(port, load_path="/models/load", unload_path="/models/unload?wait=1")}, {
        "kev": {"backend": "systemone_http", "upstream": "router", "upstream_model": "kev.gguf"},
    })
    async with app.router.lifespan_context(app):
        async with Client(app) as c:
            for _ in range(2):
                r = await c.act("/admin/api/models/kev/load")
                assert r.status_code == 200, r.text
                assert r.json()["how"] == "loading"          # llama-server answers once the load has started
            assert httpx.get(f"http://127.0.0.1:{port}/loaded").json()["loaded"] == ["kev.gguf"]
            r = await c.act("/admin/api/models/kev/unload")
            assert r.status_code == 200 and r.json() == {"model": "kev", "how": "unloaded"}
            assert httpx.get(f"http://127.0.0.1:{port}/unloaded").json()["unloaded"] == ["kev.gguf"]
            assert app.state.upstreams["router"].proc.returncode is None   # the server keeps running


async def test_unload_resident_model_clears_resident():
    port = free_port()
    app = app_for({"router": launched(port, unload_path="/models/unload?wait=1")}, {
        "big": {"backend": "systemone_http", "upstream": "router", "large": True},
    })
    async with app.router.lifespan_context(app):
        async with Client(app) as c:
            await c.act("/admin/api/models/big/load")
            assert app.state.gate.resident == "big"
            assert (await c.act("/admin/api/models/big/unload")).status_code == 200
            assert app.state.gate.resident is None


async def test_unload_without_unload_path_stops_a_launched_upstream():
    port = free_port()
    app = app_for({"u": launched(port)}, {"m": {"backend": "systemone_http", "upstream": "u"}})
    async with app.router.lifespan_context(app):
        async with Client(app) as c:
            await c.act("/admin/api/models/m/load")
            r = await c.act("/admin/api/models/m/unload")
            assert r.status_code == 200 and r.json()["how"] == "stopped upstream"
            assert app.state.upstreams["u"].proc is None
            r = await c.act("/admin/api/models/m/unload")
            assert r.json()["how"] == "already stopped"


async def test_unload_on_server_started_by_hand_without_unload_path_is_409():
    port = free_port()
    hand = await started_by_hand(port)
    try:
        app = app_for({"studio": {"base_url": f"http://127.0.0.1:{port}"}},
                      {"clef": {"backend": "systemone_http", "upstream": "studio", "large": True}})
        async with app.router.lifespan_context(app):
            async with Client(app) as c:
                assert (await c.act("/admin/api/models/clef/load")).status_code == 200
                r = await c.act("/admin/api/models/clef/unload")
                assert r.status_code == 409
                assert "no unload_path" in r.json()["detail"] and "not started by the gateway" in r.json()["detail"]
                assert hand.returncode is None
                r = await c.act("/admin/api/upstreams/studio/stop")
                assert r.status_code == 409 and "not running under the gateway" in r.json()["detail"]
                r = await c.act("/admin/api/upstreams/studio/start")
                assert r.status_code == 409 and "no launch command" in r.json()["detail"]
    finally:
        hand.terminate()
        await hand.wait()


async def test_two_upstream_keys_at_one_address_are_one_server_for_the_rule():
    """Issue #41: two keys for one hand-started server (here 127.0.0.1 and localhost) are the same upstream to the
    one-large-model rule, as two models on one key are: switching between them is left to that server."""
    port = free_port()
    hand = await started_by_hand(port)
    try:
        app = app_for({"x": {"base_url": f"http://127.0.0.1:{port}"}, "y": {"base_url": f"http://localhost:{port}"}},
                      {"big-x": {"backend": "systemone_http", "upstream": "x", "large": True},
                       "big-y": {"backend": "systemone_http", "upstream": "y", "large": True}})
        async with app.router.lifespan_context(app):
            async with Client(app) as c:
                assert (await c.act("/admin/api/models/big-x/load")).status_code == 200
                assert (await c.act("/admin/api/models/big-y/load")).status_code == 200
                assert app.state.gate.last_eviction == {"model": "big-x", "for": "big-y", "how": "left to upstream"}
    finally:
        hand.terminate()
        await hand.wait()


async def test_upstream_start_and_stop():
    port = free_port()
    app = app_for({"u": launched(port)}, {"m": {"backend": "systemone_http", "upstream": "u"}})
    up = app.state.upstreams["u"]
    async with app.router.lifespan_context(app):
        async with Client(app) as c:
            r = await c.act("/admin/api/upstreams/u/start")
            assert r.status_code == 200 and r.json()["pid"] == up.proc.pid
            proc = up.proc
            r = await c.act("/admin/api/upstreams/u/stop")
            assert r.status_code == 200 and r.json() == {"upstream": "u", "how": "stopped"}
            assert up.proc is None and proc.returncode is not None
            assert app.state.registry["m"].status == "stopped"
            assert (await c.act("/admin/api/upstreams/u/stop")).status_code == 409


async def test_starting_a_large_models_upstream_applies_the_one_large_model_rule():
    """Issue #41: a one-model upstream may load its model as it starts (wrap does), so the dashboard's start frees
    the resident large model first, records the started one as resident and shows it ready."""
    pa, pb = free_port(), free_port()
    app = app_for({"a": launched(pa), "b": launched(pb)}, {
        "big-a": {"backend": "systemone_http", "upstream": "a", "large": True},
        "big-b": {"backend": "systemone_http", "upstream": "b", "large": True},
    })
    ups, reg, gate = app.state.upstreams, app.state.registry, app.state.gate
    async with app.router.lifespan_context(app):
        async with Client(app) as c:
            r = await c.act("/admin/api/upstreams/a/start")
            assert r.status_code == 200, r.text
            assert r.json()["resident"] == "big-a" and gate.resident == "big-a"
            assert reg["big-a"].status == "ready"
            r = await c.act("/admin/api/upstreams/b/start")
            assert r.status_code == 200 and r.json()["resident"] == "big-b"
            assert ups["a"].proc is None and reg["big-a"].status == "stopped"     # freed before b started
            assert ups["b"].proc.returncode is None and reg["big-b"].status == "ready"
            assert gate.last_eviction == {"model": "big-a", "for": "big-b", "how": "stopped upstream"}
            r = await c.act("/admin/api/upstreams/b/stop")
            assert r.status_code == 200 and gate.resident is None


async def test_starting_a_small_models_upstream_leaves_the_resident_alone():
    pa, pb = free_port(), free_port()
    app = app_for({"a": launched(pa), "b": launched(pb)}, {
        "big": {"backend": "systemone_http", "upstream": "a", "large": True},
        "small": {"backend": "systemone_http", "upstream": "b"},
    })
    ups, gate = app.state.upstreams, app.state.gate
    async with app.router.lifespan_context(app):
        async with Client(app) as c:
            assert (await c.act("/admin/api/models/big/load")).status_code == 200
            r = await c.act("/admin/api/upstreams/b/start")
            assert r.status_code == 200 and r.json()["resident"] == "big"
            assert ups["a"].proc.returncode is None and app.state.registry["small"].status == "ready"


async def test_starting_a_multi_model_upstream_does_not_pick_a_resident():
    """A server for several models (a router) loads them on request; starting it loads none, so nothing is freed."""
    pa, pb = free_port(), free_port()
    app = app_for({"a": launched(pa), "router": launched(pb)}, {
        "big": {"backend": "systemone_http", "upstream": "a", "large": True},
        "r1": {"backend": "systemone_http", "upstream": "router", "large": True},
        "r2": {"backend": "systemone_http", "upstream": "router", "large": True},
    })
    ups, gate = app.state.upstreams, app.state.gate
    async with app.router.lifespan_context(app):
        async with Client(app) as c:
            assert (await c.act("/admin/api/models/big/load")).status_code == 200
            r = await c.act("/admin/api/upstreams/router/start")
            assert r.status_code == 200 and r.json()["resident"] == "big"
            assert ups["a"].proc.returncode is None and ups["router"].proc.returncode is None


async def test_stop_waits_for_running_requests():
    port = free_port()
    app = app_for({"u": launched(port)}, {"m": {"backend": "systemone_http", "upstream": "u"}})
    async with app.router.lifespan_context(app):
        async with Client(app) as c:
            slow = asyncio.create_task(c.c.post("/v1/systemone", json={**REQ, "model": "m", "state": "sleep:1.5"}))
            for _ in range(100):
                if app.state.gate.busy(app.state.upstreams["u"]):
                    break
                await asyncio.sleep(0.05)
            r = await c.act("/admin/api/upstreams/u/stop")
            assert r.status_code == 200
            assert slow.done() and (await slow).status_code == 200      # answered before the stop went through


@pytest.mark.parametrize("path,status", [
    ("/admin/api/models/nope/load", 404), ("/admin/api/models/mock/explode", 404),
    ("/admin/api/upstreams/nope/stop", 404), ("/ui/actions/widgets/mock/load", 404),
])
async def test_unknown_targets_and_actions(path, status):
    app = app_for({}, {"mock": {"backend": "mock"}})
    async with Client(app) as c:
        assert (await c.act(path)).status_code == status


async def test_actions_need_csrf_and_origin():
    app = app_for({}, {"mock": {"backend": "mock"}})
    async with Client(app) as c:
        for path in ("/admin/api/models/mock/load", "/ui/actions/models/mock/load"):
            assert (await c.c.post(path, headers={"origin": LOCAL})).status_code == 403
            assert (await c.c.post(path, headers={**c.h, "origin": "http://evil.test"})).status_code == 403


async def test_ui_actions_need_a_session_when_key_set():
    """Unauthenticated GETs of /ui show the login form, but a POST must not reach an action."""
    app = app_for({}, {"mock": {"backend": "mock"}}, api_key="k")
    async with Client(app) as c:
        r = await c.act("/ui/actions/models/mock/load")
        assert r.status_code == 401
        assert app.state.registry["mock"].status == "stopped"


async def test_ui_action_renders_result_and_refreshes_status():
    app = app_for({}, {"mock": {"backend": "mock"}})
    async with Client(app) as c:
        r = await c.act("/ui/actions/models/mock/load")
        assert r.status_code == 200 and r.headers["hx-trigger"] == "status-changed"
        assert "Load mock: running" in r.text and 'class="result ok"' in r.text
        r = await c.act("/ui/actions/models/mock/unload")
        assert "Unload mock: stopped" in r.text
        overview = (await c.get("/ui")).text
        assert 'id="action-result"' in overview and "status-changed from:body" in overview
        models = (await c.get("/ui/models")).text
        assert 'hx-post="/ui/actions/models/mock/load"' in models
        status = (await c.get("/ui/partials/status")).text
        assert 'hx-post="/ui/actions/models/mock/unload"' in status


async def test_ui_action_escapes_errors():
    app = app_for({}, {"mock": {"backend": "mock"}})
    async with Client(app) as c:
        r = await c.act("/ui/actions/models/%3Cb%3Ex/load")
        assert "<b>" not in r.text


async def test_upstream_buttons_follow_state():
    port = free_port()
    app = app_for({"u": launched(port)}, {"m": {"backend": "systemone_http", "upstream": "u"}})
    async with app.router.lifespan_context(app):
        async with Client(app) as c:
            html = (await c.get("/ui/partials/status")).text
            assert "/ui/actions/upstreams/u/start" in html and "/upstreams/u/stop" not in html
            await c.act("/admin/api/upstreams/u/start")
            html = (await c.get("/ui/partials/status")).text
            assert "/ui/actions/upstreams/u/stop" in html and "hx-confirm" in html


async def test_failed_load_does_not_leave_a_phantom_resident():
    """Found on the Mac: a large model whose server is down stayed "resident", so the next switch tried to free it."""
    pa = free_port()
    app = app_for({"down": {"base_url": f"http://127.0.0.1:{free_port()}"}, "a": launched(pa)}, {
        "clef": {"backend": "systemone_http", "upstream": "down", "large": True},
        "big-a": {"backend": "systemone_http", "upstream": "a", "large": True},
    })
    async with app.router.lifespan_context(app):
        async with Client(app) as c:
            r = await c.act("/admin/api/models/clef/load")
            assert r.status_code == 503
            assert app.state.gate.resident is None
            r = await c.act("/admin/api/models/big-a/load")
            assert r.status_code == 200 and r.json()["resident"] == "big-a"
            assert app.state.gate.last_eviction is None             # nothing to free: clef never came up
            r = await c.c.post("/v1/systemone", json={**REQ, "model": "clef"})
            assert r.status_code == 503 and app.state.gate.resident is None


async def test_running_server_that_refuses_the_token_says_so(monkeypatch):
    """Found on the Mac: Unsloth without its token was reported as "not answering"."""
    monkeypatch.delenv("MISSING_TOKEN", raising=False)
    port = free_port()
    hand = await started_by_hand(port)
    try:
        app = app_for({"studio": {"base_url": f"http://127.0.0.1:{port}", "health_path": "/v1/models/status",
                                  "token_env": "MISSING_TOKEN"}},
                      {"clef": {"backend": "systemone_http", "upstream": "studio"}})
        async with app.router.lifespan_context(app):
            async with Client(app) as c:
                r = await c.act("/admin/api/models/clef/load")
                assert r.status_code == 503
                assert "running but answered HTTP 401" in r.json()["detail"]
                assert "MISSING_TOKEN is not set" in r.json()["detail"]
    finally:
        hand.terminate()
        await hand.wait()


async def test_second_stop_says_not_running():
    port = free_port()
    app = app_for({"u": launched(port)}, {"m": {"backend": "systemone_http", "upstream": "u"}})
    async with app.router.lifespan_context(app):
        async with Client(app) as c:
            await c.act("/admin/api/upstreams/u/start")
            await c.act("/admin/api/upstreams/u/stop")
            r = await c.act("/admin/api/upstreams/u/stop")
            assert r.status_code == 409 and "already stopped" in r.json()["detail"]
