"""Live state for the Overview (issue #14): GET /admin/api/status and /ui/partials/status.
Every upstream is tests/fake_upstream.py speaking the llama-server router, Unsloth Studio and oMLX status shapes;
no real model runs."""
import subprocess
import sys
import time

import httpx
import pytest

from systemone_gateway.app import create_app
from systemone_gateway.config import Config
from systemone_gateway import status as status_mod

from test_gateway import FAKE, free_port

LOCAL = "http://127.0.0.1:8700"


@pytest.fixture(scope="module")
def fake_port():
    port = free_port()
    p = subprocess.Popen([sys.executable, FAKE, str(port)], stdout=subprocess.PIPE)
    p.stdout.readline()                                    # "listening"
    yield port
    p.terminate()
    p.wait()


def app_for(upstreams, models, api_key="", **server):
    cfg = Config.model_validate({"server": server, "upstreams": upstreams, "models": models})
    return create_app(cfg, api_key=api_key)


def client(app, base=LOCAL):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=base)


@pytest.fixture(autouse=True)
def no_probe_cache(monkeypatch):
    monkeypatch.setattr(status_mod, "MIN_PROBE_INTERVAL_S", 0)


async def test_loaded_models_from_each_upstream_kind(fake_port, monkeypatch):
    monkeypatch.setenv("OMLX_API_KEY", "omlx-key")
    base = f"http://127.0.0.1:{fake_port}"
    ups = {"llama": {"base_url": base, "health_path": "/health", "kind": "llama-router"},
           "unsloth": {"base_url": base, "health_path": "/api/settings/systemone", "kind": "unsloth"},
           "omlx": {"base_url": base, "health_path": "/health", "kind": "omlx", "token_env": "OMLX_API_KEY"},
           "plain": {"base_url": base, "health_path": "/health"}}
    models = {"kev-gguf": {"backend": "systemone_http", "upstream": "llama", "upstream_model": "kev-latest"},
              "kev-4b": {"backend": "systemone_http", "upstream": "unsloth", "upstream_model": "kev-latest"},
              "clef-omlx": {"backend": "systemone_http", "upstream": "omlx", "upstream_model": "kev-latest",
                            "large": True},
              "other": {"backend": "systemone_http", "upstream": "plain"}}
    async with client(app_for(ups, models)) as c:
        s = (await c.get("/admin/api/status")).json()
    u = s["upstreams"]
    assert all(x["state"] == "up" and x["healthy"] for x in u.values())
    assert u["llama"]["loaded"]["models"] == [{"id": "kev-latest", "state": "loaded", "name": "kev-gguf"},
                                              {"id": "big-one", "state": "loading"}]
    assert u["unsloth"]["loaded"]["models"][0] == {"id": "kev-latest", "state": "loaded", "backend": "mlx",
                                                   "device": "mps", "name": "kev-4b"}
    assert u["omlx"]["loaded"]["models"] == [{"id": "kev-latest", "state": "loaded", "pinned": True,
                                              "name": "clef-omlx"}]
    assert u["omlx"]["token_env"] == "OMLX_API_KEY" and u["omlx"]["token_set"] is True
    assert "loaded" not in u["plain"]                      # no `kind`: not asked
    assert u["omlx"]["ui_url"] == f"{base}/admin" and u["plain"]["ui_url"] is None
    assert s["large_model"] == {"resident": None, "last_eviction": None}
    assert {m["name"]: m["upstream"] for m in s["models"]}["kev-4b"] == "unsloth"


async def test_upstream_error_is_reported_not_raised(fake_port, monkeypatch):
    monkeypatch.delenv("OMLX_API_KEY", raising=False)
    base = f"http://127.0.0.1:{fake_port}"
    ups = {"omlx": {"base_url": base, "health_path": "/health", "kind": "omlx", "token_env": "OMLX_API_KEY"}}
    async with client(app_for(ups, {"m": {"backend": "systemone_http", "upstream": "omlx"}})) as c:
        s = (await c.get("/admin/api/status")).json()
    assert s["upstreams"]["omlx"]["loaded"] == {"error": "HTTP 401 from /v1/models/status"}
    assert s["upstreams"]["omlx"]["token_set"] is False


async def test_states_without_a_server_and_status_never_launches():
    port = free_port()
    ups = {"launchable": {"base_url": f"http://127.0.0.1:{port}", "kind": "llama-router",
                          "launch": {"command": [sys.executable, FAKE, str(port)]}},
           "gone": {"base_url": f"http://127.0.0.1:{free_port()}"}}
    models = {"a": {"backend": "systemone_http", "upstream": "launchable"},
              "b": {"backend": "systemone_http", "upstream": "gone"}}
    app = app_for(ups, models)
    async with client(app) as c:
        s = (await c.get("/admin/api/status")).json()
    assert s["upstreams"]["launchable"]["state"] == "stopped" and "loaded" not in s["upstreams"]["launchable"]
    assert s["upstreams"]["gone"]["state"] == "down"
    assert app.state.upstreams["launchable"].proc is None  # reading status launched nothing


async def test_probe_results_are_cached_briefly(fake_port, monkeypatch):
    monkeypatch.setattr(status_mod, "MIN_PROBE_INTERVAL_S", 60)
    ups = {"plain": {"base_url": f"http://127.0.0.1:{fake_port}", "health_path": "/health"}}
    async with client(app_for(ups, {"m": {"backend": "systemone_http", "upstream": "plain"}})) as c:
        a = (await c.get("/admin/api/status")).json()
        time.sleep(0.01)
        b = (await c.get("/admin/api/status")).json()
    assert a["time"] == b["time"]


async def test_partial_renders_and_needs_a_session(fake_port, monkeypatch):
    monkeypatch.setenv("OMLX_API_KEY", "omlx-key")
    ups = {"omlx": {"base_url": f"http://127.0.0.1:{fake_port}", "health_path": "/health", "kind": "omlx",
                    "token_env": "OMLX_API_KEY"}}
    models = {"clef-omlx": {"backend": "systemone_http", "upstream": "omlx", "upstream_model": "kev-latest"}}
    async with client(app_for(ups, models)) as c:
        html = (await c.get("/ui/partials/status")).text
        assert "clef-omlx" in html and 'class="badge up"' in html and "omlx-key" not in html
    async with client(app_for(ups, models, api_key="k")) as c:
        r = await c.get("/ui/partials/status")
        assert r.status_code == 401 and "clef-omlx" not in r.text
        assert (await c.get("/admin/api/status")).status_code == 401


async def test_queued_readers_reuse_a_slow_probe_round(monkeypatch):
    """A round slower than MIN_PROBE_INTERVAL_S is shared by readers waiting on it, not repeated (Codex, PR 30)."""
    import asyncio
    monkeypatch.setattr(status_mod, "MIN_PROBE_INTERVAL_S", 0.2)
    app = app_for({"slow": {"base_url": "http://127.0.0.1:1"}},
                  {"m": {"backend": "systemone_http", "upstream": "slow"}})
    reader = app.state.status
    calls = 0

    async def slow_upstream(up):
        nonlocal calls
        calls += 1
        await asyncio.sleep(0.3)                           # longer than the cache lifetime
        return {"state": "down"}
    monkeypatch.setattr(reader, "_upstream", slow_upstream)
    a, b = await asyncio.gather(reader.read(), reader.read())
    assert calls == 1 and a is b
