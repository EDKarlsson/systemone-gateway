"""The one-large-model rule (SPEC 3.3). Every upstream here is tests/fake_upstream.py, not a real model."""
import asyncio
import sys

import httpx

from test_gateway import FAKE, REQ, client_for, free_port
from systemone_gateway.app import create_app
from systemone_gateway.config import Config


def launched(port: int) -> dict:
    return {"base_url": f"http://127.0.0.1:{port}",
            "launch": {"command": [sys.executable, FAKE, str(port)], "startup_timeout_s": 20}}


def app_for(upstreams: dict, models: dict):
    return create_app(Config.model_validate({"upstreams": upstreams, "models": models}), api_key="")


async def ask(c, model, state=None):
    r = await c.post("/v1/systemone", json={**REQ, "model": model, **({"state": state} if state else {})})
    assert r.status_code == 200, r.text
    return r


async def test_switching_large_models_stops_the_previous_upstream():
    pa, pb, ps = free_port(), free_port(), free_port()
    app = app_for({"a": launched(pa), "b": launched(pb), "s": launched(ps)}, {
        "big-a": {"backend": "systemone_http", "upstream": "a", "large": True},
        "big-b": {"backend": "systemone_http", "upstream": "b", "large": True},
        "small": {"backend": "systemone_http", "upstream": "s"},
    })
    ups = app.state.upstreams
    async with app.router.lifespan_context(app):
        async with await client_for(app) as c:
            await ask(c, "big-a")
            await ask(c, "small")
            proc_a = ups["a"].proc
            assert proc_a.returncode is None
            await ask(c, "big-b")
            assert proc_a.returncode is not None and ups["a"].proc is None   # a stopped before b answered
            assert ups["s"].proc.returncode is None                          # small models are never touched
            info = (await c.get("/v1/models")).json()
            status = {m["name"]: m["status"] for m in info["models"]}
            assert status == {"big-a": "stopped", "big-b": "ready", "small": "ready"}
            assert info["large_model"]["resident"] == "big-b"
            assert info["large_model"]["last_eviction"]["how"] == "stopped upstream"
            assert [m.get("large", False) for m in info["models"]] == [True, True, False]
            await ask(c, "big-a")                                            # and back: relaunched, b stopped
            assert ups["a"].proc.returncode is None and ups["b"].proc is None


async def test_switch_waits_for_running_requests():
    pa, pb = free_port(), free_port()
    app = app_for({"a": launched(pa), "b": launched(pb)}, {
        "big-a": {"backend": "systemone_http", "upstream": "a", "large": True},
        "big-b": {"backend": "systemone_http", "upstream": "b", "large": True},
    })
    async with app.router.lifespan_context(app):
        async with await client_for(app) as c:
            await ask(c, "big-a")
            slow = asyncio.create_task(ask(c, "big-a", state="sleep:1.5"))
            await asyncio.sleep(0.3)
            await ask(c, "big-b")
            assert slow.done()                       # big-a's answer arrived before it was stopped
            assert (await slow).json()["answers"]


async def test_unload_path_frees_one_model_and_keeps_the_server():
    port = free_port()
    up = {**launched(port), "unload_path": "/models/unload?wait=1"}
    app = app_for({"router": up}, {
        "big-a": {"backend": "systemone_http", "upstream": "router", "upstream_model": "a.gguf", "large": True},
        "big-b": {"backend": "systemone_http", "upstream": "router", "large": True},
    })
    async with app.router.lifespan_context(app):
        async with await client_for(app) as c:
            await ask(c, "big-a")
            pid = app.state.upstreams["router"].proc.pid
            await ask(c, "big-b")
            assert app.state.upstreams["router"].proc.pid == pid             # same server, not restarted
            r = httpx.get(f"http://127.0.0.1:{port}/unloaded")
            assert r.json()["unloaded"] == ["a.gguf"]                        # the upstream's name for it
            info = (await c.get("/v1/models")).json()
            assert info["large_model"]["last_eviction"]["how"] == "unloaded"


async def test_unload_path_with_model_in_the_url():
    port = free_port()
    up = {**launched(port), "unload_path": "/v1/models/{model}/unload"}             # oMLX's route
    app = app_for({"omlx": up}, {
        "big-a": {"backend": "systemone_http", "upstream": "omlx", "upstream_model": "org--clef/4bit", "large": True},
        "big-b": {"backend": "systemone_http", "upstream": "omlx", "large": True},
    })
    async with app.router.lifespan_context(app):
        async with await client_for(app) as c:
            await ask(c, "big-a")
            await ask(c, "big-b")
            r = httpx.get(f"http://127.0.0.1:{port}/unloaded")
            assert r.json()["unloaded"] == ["org--clef/4bit"]                 # quoted into the path, read back whole
            assert (await c.get("/v1/models")).json()["large_model"]["last_eviction"]["how"] == "unloaded"


async def test_unload_of_a_model_the_upstream_already_freed_counts_as_done():
    port = free_port()
    up = {**launched(port), "unload_path": "/v1/models/{model}/unload"}
    app = app_for({"omlx": up}, {
        "big-a": {"backend": "systemone_http", "upstream": "omlx", "upstream_model": "gone-already", "large": True},
        "big-b": {"backend": "systemone_http", "upstream": "omlx", "large": True},
    })
    async with app.router.lifespan_context(app):
        async with await client_for(app) as c:
            await ask(c, "big-a")
            await ask(c, "big-b")
            assert (await c.get("/v1/models")).json()["large_model"]["last_eviction"]["how"] == "unloaded"


async def test_server_not_started_by_gateway_is_left_running_with_a_warning(caplog):
    pa, pb = free_port(), free_port()
    hand = await asyncio.create_subprocess_exec(sys.executable, FAKE, str(pa))   # like Unsloth, started by hand
    try:
        for _ in range(50):
            try:
                httpx.get(f"http://127.0.0.1:{pa}/v1/models")
                break
            except httpx.HTTPError:
                await asyncio.sleep(0.1)
        app = app_for({"a": {"base_url": f"http://127.0.0.1:{pa}"}, "b": launched(pb)}, {
            "big-a": {"backend": "systemone_http", "upstream": "a", "large": True},
            "big-b": {"backend": "systemone_http", "upstream": "b", "large": True},
        })
        async with app.router.lifespan_context(app):
            async with await client_for(app) as c:
                await ask(c, "big-a")
                await ask(c, "big-b")
                assert hand.returncode is None
                assert (await c.get("/v1/models")).json()["large_model"]["last_eviction"]["how"] == "not freed"
        assert any("cannot free big-a" in r.message for r in caplog.records)
    finally:
        hand.terminate()
        await hand.wait()


async def test_no_large_models_means_no_change_to_models_listing():
    app = app_for({}, {"mock": {"backend": "mock"}})
    async with app.router.lifespan_context(app):
        async with await client_for(app) as c:
            assert "large_model" not in (await c.get("/v1/models")).json()


async def test_large_models_on_one_upstream_without_unload_path_are_left_to_it():
    port = free_port()
    app = app_for({"unsloth": launched(port)}, {
        "clef": {"backend": "systemone_http", "upstream": "unsloth", "large": True},
        "other-big": {"backend": "systemone_http", "upstream": "unsloth", "large": True},
    })
    async with app.router.lifespan_context(app):
        async with await client_for(app) as c:
            await ask(c, "clef")
            pid = app.state.upstreams["unsloth"].proc.pid
            await ask(c, "other-big")
            assert app.state.upstreams["unsloth"].proc.pid == pid
            assert (await c.get("/v1/models")).json()["large_model"]["last_eviction"]["how"] == "left to upstream"
