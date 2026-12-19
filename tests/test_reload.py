"""Reload models.yaml without a restart (issue #22). Upstreams are tests/fake_upstream.py, not models."""
import asyncio
import os
import signal
import sys

import httpx
import pytest
import yaml

from test_control import Client
from test_gateway import FAKE, REQ, free_port
from systemone_gateway.app import create_app
from systemone_gateway.backends import build_all
from systemone_gateway.config import load


def launched(port: int) -> dict:
    return {"base_url": f"http://127.0.0.1:{port}",
            "launch": {"command": [sys.executable, FAKE, str(port)], "startup_timeout_s": 20}}


def write(path, models, upstreams=None, **server):
    path.write_text(yaml.safe_dump({"server": {"log_dir": "", **server}, "upstreams": upstreams or {},
                                    "models": models}))


def app_from(path):
    return create_app(load(path), api_key="", config_path=str(path))


async def ask(c, model, **extra):
    return await c.c.post("/v1/systemone", json={**REQ, "model": model, **extra})


async def test_added_model_answers_and_removed_model_is_404(tmp_path):
    f = tmp_path / "models.yaml"
    write(f, {"a": {"backend": "mock"}})
    app = app_from(f)
    async with app.router.lifespan_context(app):
        async with Client(app) as c:
            assert (await ask(c, "b")).status_code == 404
            write(f, {"b": {"backend": "mock"}}, default_model="b")
            r = await c.act("/admin/api/reload")
            assert r.status_code == 200, r.text
            assert r.json()["models"] == {"added": ["b"], "removed": ["a"], "changed": []}
            assert r.json()["restart_needed"] == []
            assert (await ask(c, "b")).status_code == 200
            assert (await ask(c, "a")).status_code == 404
            models = (await c.get("/v1/models")).json()
            assert [m["name"] for m in models["models"]] == ["b"] and models["default_model"] == "b"
            assert "b" in (await c.get("/admin/api/info")).text


@pytest.mark.parametrize("bad", ["models: [", "models: {}", "models:\n  x: {backend: nope}",
                                 "server: {default_model: zz}\nmodels:\n  x: {backend: mock}"])
async def test_bad_file_leaves_running_config(tmp_path, bad):
    f = tmp_path / "models.yaml"
    write(f, {"a": {"backend": "mock"}})
    app = app_from(f)
    async with app.router.lifespan_context(app):
        async with Client(app) as c:
            f.write_text(bad)
            r = await c.act("/admin/api/reload")
            assert r.status_code == 422 and str(f) in r.json()["detail"]
            assert list(app.state.registry) == ["a"]
            assert (await ask(c, "a")).status_code == 200


async def test_missing_file_is_422_and_no_file_is_409(tmp_path):
    f = tmp_path / "models.yaml"
    write(f, {"a": {"backend": "mock"}})
    app = app_from(f)
    async with app.router.lifespan_context(app):
        async with Client(app) as c:
            f.unlink()
            assert (await c.act("/admin/api/reload")).status_code == 422
    app = create_app(load_from(tmp_path), api_key="")
    async with app.router.lifespan_context(app):
        async with Client(app) as c:
            assert (await c.act("/admin/api/reload")).status_code == 409


def load_from(tmp_path):
    g = tmp_path / "other.yaml"
    write(g, {"a": {"backend": "mock"}})
    return load(g)


async def test_unchanged_launched_upstream_keeps_its_pid(tmp_path):
    port = free_port()
    f = tmp_path / "models.yaml"
    write(f, {"m": {"backend": "systemone_http", "upstream": "u"}}, {"u": launched(port)})
    app = app_from(f)
    async with app.router.lifespan_context(app):
        async with Client(app) as c:
            assert (await ask(c, "m")).status_code == 200
            up = app.state.upstreams["u"]
            pid = up.proc.pid
            # a second model on the same upstream, and an edit to the first that does not touch the upstream
            write(f, {"m": {"backend": "systemone_http", "upstream": "u", "description": "edited"},
                      "m2": {"backend": "systemone_http", "upstream": "u"}}, {"u": launched(port)})
            r = await c.act("/admin/api/reload")
            assert r.status_code == 200, r.text
            assert r.json()["models"] == {"added": ["m2"], "removed": [], "changed": ["m"]}
            assert r.json()["upstreams"] == {"added": [], "removed": [], "changed": [], "stopped": []}
            assert app.state.upstreams["u"] is up and up.proc.pid == pid and up.proc.returncode is None
            assert app.state.registry["m"].status == "ready"
            assert app.state.registry["m2"].status == "ready"     # its upstream is already up
            assert (await ask(c, "m2")).status_code == 200
            assert up.proc.pid == pid


async def test_removed_launched_upstream_stops_after_running_request(tmp_path):
    pu, pv = free_port(), free_port()
    f = tmp_path / "models.yaml"
    write(f, {"m": {"backend": "systemone_http", "upstream": "u"}}, {"u": launched(pu)})
    app = app_from(f)
    async with app.router.lifespan_context(app):
        async with Client(app) as c:
            assert (await ask(c, "m")).status_code == 200
            old = app.state.upstreams["u"]
            proc = old.proc
            slow = asyncio.create_task(ask(c, "m", state="sleep:1.5"))
            for _ in range(100):
                if app.state.gate.busy(old):
                    break
                await asyncio.sleep(0.05)
            write(f, {"n": {"backend": "systemone_http", "upstream": "v"}}, {"v": launched(pv)})
            r = await c.act("/admin/api/reload")
            assert r.status_code == 200, r.text
            assert slow.done() and (await slow).status_code == 200     # finished before the upstream stopped
            assert r.json()["upstreams"] == {"added": ["v"], "removed": ["u"], "changed": [], "stopped": ["u"]}
            assert proc.returncode is not None and old.retired
            assert (await ask(c, "m")).status_code == 404
            assert (await ask(c, "n")).status_code == 200


async def test_changed_upstream_is_replaced_and_old_one_does_not_relaunch(tmp_path):
    port = free_port()
    f = tmp_path / "models.yaml"
    write(f, {"m": {"backend": "systemone_http", "upstream": "u"}}, {"u": launched(port)})
    app = app_from(f)
    async with app.router.lifespan_context(app):
        async with Client(app) as c:
            assert (await ask(c, "m")).status_code == 200
            old = app.state.upstreams["u"]
            changed = {**launched(port), "health_path": "/health"}
            write(f, {"m": {"backend": "systemone_http", "upstream": "u"}}, {"u": changed})
            r = await c.act("/admin/api/reload")
            assert r.json()["upstreams"] == {"added": [], "removed": [], "changed": ["u"], "stopped": ["u"]}
            assert old.proc is None and app.state.upstreams["u"] is not old
            with pytest.raises(Exception, match="config reload"):
                await old.ensure()
            assert (await ask(c, "m")).status_code == 200          # the new upstream launches on demand
            assert app.state.upstreams["u"].proc.returncode is None


async def test_removed_resident_large_model_is_freed(tmp_path):
    port = free_port()
    f = tmp_path / "models.yaml"
    ups = {"r": {"base_url": f"http://127.0.0.1:{port}", "unload_path": "/models/unload"}}
    write(f, {"big": {"backend": "systemone_http", "upstream": "r", "large": True}}, ups)
    p = await asyncio.create_subprocess_exec(sys.executable, FAKE, str(port))
    try:
        for _ in range(50):
            try:
                httpx.get(f"http://127.0.0.1:{port}/v1/models")
                break
            except httpx.HTTPError:
                await asyncio.sleep(0.1)
        app = app_from(f)
        async with app.router.lifespan_context(app):
            async with Client(app) as c:
                assert (await ask(c, "big")).status_code == 200
                assert app.state.gate.resident == "big"
                write(f, {"small": {"backend": "systemone_http", "upstream": "r"}}, ups)
                r = await c.act("/admin/api/reload")
                assert r.json()["freed"] == {"model": "big", "how": "unloaded"}
                assert app.state.gate.resident is None
                assert httpx.get(f"http://127.0.0.1:{port}/unloaded").json() == {"unloaded": ["big"]}
                assert r.json()["upstreams"]["stopped"] == []           # started by hand: never stopped
    finally:
        p.terminate()
        await p.wait()


async def test_reload_needs_csrf_and_reports_server_settings_needing_restart(tmp_path):
    f = tmp_path / "models.yaml"
    write(f, {"a": {"backend": "mock"}})
    app = app_from(f)
    async with app.router.lifespan_context(app):
        async with Client(app) as c:
            assert (await c.c.post("/admin/api/reload")).status_code == 403
            write(f, {"a": {"backend": "mock"}}, port=9999, keep_request_bodies=True)
            r = await c.act("/admin/api/reload")
            assert r.json()["restart_needed"] == ["port"]
            assert app.state.recent.keep_bodies is True
            r = await c.act("/ui/actions/reload")
            assert r.status_code == 200 and "restart to apply server.port" in r.text
            assert 'hx-post="/ui/actions/reload"' in (await c.get("/ui/config")).text


@pytest.mark.skipif(not hasattr(signal, "SIGHUP"), reason="POSIX only")
async def test_sighup_reloads(tmp_path):
    f = tmp_path / "models.yaml"
    write(f, {"a": {"backend": "mock"}})
    app = app_from(f)
    async with app.router.lifespan_context(app):
        write(f, {"b": {"backend": "mock"}})
        os.kill(os.getpid(), signal.SIGHUP)
        for _ in range(100):
            if "b" in app.state.registry:
                break
            await asyncio.sleep(0.02)
        assert list(app.state.registry) == ["b"]


async def test_large_request_queued_across_a_reload_is_refused(tmp_path):
    """A large-model request waiting for the switch lock when a reload replaces its model gets 503; it must not
    start the old backend or mark the model resident."""
    f = tmp_path / "models.yaml"
    write(f, {"big": {"backend": "mock", "large": True}})
    app = app_from(f)
    gate = app.state.gate
    async with app.router.lifespan_context(app):
        async with Client(app) as c:
            async with gate._switch:                  # stands in for a reload that holds the lock
                queued = asyncio.create_task(ask(c, "big"))
                await asyncio.sleep(0.1)
                write(f, {"big": {"backend": "mock", "large": True, "description": "edited"}})
                new_reg, _ = build_all(load(f))
                app.state.registry["big"] = new_reg["big"]
            r = await queued
            assert r.status_code == 503 and "config reload" in r.text
            assert gate.resident is None
            assert (await ask(c, "big")).status_code == 200       # the next request uses the new backend
            assert gate.resident == "big"


async def test_replacement_at_same_address_waits_for_the_old_process_to_stop(tmp_path):
    """A changed upstream keeps its address: while the old process drains a running request, a new request must
    not adopt it (it is about to be stopped). It waits, then the replacement launches its own process."""
    port = free_port()
    f = tmp_path / "models.yaml"
    write(f, {"m": {"backend": "systemone_http", "upstream": "u"}}, {"u": launched(port)})
    app = app_from(f)
    async with app.router.lifespan_context(app):
        async with Client(app) as c:
            assert (await ask(c, "m")).status_code == 200
            old = app.state.upstreams["u"]
            old_proc = old.proc
            slow = asyncio.create_task(ask(c, "m", state="sleep:1.5"))
            for _ in range(100):
                if app.state.gate.busy(old):
                    break
                await asyncio.sleep(0.05)
            write(f, {"m": {"backend": "systemone_http", "upstream": "u"}},
                  {"u": {**launched(port), "health_path": "/health"}})
            reload = asyncio.create_task(c.act("/admin/api/reload"))
            for _ in range(100):
                if app.state.upstreams["u"] is not old:
                    break
                await asyncio.sleep(0.02)
            new = app.state.upstreams["u"]
            assert new is not old and not slow.done()
            r = await ask(c, "m")                     # waits for the old process to be stopped, then launches
            assert r.status_code == 200
            assert (await slow).status_code == 200 and (await reload).status_code == 200
            assert old_proc.returncode is not None
            assert new.proc is not None and new.proc.pid != old_proc.pid and new.proc.returncode is None


async def test_second_reload_waits_for_a_drain_left_by_a_cancelled_reload(tmp_path):
    """Reload 1 replaces A with B and is cancelled while A drains a request; reload 2 replaces B with C. C must
    still wait for A to be stopped, not adopt A's process (which would then be stopped under C's requests)."""
    from systemone_gateway.reload import reload as do_reload
    port = free_port()
    f = tmp_path / "models.yaml"
    write(f, {"m": {"backend": "systemone_http", "upstream": "u"}}, {"u": launched(port)})
    app = app_from(f)
    async with app.router.lifespan_context(app):
        async with Client(app) as c:
            assert (await ask(c, "m")).status_code == 200
            a = app.state.upstreams["u"]
            a_proc = a.proc
            slow = asyncio.create_task(ask(c, "m", state="sleep:1.5"))
            for _ in range(100):
                if app.state.gate.busy(a):
                    break
                await asyncio.sleep(0.05)
            write(f, {"m": {"backend": "systemone_http", "upstream": "u"}},
                  {"u": {**launched(port), "health_path": "/health"}})
            first = asyncio.create_task(do_reload(app))
            for _ in range(100):
                if app.state.upstreams["u"] is not a:
                    break
                await asyncio.sleep(0.02)
            assert app.state.upstreams["u"] is not a
            first.cancel()                            # A keeps draining in its shielded retirement task
            with pytest.raises(asyncio.CancelledError):
                await first
            write(f, {"m": {"backend": "systemone_http", "upstream": "u"}},
                  {"u": {**launched(port), "health_path": "/health", "request_timeout_s": 301}})
            await do_reload(app)
            cu = app.state.upstreams["u"]
            r = await ask(c, "m")                     # waits for A to be stopped, then launches its own process
            assert r.status_code == 200 and (await slow).status_code == 200
            assert a_proc.returncode is not None
            assert cu.proc is not None and cu.proc.pid != a_proc.pid and cu.proc.returncode is None


async def test_reload_refused_when_the_resident_large_model_cannot_be_unloaded(tmp_path):
    port = free_port()
    f = tmp_path / "models.yaml"
    ups = {"r": {"base_url": f"http://127.0.0.1:{port}", "unload_path": "/models/unload"}}
    write(f, {"big": {"backend": "systemone_http", "upstream": "r", "large": True}}, ups)
    p = await asyncio.create_subprocess_exec(sys.executable, FAKE, str(port))
    try:
        for _ in range(50):
            try:
                httpx.get(f"http://127.0.0.1:{port}/v1/models")
                break
            except httpx.HTTPError:
                await asyncio.sleep(0.1)
        app = app_from(f)
        async with app.router.lifespan_context(app):
            async with Client(app) as c:
                assert (await ask(c, "big")).status_code == 200
                before = app.state.registry["big"]
                p.terminate()                         # the unload request will fail
                await p.wait()
                write(f, {"big": {"backend": "systemone_http", "upstream": "r", "large": True,
                                  "upstream_model": "other"}}, ups)
                r = await c.act("/admin/api/reload")
                assert r.status_code == 502 and "running config unchanged" in r.json()["detail"]
                assert app.state.registry["big"] is before and app.state.gate.resident == "big"
    finally:
        if p.returncode is None:
            p.terminate()
            await p.wait()


async def test_new_upstream_keeps_running_log_dir_off(tmp_path):
    """log_dir is read once at start: with file logging off, an upstream added by a reload logs nowhere even if
    the file now names a log_dir (which is reported under restart_needed)."""
    f = tmp_path / "models.yaml"
    write(f, {"a": {"backend": "mock"}}, log_dir=None)    # null: file logging off
    app = app_from(f)
    async with app.router.lifespan_context(app):
        async with Client(app) as c:
            f.write_text(yaml.safe_dump({"server": {"log_dir": str(tmp_path / "logs")}, "models": {
                "m": {"backend": "systemone_http", "base_url": "http://127.0.0.1:9"}}}))
            r = await c.act("/admin/api/reload")
            assert r.json()["restart_needed"] == ["log_dir"]
            assert app.state.upstreams["model:m"].log_path is None


async def test_retired_upstream_is_dropped_from_gate_and_reload_refused_after_shutdown(tmp_path):
    from systemone_gateway.reload import ReloadError, reload
    port = free_port()
    f = tmp_path / "models.yaml"
    write(f, {"m": {"backend": "systemone_http", "upstream": "u"}}, {"u": launched(port)})
    app = app_from(f)
    async with app.router.lifespan_context(app):
        async with Client(app) as c:
            assert (await ask(c, "m")).status_code == 200
            old = app.state.upstreams["u"]
            assert old in app.state.gate._busy
            write(f, {"a": {"backend": "mock"}})
            assert (await c.act("/admin/api/reload")).status_code == 200
            assert old not in app.state.gate._busy and old not in app.state.gate._idle
    with pytest.raises(ReloadError) as e:
        await reload(app)
    assert e.value.status == 503


async def test_admin_unload_queued_across_a_reload_that_removes_the_model_is_404(tmp_path):
    f = tmp_path / "models.yaml"
    write(f, {"big": {"backend": "mock", "large": True}, "a": {"backend": "mock"}})
    app = app_from(f)
    gate = app.state.gate
    async with app.router.lifespan_context(app):
        async with Client(app) as c:
            async with gate._switch:                  # stands in for a reload that holds the lock
                queued = asyncio.create_task(c.act("/admin/api/models/big/unload"))
                await asyncio.sleep(0.1)
                del app.state.registry["big"]         # what the reload's swap does to a removed model
            r = await queued
            assert r.status_code == 404 and "config reload" in r.text


async def test_loaded_model_that_becomes_large_is_freed(tmp_path):
    port = free_port()
    f = tmp_path / "models.yaml"
    ups = {"r": {"base_url": f"http://127.0.0.1:{port}", "unload_path": "/models/unload"}}
    write(f, {"a": {"backend": "systemone_http", "upstream": "r"}}, ups)
    p = await asyncio.create_subprocess_exec(sys.executable, FAKE, str(port))
    try:
        for _ in range(50):
            try:
                httpx.get(f"http://127.0.0.1:{port}/v1/models")
                break
            except httpx.HTTPError:
                await asyncio.sleep(0.1)
        app = app_from(f)
        async with app.router.lifespan_context(app):
            async with Client(app) as c:
                assert (await ask(c, "a")).status_code == 200          # loaded while small
                write(f, {"a": {"backend": "systemone_http", "upstream": "r", "large": True}}, ups)
                assert (await c.act("/admin/api/reload")).status_code == 200
                assert httpx.get(f"http://127.0.0.1:{port}/unloaded").json() == {"unloaded": ["a"]}
                assert app.state.gate.resident is None
    finally:
        p.terminate()
        await p.wait()


async def test_reload_waits_for_an_admin_start_of_an_upstream_it_retires(tmp_path):
    port = free_port()
    f = tmp_path / "models.yaml"
    slow = {"base_url": f"http://127.0.0.1:{port}", "launch": {
        "command": [sys.executable, FAKE, str(port), "--slow-start", "1"], "startup_timeout_s": 20}}
    write(f, {"m": {"backend": "systemone_http", "upstream": "u"}}, {"u": slow})
    app = app_from(f)
    async with app.router.lifespan_context(app):
        async with Client(app) as c:
            up = app.state.upstreams["u"]
            start = asyncio.create_task(c.act("/admin/api/upstreams/u/start"))
            for _ in range(100):
                if app.state.gate.busy(up):
                    break
                await asyncio.sleep(0.02)
            assert app.state.gate.busy(up)
            write(f, {"a": {"backend": "mock"}})
            r = await c.act("/admin/api/reload")
            assert r.status_code == 200 and r.json()["upstreams"]["removed"] == ["u"]
            assert r.json()["upstreams"]["stopped"] == ["u"]           # the process that start launched
            assert (await start).status_code == 200                   # finished, not cut off with a 500
            assert up.proc is None and up.retired


async def hand_started(port):
    p = await asyncio.create_subprocess_exec(sys.executable, FAKE, str(port))
    for _ in range(50):
        try:
            httpx.get(f"http://127.0.0.1:{port}/v1/models")
            return p
        except httpx.HTTPError:
            await asyncio.sleep(0.1)
    raise RuntimeError("fake upstream did not start")


async def test_reload_refused_when_resident_cannot_be_freed_at_all(tmp_path):
    """Hand-started upstream, no unload_path: the gateway cannot free the resident, so removing it is refused
    (409) rather than forgetting a model that stays in memory."""
    port = free_port()
    f = tmp_path / "models.yaml"
    ups = {"r": {"base_url": f"http://127.0.0.1:{port}"}}
    write(f, {"big": {"backend": "systemone_http", "upstream": "r", "large": True}}, ups)
    p = await hand_started(port)
    try:
        app = app_from(f)
        async with app.router.lifespan_context(app):
            async with Client(app) as c:
                assert (await ask(c, "big")).status_code == 200
                write(f, {"a": {"backend": "mock"}})
                r = await c.act("/admin/api/reload")
                assert r.status_code == 409 and "own UI" in r.json()["detail"]
                assert list(app.state.registry) == ["big"] and app.state.gate.resident == "big"
    finally:
        p.terminate()
        await p.wait()


async def test_changed_hand_started_upstream_does_not_wait_for_old_requests(tmp_path):
    port = free_port()
    f = tmp_path / "models.yaml"
    up = {"base_url": f"http://127.0.0.1:{port}"}
    write(f, {"m": {"backend": "systemone_http", "upstream": "u"}}, {"u": up})
    p = await hand_started(port)
    try:
        app = app_from(f)
        async with app.router.lifespan_context(app):
            async with Client(app) as c:
                slow = asyncio.create_task(ask(c, "m", state="sleep:2"))
                await asyncio.sleep(0.3)
                write(f, {"m": {"backend": "systemone_http", "upstream": "u"}}, {"u": {**up, "request_timeout_s": 60}})
                reload = asyncio.create_task(c.act("/admin/api/reload"))
                for _ in range(100):
                    if app.state.upstreams["u"].cfg.request_timeout_s == 60:
                        break
                    await asyncio.sleep(0.02)
                r = await asyncio.wait_for(ask(c, "m"), 1.5)      # not held until the slow request ends
                assert r.status_code == 200 and not slow.done()
                assert (await slow).status_code == 200 and (await reload).status_code == 200
    finally:
        p.terminate()
        await p.wait()


async def test_changed_resident_reports_stopped_after_it_is_freed(tmp_path):
    port = free_port()
    f = tmp_path / "models.yaml"
    ups = {"r": {"base_url": f"http://127.0.0.1:{port}", "unload_path": "/models/unload"}}
    write(f, {"big": {"backend": "systemone_http", "upstream": "r", "large": True}}, ups)
    p = await hand_started(port)
    try:
        app = app_from(f)
        async with app.router.lifespan_context(app):
            async with Client(app) as c:
                assert (await ask(c, "big")).status_code == 200
                write(f, {"big": {"backend": "systemone_http", "upstream": "r", "large": True,
                                  "upstream_model": "big-v2"}}, ups)
                assert (await c.act("/admin/api/reload")).status_code == 200
                assert app.state.registry["big"].status == "stopped"     # unloaded, not "ready"
    finally:
        p.terminate()
        await p.wait()


def test_turning_body_capture_off_drops_kept_bodies():
    from systemone_gateway.recent import RecentRequests
    r = RecentRequests(keep_bodies=True)
    r.record("m", 200, 1.0, "id1", body={"state": "secret"})
    r.set_keep_bodies(False)
    r.set_keep_bodies(True)
    assert r.list()[0]["body"] is None


async def test_model_that_becomes_large_mid_first_load_is_freed(tmp_path):
    """A small model still loading for its first request (status "starting") when it becomes large is freed too;
    _free drains that request first, so the load cannot finish untracked after the swap."""
    port = free_port()
    f = tmp_path / "models.yaml"
    ups = {"r": {"base_url": f"http://127.0.0.1:{port}", "unload_path": "/models/unload"}}
    write(f, {"a": {"backend": "systemone_http", "upstream": "r"}}, ups)
    p = await asyncio.create_subprocess_exec(sys.executable, FAKE, str(port))
    try:
        for _ in range(50):
            try:
                httpx.get(f"http://127.0.0.1:{port}/v1/models")
                break
            except httpx.HTTPError:
                await asyncio.sleep(0.1)
        app = app_from(f)
        async with app.router.lifespan_context(app):
            async with Client(app) as c:
                app.state.registry["a"].status = "starting"
                write(f, {"a": {"backend": "systemone_http", "upstream": "r", "large": True}}, ups)
                assert (await c.act("/admin/api/reload")).status_code == 200
                assert httpx.get(f"http://127.0.0.1:{port}/unloaded").json() == {"unloaded": ["a"]}
    finally:
        p.terminate()
        await p.wait()


def test_same_address_ignores_host_case_and_default_port():
    from systemone_gateway.reload import _same_address
    assert _same_address("http://LOCALHOST:8701", "http://localhost:8701/")
    assert _same_address("http://127.0.0.1", "http://127.0.0.1:80")
    assert not _same_address("http://127.0.0.1:8701", "http://127.0.0.1:8702")
    # one listener on port 443, whatever the scheme: a replacement must wait for the old process there
    assert _same_address("http://127.0.0.1:443", "https://127.0.0.1")


def test_same_address_treats_loopback_spellings_as_one_host():
    """A launched upstream retired at 127.0.0.1:8701 and its replacement at localhost:8701 share a listener, so the
    replacement must wait for the old process to stop (issue #41), as the config check already assumes."""
    from systemone_gateway.reload import _same_address
    for url in ("http://localhost:8701", "http://127.0.0.2:8701/", "http://[::1]:8701"):
        assert _same_address("http://127.0.0.1:8701", url)
    assert not _same_address("http://127.0.0.1:8701", "http://10.0.0.5:8701")


async def test_stop_waits_for_children_that_outlive_the_launcher(tmp_path):
    """The launcher exits on SIGTERM at once; its child (the real server, as with llama-server) takes a moment.
    stop() returns only once the whole process group is gone."""
    from systemone_gateway.backends.upstream import Upstream
    from systemone_gateway.config import UpstreamConfig
    pidfile = tmp_path / "child.pid"
    child = ("import signal,time\n"
             "signal.signal(signal.SIGTERM, lambda *a: (time.sleep(0.8), exit(0)))\n"
             "time.sleep(60)\n")
    launcher = ("import subprocess,sys,time\n"
                f"c = subprocess.Popen([sys.executable, '-c', {child!r}])\n"
                f"open({str(pidfile)!r}, 'w').write(str(c.pid))\n"
                "time.sleep(60)\n")
    port = free_port()
    up = Upstream("u", UpstreamConfig(base_url=f"http://127.0.0.1:{port}",
                                      launch={"command": [sys.executable, "-c", launcher]}), log_dir=None)
    up.proc = await asyncio.create_subprocess_exec(sys.executable, "-c", launcher, start_new_session=True)
    for _ in range(100):
        if pidfile.exists() and pidfile.read_text():
            break
        await asyncio.sleep(0.05)
    await asyncio.sleep(0.2)                              # let the child install its handler
    cpid = int(pidfile.read_text())
    await up.close()
    with pytest.raises(ProcessLookupError):
        os.kill(cpid, 0)


async def test_unexpected_error_in_a_sighup_reload_is_logged(tmp_path, monkeypatch, caplog):
    import systemone_gateway.reload as reload_mod
    f = tmp_path / "models.yaml"
    write(f, {"m": {"backend": "mock"}})
    app = app_from(f)

    async def boom(app):
        raise PermissionError("cannot open log")
    async with app.router.lifespan_context(app):
        monkeypatch.setattr(reload_mod, "reload", boom)
        with caplog.at_level("ERROR"):
            os.kill(os.getpid(), signal.SIGHUP)
            for _ in range(50):
                if not app.state.sighup_tasks and "SIGHUP failed" in caplog.text:
                    break
                await asyncio.sleep(0.02)
        assert "config reload on SIGHUP failed" in caplog.text


async def test_requests_for_a_model_becoming_large_wait_while_it_is_freed(tmp_path):
    """While a reload frees a small model that becomes large, a new request for it must not reload it on the small
    path (it would stay loaded outside the rule). It waits, then gets 503 and retries on the new config."""
    port = free_port()
    f = tmp_path / "models.yaml"
    ups = {"r": {"base_url": f"http://127.0.0.1:{port}", "unload_path": "/models/unload"}}
    write(f, {"a": {"backend": "systemone_http", "upstream": "r"}}, ups)
    p = await asyncio.create_subprocess_exec(sys.executable, FAKE, str(port))
    try:
        for _ in range(50):
            try:
                httpx.get(f"http://127.0.0.1:{port}/v1/models")
                break
            except httpx.HTTPError:
                await asyncio.sleep(0.1)
        app = app_from(f)
        async with app.router.lifespan_context(app):
            async with Client(app) as c:
                assert (await ask(c, "a")).status_code == 200          # loaded while small
                gate = app.state.gate
                real_free, in_free, go = gate._free, asyncio.Event(), asyncio.Event()

                async def slow_free(*a, **k):
                    res = await real_free(*a, **k)
                    in_free.set()
                    await go.wait()                                    # the unload is done; the swap is not
                    return res
                gate._free = slow_free
                write(f, {"a": {"backend": "systemone_http", "upstream": "r", "large": True}}, ups)
                reload = asyncio.create_task(c.act("/admin/api/reload"))
                await asyncio.wait_for(in_free.wait(), 10)
                req = asyncio.create_task(ask(c, "a"))
                await asyncio.sleep(0.3)
                assert not req.done()                                  # held, not served on the small path
                go.set()
                assert (await reload).status_code == 200
                assert (await req).status_code == 503
                assert gate.resident is None
                gate._free = real_free
                assert (await ask(c, "a")).status_code == 200          # retried: now loads as the large model
                assert gate.resident == "a"
    finally:
        p.terminate()
        await p.wait()


async def test_first_load_running_when_a_model_becomes_large_is_drained_first(tmp_path):
    """A request that is still starting the model (its upstream's first health probe) when the model becomes large
    must finish before the reload decides whether the model is loaded. Here the upstream has no unload_path and was
    started by hand, so once that load lands the reload is refused (409) instead of publishing an untracked load."""
    port = free_port()
    f = tmp_path / "models.yaml"
    ups = {"r": {"base_url": f"http://127.0.0.1:{port}"}}
    write(f, {"a": {"backend": "systemone_http", "upstream": "r"}}, ups)
    p = await hand_started(port)
    try:
        app = app_from(f)
        async with app.router.lifespan_context(app):
            async with Client(app) as c:
                up = app.state.upstreams["r"]
                real, probing, go = up._healthy, asyncio.Event(), asyncio.Event()

                async def slow_probe():
                    probing.set()
                    await go.wait()
                    return await real()
                up._healthy = slow_probe
                first = asyncio.create_task(ask(c, "a"))
                await asyncio.wait_for(probing.wait(), 10)
                write(f, {"a": {"backend": "systemone_http", "upstream": "r", "large": True}}, ups)
                reload = asyncio.create_task(c.act("/admin/api/reload"))
                await asyncio.sleep(0.3)
                assert not reload.done()                       # waits for the first load
                go.set()
                assert (await first).status_code == 200
                assert (await reload).status_code == 409
                assert not app.state.registry["a"].cfg.large   # nothing changed
    finally:
        p.terminate()
        await p.wait()


async def test_readded_address_waits_for_a_removal_left_draining_by_a_cancelled_reload(tmp_path):
    """Reload 1 removes launched upstream A and is cancelled while A drains; reload 2 adds an upstream at A's address
    back. The new one must wait for A to be stopped, not adopt A's process."""
    from systemone_gateway.reload import reload as do_reload
    port = free_port()
    f = tmp_path / "models.yaml"
    write(f, {"m": {"backend": "systemone_http", "upstream": "u"}}, {"u": launched(port)})
    app = app_from(f)
    async with app.router.lifespan_context(app):
        async with Client(app) as c:
            assert (await ask(c, "m")).status_code == 200
            a = app.state.upstreams["u"]
            a_proc = a.proc
            slow = asyncio.create_task(ask(c, "m", state="sleep:1.5"))
            for _ in range(100):
                if app.state.gate.busy(a):
                    break
                await asyncio.sleep(0.05)
            write(f, {"x": {"backend": "mock"}})
            first = asyncio.create_task(do_reload(app))
            for _ in range(100):
                if "u" not in app.state.upstreams:
                    break
                await asyncio.sleep(0.02)
            first.cancel()
            with pytest.raises(asyncio.CancelledError):
                await first
            write(f, {"m": {"backend": "systemone_http", "upstream": "v"}}, {"v": launched(port)})
            await do_reload(app)
            v = app.state.upstreams["v"]
            assert (await ask(c, "m")).status_code == 200      # waits for A to stop, then launches its own
            assert (await slow).status_code == 200
            assert a_proc.returncode is not None
            assert v.proc is not None and v.proc.pid != a_proc.pid and v.proc.returncode is None


async def test_errored_model_that_becomes_large_is_freed(tmp_path):
    """A model whose last request failed (status "error", e.g. a timeout) may still hold memory: promoting it frees
    it like a ready one."""
    port = free_port()
    f = tmp_path / "models.yaml"
    ups = {"r": {"base_url": f"http://127.0.0.1:{port}", "unload_path": "/models/unload"}}
    write(f, {"a": {"backend": "systemone_http", "upstream": "r"}}, ups)
    p = await hand_started(port)
    try:
        app = app_from(f)
        async with app.router.lifespan_context(app):
            async with Client(app) as c:
                assert (await ask(c, "a")).status_code == 200
                app.state.registry["a"].status = "error"
                write(f, {"a": {"backend": "systemone_http", "upstream": "r", "large": True}}, ups)
                assert (await c.act("/admin/api/reload")).status_code == 200
                assert httpx.get(f"http://127.0.0.1:{port}/unloaded").json() == {"unloaded": ["a"]}
    finally:
        p.terminate()
        await p.wait()


async def test_reload_frees_a_model_started_from_the_dashboard_when_it_becomes_large(tmp_path):
    """Issue #41: starting a one-model upstream from the dashboard marks its model ready, so a reload that makes it
    large frees it instead of skipping it as stopped."""
    port = free_port()
    f = tmp_path / "models.yaml"
    ups = {"u": {"base_url": f"http://127.0.0.1:{port}",
                 "launch": {"command": [sys.executable, FAKE, str(port)], "startup_timeout_s": 20}}}
    write(f, {"m": {"backend": "systemone_http", "upstream": "u"}}, ups)
    app = app_from(f)
    async with app.router.lifespan_context(app):
        async with Client(app) as c:
            up = app.state.upstreams["u"]
            assert (await c.act("/admin/api/upstreams/u/start")).status_code == 200
            proc = up.proc
            assert app.state.registry["m"].status == "ready"
            write(f, {"m": {"backend": "systemone_http", "upstream": "u", "large": True}}, ups)
            assert (await c.act("/admin/api/reload")).status_code == 200
            assert up.proc is None and proc.returncode is not None      # freed: its process stopped
            assert app.state.gate.resident is None
