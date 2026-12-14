import socket
import sys
from pathlib import Path

import httpx
import pytest

from systemone_gateway.app import create_app
from systemone_gateway.config import Config

FAKE = str(Path(__file__).with_name("fake_upstream.py"))

REQ = {
    "state": "I was charged twice for order 1182.",
    "questions": {
        "team": {"type": "choice", "instructions": "Which team?", "criteria": {"billing": "refunds", "shipping": None}},
        "urgent": {"type": "noul"},
        "tone": {"type": "score", "criteria": ["calm", "angry"]},
    },
}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def cfg(models: dict, default="mock") -> Config:
    return Config.model_validate({"server": {"default_model": default}, "models": models})


async def client_for(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


@pytest.fixture
async def mock_client():
    app = create_app(cfg({"mock": {"backend": "mock"}}), api_key="")
    async with app.router.lifespan_context(app):
        async with await client_for(app) as c:
            yield c


async def test_mock_answers_every_question(mock_client):
    r = await mock_client.post("/v1/systemone", json=REQ)
    assert r.status_code == 200, r.text
    a = r.json()["answers"]
    assert a["team"]["choice"] in {"billing", "shipping"}
    assert abs(sum(a["team"]["probabilities"].values()) - 1) < 0.01
    assert 0 <= a["urgent"]["noul"] <= 1
    assert a["tone"]["type"] == "score"
    assert r.headers["x-systemone-gateway-backend"] == "mock"
    assert r.headers["x-typesafe-request-id"]


async def test_mock_is_deterministic(mock_client):
    a = (await mock_client.post("/v1/systemone", json=REQ)).json()["answers"]
    b = (await mock_client.post("/v1/systemone", json=REQ)).json()["answers"]
    assert a == b


async def test_unknown_model_is_404(mock_client):
    r = await mock_client.post("/v1/systemone", json={**REQ, "model": "nope"})
    assert r.status_code == 404 and "configured models: mock" in r.text


@pytest.mark.parametrize("bad", [
    {"state": "x", "questions": {}},
    {"state": "x", "questions": {"q": {"type": "choice", "criteria": {}}}},
    {"state": "x", "questions": {"q": {"type": "wat"}}},
])
async def test_invalid_requests_are_422(mock_client, bad):
    assert (await mock_client.post("/v1/systemone", json=bad)).status_code == 422


async def test_models_lists_configured(mock_client):
    r = (await mock_client.get("/v1/models")).json()
    assert [m["name"] for m in r["models"]] == ["mock"]


async def test_api_key_required_when_set():
    app = create_app(cfg({"mock": {"backend": "mock"}}), api_key="s3cret")
    async with await client_for(app) as c:
        assert (await c.post("/v1/systemone", json=REQ)).status_code == 401
        assert (await c.get("/healthz")).status_code == 200
        r = await c.post("/v1/systemone", json=REQ, headers={"authorization": "Bearer s3cret"})
        assert r.status_code == 200


async def test_systemone_http_launches_proxies_and_stops():
    port = free_port()
    models = {"kev-4b": {"backend": "systemone_http", "base_url": f"http://127.0.0.1:{port}",
                         "upstream_model": "kev-latest",
                         "launch": {"command": [sys.executable, FAKE, str(port), "--slow-start", "1"],
                                    "startup_timeout_s": 20}}}
    app = create_app(cfg(models, default="kev-4b"), api_key="")
    up = app.state.registry["kev-4b"].upstream
    async with app.router.lifespan_context(app):
        async with await client_for(app) as c:
            assert (await c.get("/v1/models")).json()["models"][0]["status"] == "stopped"
            r = await c.post("/v1/systemone", json=REQ)
            assert r.status_code == 200, r.text
            body = r.json()
            assert body["model"] == "kev-4b"                   # public name reported back
            assert body["upstream_saw_model"] == "kev-latest"  # upstream name sent on
            assert body["answers"]["team"]["choice"] == "billing"
            assert r.headers["x-systemone-gateway-backend"] == "systemone_http"
            r = await c.post("/v1/systemone", json={**REQ, "state": "reject me"})
            assert r.status_code == 422 and "refused by upstream" in r.text
            proc = up.proc
            assert proc is not None and proc.returncode is None
    assert proc.returncode is not None                         # child stopped with the gateway


async def test_systemone_http_unreachable_without_launch_is_503():
    models = {"kev-4b": {"backend": "systemone_http", "base_url": f"http://127.0.0.1:{free_port()}"}}
    app = create_app(cfg(models, default="kev-4b"), api_key="")
    async with app.router.lifespan_context(app):
        async with await client_for(app) as c:
            r = await c.post("/v1/systemone", json=REQ)
            assert r.status_code == 503
            assert (await c.get("/v1/models")).json()["models"][0]["status"] == "error"


async def test_launch_that_exits_is_503():
    port = free_port()
    models = {"kev-4b": {"backend": "systemone_http", "base_url": f"http://127.0.0.1:{port}",
                         "launch": {"command": [sys.executable, "-c", "raise SystemExit(3)"], "startup_timeout_s": 10}}}
    app = create_app(cfg(models, default="kev-4b"), api_key="")
    async with app.router.lifespan_context(app):
        async with await client_for(app) as c:
            r = await c.post("/v1/systemone", json=REQ)
            assert r.status_code == 503 and "code 3" in r.text


async def test_shared_upstream_launches_once_and_sends_token(monkeypatch):
    monkeypatch.setenv("FAKE_TOKEN", "tok123")
    port = free_port()
    c_ = Config.model_validate({
        "server": {"default_model": "kev-4b"},
        "upstreams": {"unsloth": {"base_url": f"http://127.0.0.1:{port}", "token_env": "FAKE_TOKEN",
                                  "launch": {"command": [sys.executable, FAKE, str(port)], "startup_timeout_s": 20}}},
        "models": {"kev-4b": {"backend": "systemone_http", "upstream": "unsloth"},
                   "laya": {"backend": "systemone_http", "upstream": "unsloth", "upstream_model": "laya-english"},
                   "text": {"backend": "systemone_http", "upstream": "unsloth", "upstream_model": "textmodel"},
                   "gone": {"backend": "systemone_http", "upstream": "unsloth", "upstream_model": "absent"},
                   "lategone": {"backend": "systemone_http", "upstream": "unsloth"}}})
    app = create_app(c_, api_key="")
    assert len(app.state.upstreams) == 1
    async with app.router.lifespan_context(app):
        async with await client_for(app) as c:
            a = (await c.post("/v1/systemone", json=REQ)).json()
            pid = app.state.upstreams["unsloth"].proc.pid
            b = (await c.post("/v1/systemone", json={**REQ, "model": "laya"})).json()
            assert app.state.upstreams["unsloth"].proc.pid == pid           # not launched twice
            assert a["upstream_saw_auth"] == "Bearer tok123"
            assert b["upstream_saw_model"] == "laya-english" and b["model"] == "laya"
            r = await c.post("/v1/systemone", json={**REQ, "state": "bad400"})
            assert r.status_code == 422 and "bad request" in r.text          # llama-server 400 -> 422
            r = await c.post("/v1/systemone", json={**REQ, "model": "text"})
            assert r.status_code == 501
            r = await c.post("/v1/systemone", json={**REQ, "model": "gone"})
            assert r.status_code == 503 and "has no model 'absent'" in r.text
            # oMLX reports failures after its 2 s grace period as HTTP 200 with an OpenAI error body
            r = await c.post("/v1/systemone", json={**REQ, "state": "late400"})
            assert r.status_code == 422 and "questions are bad" in r.text
            r = await c.post("/v1/systemone", json={**REQ, "state": "late500"})
            assert r.status_code == 503 and "prefill needs more memory" in r.text
            r = await c.post("/v1/systemone", json={**REQ, "model": "lategone"})
            assert r.status_code == 503 and "has no model 'lategone'" in r.text
            # Unsloth Studio with a chat model resident: 409 gpu_busy -> 503 with its message, server not marked down
            r = await c.post("/v1/systemone", json={**REQ, "state": "busy"})
            assert r.status_code == 503 and "busy (HTTP 409)" in r.text and "Unload the resident chat" in r.text
            assert app.state.upstreams["unsloth"].ready and app.state.upstreams["unsloth"].proc.pid == pid
            r = await c.post("/v1/systemone", json={**REQ, "state": "too long"})
            assert r.status_code == 422 and "limit 8192" in r.text
            models = {m["name"]: m for m in (await c.get("/v1/models")).json()["models"]}
            assert models["kev-4b"]["upstream"] == "unsloth" and models["kev-4b"]["status"] == "ready"


def test_unknown_upstream_is_rejected():
    from systemone_gateway.config import validate
    c_ = Config.model_validate({"models": {"x": {"backend": "systemone_http", "upstream": "nope"}}})
    with pytest.raises(ValueError, match="not in upstreams"):
        validate(c_)


async def test_missing_launch_binary_is_503():
    models = {"m": {"backend": "systemone_http", "base_url": f"http://127.0.0.1:{free_port()}",
                    "launch": {"command": ["definitely-not-a-real-binary-gateway"], "startup_timeout_s": 5}}}
    app = create_app(cfg(models, default="m"), api_key="")
    async with app.router.lifespan_context(app):
        async with await client_for(app) as c:
            r = await c.post("/v1/systemone", json=REQ)
            assert r.status_code == 503 and "could not run" in r.text


def test_example_config_loads():
    from systemone_gateway.config import load
    c_ = load(Path(__file__).parent.parent / "models.example.yaml")
    from systemone_gateway.backends import build_all
    backends_, upstreams = build_all(c_)
    assert set(upstreams) == {"unsloth", "llama", "knowline", "knowline-q8", "glide", "knowline-12b-mlx", "kev-mlx", "omlx"}
    assert backends_["laya"].upstream is backends_["kev-4b"].upstream


def test_presets_render(tmp_path):
    from systemone_gateway import presets
    ini = presets.render({"kev-9b": "/x/Kev-9B-Q8_0.gguf"})
    assert "[kev-9b]\nmodel = /x/Kev-9B-Q8_0.gguf" in ini
    assert "; [laya-gguf] not found on disk" in ini and "cache-ram = 0" in ini


async def test_logs_requests_and_upstream_output(tmp_path):
    import logging
    from systemone_gateway import logs
    port = free_port()
    c_ = Config.model_validate({
        "server": {"default_model": "kev-4b", "log_dir": str(tmp_path)},
        "models": {"kev-4b": {"backend": "systemone_http", "base_url": f"http://127.0.0.1:{port}",
                              "launch": {"command": [sys.executable, FAKE, str(port)], "startup_timeout_s": 20}}}})
    logs._file_handler = None                              # fresh file handler for this test's directory
    for h in list(logs.log.handlers):
        if isinstance(h, logging.FileHandler):
            logs.log.removeHandler(h)
    app = create_app(c_, api_key="")
    async with app.router.lifespan_context(app):
        async with await client_for(app) as c:
            assert (await c.post("/v1/systemone", json=REQ)).status_code == 200
            assert (await c.post("/v1/systemone", json={**REQ, "model": "nope"})).status_code == 404
            assert (await c.post("/v1/systemone", json={"state": "x", "questions": {}})).status_code == 422
    for h in logs.log.handlers:
        h.flush()
    text = (tmp_path / "gateway.log").read_text()
    assert "upstream model:kev-4b: ready after" in text
    assert "POST /v1/systemone 200" in text and "model=kev-4b" in text
    assert "POST /v1/systemone 404" in text and "unknown model 'nope'" in text
    assert "POST /v1/systemone 422" in text and "questions" in text
    assert "stopping pid" in text
    up = (tmp_path / "model_kev-4b.log").read_text()
    assert "=== " in up and "fake upstream listening" in up
    logs._file_handler = None
    for h in list(logs.log.handlers):
        if isinstance(h, logging.FileHandler):
            logs.log.removeHandler(h)


def test_load_defaults_log_dir_next_to_config(tmp_path):
    from systemone_gateway.config import load
    p = tmp_path / "m.yaml"
    p.write_text("models: {mock: {backend: mock}}\n")
    assert load(p).server.log_dir == str((tmp_path / "logs").resolve())
    p.write_text("server: {log_dir: ''}\nmodels: {mock: {backend: mock}}\n")
    assert not load(p).server.log_dir


def test_launch_expands_home_in_command_args():
    import os
    from systemone_gateway.config import LaunchConfig
    lc = LaunchConfig(command=["serve", "~/models/x.gguf", "--name", "a~b"], cwd="~/src")
    home = os.path.expanduser("~")
    assert lc.resolved_command() == ["serve", f"{home}/models/x.gguf", "--name", "a~b"]
    assert lc.resolved_cwd() == f"{home}/src"
