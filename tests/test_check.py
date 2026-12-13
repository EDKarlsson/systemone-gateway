"""systemone-gateway check against a real gateway (uvicorn in a thread) in front of the fake upstream."""
import json
import sys
import threading
import time

import httpx
import pytest
import uvicorn

from test_gateway import FAKE, free_port
from systemone_gateway.config import Config
from systemone_gateway.app import create_app
from systemone_gateway.check import classify, main


@pytest.fixture
def gateway():
    up = free_port()
    launch = {"command": [sys.executable, FAKE, str(up)], "startup_timeout_s": 20}
    app = create_app(Config.model_validate({"models": {
        "mock": {"backend": "mock"},
        "kev": {"backend": "systemone_http", "upstream": "fake"},
        "gone": {"backend": "systemone_http", "upstream": "fake", "upstream_model": "absent"},
        "text": {"backend": "systemone_http", "upstream": "fake", "upstream_model": "textmodel"},
        "dead": {"backend": "systemone_http", "base_url": f"http://127.0.0.1:{free_port()}", "request_timeout_s": 2},
    }, "upstreams": {"fake": {"base_url": f"http://127.0.0.1:{up}", "launch": launch}},
        "server": {"log_dir": None}}), api_key="")
    port = free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    t = threading.Thread(target=server.run, daemon=True)
    t.start()
    for _ in range(100):
        if server.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    server.should_exit = True
    t.join(10)


def test_check_reports_each_model(gateway, capsys):
    code = main(["--url", gateway, "--json"])
    results = {r["model"]: r for r in map(json.loads, capsys.readouterr().out.splitlines())}
    assert {k: v["result"] for k, v in results.items()} == {
        "mock": "ok", "kev": "ok", "gone": "missing", "text": "rejected", "dead": "down"}
    assert results["kev"]["answer"]["team"] == "billing"
    assert "absent" in results["gone"]["detail"]
    assert code == 1


def test_check_selected_models_table(gateway, capsys):
    assert main(["--url", gateway, "--model", "kev", "--model", "mock"]) == 0
    out = capsys.readouterr().out
    assert "kev " in out and "team=billing" in out and "2 ok" in out and "dead" not in out


def test_check_unknown_model_and_no_gateway(gateway, capsys):
    assert main(["--url", gateway, "--model", "nope"]) == 2
    assert "not configured: nope" in capsys.readouterr().err
    assert main(["--url", f"http://127.0.0.1:{free_port()}"]) == 2


@pytest.mark.parametrize("status,detail,want", [
    (503, "model 'x' unavailable: upstream 'llama' has no model 'x'", "missing"),
    (503, "model 'x' unavailable: ConnectError", "down"),
    (501, "not a decision model", "rejected"),
    (200, "", "error"),                       # 200 without answers
])
def test_classify(status, detail, want):
    assert classify(status, {}, detail) == want
