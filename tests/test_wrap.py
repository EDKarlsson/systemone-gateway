import sys
from pathlib import Path

import httpx

from usos.app import create_app as create_gateway
from usos.config import Config
from usos.wrap import create_app, load_class

from test_gateway import FAKE, REQ, free_port  # noqa: F401

TOY = str(Path(__file__).parent / "fixtures" / "toy_decider.py")


async def test_wrap_serves_a_python_class():
    cls = load_class(TOY, "Toy")
    app = create_app(lambda: cls.from_pretrained("x"), "toy")
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
            assert (await c.get("/health")).json()["status"] == "ok"
            body = (await c.post("/v1/systemone", json=REQ)).json()
            assert body["answers"]["urgent"]["noul"] == 0.25          # sibling import worked
            assert body["answers"]["team"]["choice"] == "shipping"
            assert (await c.post("/v1/systemone", json={**REQ, "state": "invalid"})).status_code == 422


async def test_wrap_reports_load_failure():
    cls = load_class(TOY, "Toy")
    app = create_app(lambda: cls.from_pretrained("fail"), "toy")
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
            r = await c.get("/health")
            assert r.status_code == 503 and "no weights" in r.text


async def test_gateway_launches_wrap_as_upstream():
    port = free_port()
    c_ = Config.model_validate({"models": {"toy": {
        "backend": "systemone_http", "base_url": f"http://127.0.0.1:{port}", "health_path": "/health",
        "launch": {"command": [sys.executable, "-m", "usos.wrap", "--module", TOY, "--class", "Toy",
                               "--model", "x", "--port", str(port)], "startup_timeout_s": 30}}}})
    app = create_gateway(c_, api_key="")
    async with app.router.lifespan_context(app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
            r = await c.post("/v1/systemone", json={**REQ, "model": "toy"})
            assert r.status_code == 200, r.text
            assert r.json()["model"] == "toy" and r.json()["answers"]["urgent"]["noul"] == 0.25
