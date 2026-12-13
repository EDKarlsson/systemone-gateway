"""Dashboard shell at /ui (issue #13): pages, navigation, packaged assets, nothing loaded from other hosts."""
import re
from importlib import resources

import httpx
import pytest

from systemone_gateway.app import create_app
from systemone_gateway.config import Config
from systemone_gateway.dashboard import PAGES

LOCAL = "http://127.0.0.1:8700"


def make(server=None, api_key="", **extra):
    cfg = Config.model_validate({"server": server or {}, "models": {"mock": {"backend": "mock", "license": "MIT"}},
                                 **extra})
    return create_app(cfg, api_key=api_key)


def client(app, base=LOCAL):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=base)


@pytest.mark.parametrize("path,title,_", PAGES)
async def test_every_page_renders_with_navigation(path, title, _):
    async with client(make()) as c:
        r = await c.get(path)
        assert r.status_code == 200, r.text
        assert r.headers["content-type"].startswith("text/html")
        assert f"<h1>{title}</h1>" in r.text
        for p, t, _ in PAGES:
            assert f'href="{p}"' in r.text and t in r.text
        assert f'href="{path}" aria-current="page"' in r.text
        token = r.cookies.get("sog_csrf")
        assert token and f'"x-csrf-token": "{token}"' in r.text


async def test_pages_load_nothing_from_other_hosts():
    async with client(make()) as c:
        for path, _, _ in PAGES:
            html = (await c.get(path)).text
            refs = re.findall(r'(?:src|href|hx-get|hx-post|action)="([^"]*)"', html)
            assert refs, path
            assert all(ref.startswith("/") and not ref.startswith("//") for ref in refs), (path, refs)


async def test_static_assets_served_from_package():
    async with client(make()) as c:
        js = await c.get("/ui/static/htmx.min.js")
        assert js.status_code == 200 and "htmx" in js.text[:2000]
        css = await c.get("/ui/static/app.css")
        assert css.status_code == 200 and "text/css" in css.headers["content-type"]
        assert css.headers["x-frame-options"] == "DENY"        # guard headers apply to assets too
        for evil in ("/ui/static/..%2f..%2fadmin.py", "/ui/static/%2e%2e/%2e%2e/admin.py"):
            assert (await c.get(evil)).status_code == 404, evil


async def test_static_assets_refuse_foreign_host():
    async with client(make()) as c:
        assert (await c.get("/ui/static/app.css", headers={"host": "evil.example"})).status_code == 403


def test_assets_are_package_data():
    """What the wheel ships: hatch includes every file under src/systemone_gateway (CI also inspects the wheel)."""
    root = resources.files("systemone_gateway") / "dashboard"
    for name in ("templates/base.html", "templates/login.html", "static/htmx.min.js", "static/app.css",
                 "static/htmx-LICENSE.txt"):
        assert (root / name).is_file(), name


async def test_overview_shows_settings_without_secrets(monkeypatch):
    monkeypatch.setenv("UP_TOKEN", "tok-overview-secret")
    app = make(upstreams={"up": {"base_url": "http://127.0.0.1:1", "token_env": "UP_TOKEN"}})
    async with client(app) as c:
        html = (await c.get("/ui")).text
        assert "UP_TOKEN" in html and "tok-overview-secret" not in html
        assert "http://127.0.0.1:1" in html


async def test_models_page_lists_models():
    async with client(make()) as c:
        html = (await c.get("/ui/models")).text
        assert "<td>mock</td>" in html and "MIT" in html


async def test_login_form_when_key_set_and_flow():
    app = make({"host": "0.0.0.0", "allowed_hosts": ["mac.local"]}, api_key="s3cret")
    async with client(app, "http://mac.local:8700") as c:
        r = await c.get("/ui/models")
        assert r.status_code == 200 and "<h1>Sign in</h1>" in r.text
        assert "<td>mock</td>" not in r.text and "<nav" not in r.text      # no data before login
        r = await c.post("/admin/api/login", data={"key": "wrong"},
                         headers={"hx-request": "true", "origin": "http://mac.local:8700"})
        assert r.status_code == 401 and r.text == "Wrong API key."
        r = await c.post("/admin/api/login", data={"key": "s3cret"},
                         headers={"hx-request": "true", "origin": "http://mac.local:8700"})
        assert r.status_code == 200 and r.headers["hx-redirect"] == "/ui"
        r = await c.get("/ui/models")
        assert "<td>mock</td>" in r.text and "Sign out" in r.text
        token = c.cookies.get("sog_csrf")
        r = await c.post("/admin/api/logout", headers={"hx-request": "true", "x-csrf-token": token})
        assert r.status_code == 200 and r.headers["hx-redirect"] == "/ui"
        assert "<h1>Sign in</h1>" in (await c.get("/ui")).text


async def test_ui_off_when_dashboard_disabled():
    async with client(make({"dashboard": False})) as c:
        assert (await c.get("/ui")).status_code == 404
        assert (await c.get("/ui/static/app.css")).status_code == 404
