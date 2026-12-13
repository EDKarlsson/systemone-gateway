"""The admin API's local-only guard (SPEC 3.4, issue #12). All with the mock model; no upstreams."""
import httpx
import pytest

from systemone_gateway.admin import _hostname, dashboard_enabled
from systemone_gateway.app import create_app
from systemone_gateway.config import Config

LOCAL = "http://127.0.0.1:8700"


def make(server=None, upstreams=None, api_key=""):
    cfg = Config.model_validate({"server": server or {}, "upstreams": upstreams or {},
                                 "models": {"mock": {"backend": "mock"}}})
    return create_app(cfg, api_key=api_key)


def client(app, base=LOCAL):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=base)


async def csrf(c) -> str:
    r = await c.get("/admin/api/csrf")
    assert r.status_code == 200, r.text
    assert r.cookies.get("sog_csrf") == r.json()["csrf_token"]
    return r.json()["csrf_token"]


@pytest.mark.parametrize("host", ["127.0.0.1:8700", "localhost:8700", "[::1]:8700", "localhost"])
async def test_loopback_hosts_allowed(host):
    async with client(make()) as c:
        r = await c.get("/admin/api/info", headers={"host": host})
        assert r.status_code == 200, r.text


@pytest.mark.parametrize("host", ["evil.example:8700", "attacker.test", "127.0.0.1.nip.io:8700", ""])
async def test_foreign_host_is_403(host):
    """DNS rebinding: the attacker's page resolves to 127.0.0.1 but still sends its own hostname."""
    async with client(make()) as c:
        for path in ("/admin/api/info", "/ui"):
            r = await c.get(path, headers={"host": host})
            assert r.status_code == 403, (path, host, r.text)


async def test_configured_extra_host_allowed():
    async with client(make({"allowed_hosts": ["mac.local"]})) as c:
        assert (await c.get("/admin/api/info", headers={"host": "mac.local:8700"})).status_code == 200


async def test_post_with_csrf_and_same_origin_succeeds():
    async with client(make()) as c:
        token = await csrf(c)
        r = await c.post("/admin/api/logout", headers={"x-csrf-token": token, "origin": LOCAL})
        assert r.status_code == 200, r.text


async def test_post_without_csrf_token_is_403():
    async with client(make()) as c:
        await csrf(c)
        r = await c.post("/admin/api/logout", headers={"origin": LOCAL})
        assert r.status_code == 403 and "CSRF" in r.json()["detail"]
        r = await c.post("/admin/api/logout", headers={"origin": LOCAL, "x-csrf-token": "wrong"})
        assert r.status_code == 403


@pytest.mark.parametrize("origin", ["https://evil.example", "null", "http://127.0.0.1.evil.example:8700"])
async def test_post_from_foreign_origin_is_403(origin):
    async with client(make()) as c:
        token = await csrf(c)
        r = await c.post("/admin/api/logout", headers={"x-csrf-token": token, "origin": origin})
        assert r.status_code == 403 and "cross-origin" in r.json()["detail"]


async def test_no_cors_headers_granted():
    async with client(make()) as c:
        r = await c.options("/admin/api/logout", headers={"origin": "https://evil.example",
                                                          "access-control-request-method": "POST"})
        assert "access-control-allow-origin" not in r.headers


async def test_security_headers_on_ui_and_api():
    async with client(make()) as c:
        for path in ("/ui", "/admin/api/info"):
            r = await c.get(path)
            assert r.headers["x-frame-options"] == "DENY"
            assert "frame-ancestors 'none'" in r.headers["content-security-policy"]
            assert r.headers["cache-control"] == "no-store"
        assert (await c.get("/ui")).cookies.get("sog_csrf")


async def test_v1_unchanged():
    async with client(make()) as c:
        r = await c.post("/v1/systemone", json={"model": "mock", "state": "x",
                                                "questions": {"q": {"type": "noul"}}})
        assert r.status_code == 200, r.text
        assert "x-frame-options" not in r.headers


def test_dashboard_default_rules():
    def cfg(**server):
        return Config.model_validate({"server": server, "models": {"mock": {"backend": "mock"}}})
    assert dashboard_enabled(cfg(), None)[0]
    assert dashboard_enabled(cfg(host="::1"), None)[0]
    assert not dashboard_enabled(cfg(host="0.0.0.0"), None)[0]
    assert not dashboard_enabled(cfg(host="192.168.1.5"), "")[0]
    assert dashboard_enabled(cfg(host="0.0.0.0"), "k")[0]
    assert not dashboard_enabled(cfg(dashboard=False), None)[0]


async def test_non_loopback_without_key_disables_dashboard():
    async with client(make({"host": "0.0.0.0"})) as c:
        for path in ("/ui", "/admin/api/info", "/admin/api/csrf"):
            r = await c.get(path)
            assert r.status_code == 404 and "not loopback" in r.json()["detail"], path
        assert (await c.get("/v1/models")).status_code == 200


async def test_dashboard_false_turns_it_off():
    async with client(make({"dashboard": False})) as c:
        assert (await c.get("/admin/api/info")).status_code == 404


async def test_api_key_required_and_login_flow():
    app = make({"host": "0.0.0.0", "allowed_hosts": ["mac.local"]}, api_key="s3cret")
    async with client(app, "http://mac.local:8700") as c:
        assert (await c.get("/admin/api/info")).status_code == 401
        assert (await c.get("/admin/api/info", headers={"authorization": "Bearer s3cret"})).status_code == 200
        # Bearer callers (scripts) need no CSRF token: browsers never attach that header on their own.
        r = await c.post("/admin/api/logout", headers={"authorization": "Bearer s3cret"})
        assert r.status_code == 200
        assert (await c.post("/admin/api/login", json={"key": "nope"})).status_code == 401
        r = await c.post("/admin/api/login", json={"key": "s3cret"})
        assert r.status_code == 200 and r.cookies.get("sog_session")
        assert "s3cret" not in r.cookies.get("sog_session")
        assert (await c.get("/admin/api/info")).status_code == 200       # session cookie now
        r = await c.post("/admin/api/logout")                              # cookie session: CSRF required
        assert r.status_code == 403
        token = c.cookies.get("sog_csrf")
        assert (await c.post("/admin/api/logout", headers={"x-csrf-token": token})).status_code == 200


async def test_info_never_contains_secrets(monkeypatch):
    monkeypatch.setenv("UNSLOTH_TOKEN", "tok-very-secret")
    app = make(upstreams={"unsloth": {"base_url": "http://127.0.0.1:1", "token_env": "UNSLOTH_TOKEN"},
                          "other": {"base_url": "http://127.0.0.1:2", "token_env": "UNSET_TOKEN_VAR"}})
    async with client(app) as c:
        r = await c.get("/admin/api/info")
        assert "tok-very-secret" not in r.text
        ups = r.json()["upstreams"]
        assert ups["unsloth"] == {"base_url": "http://127.0.0.1:1", "launch": False, "health_path": "/v1/models",
                                  "unload_path": None, "token_env": "UNSLOTH_TOKEN", "token_set": True}
        assert ups["other"]["token_set"] is False


@pytest.mark.parametrize("raw,name", [("127.0.0.1:8700", "127.0.0.1"), ("[::1]:8700", "::1"), ("::1", "::1"),
                                      ("LocalHost", "localhost"), ("localhost:1", "localhost")])
def test_hostname_parsing(raw, name):
    assert _hostname(raw) == name


async def test_info_includes_inline_upstreams(monkeypatch):
    monkeypatch.setenv("INLINE_TOKEN", "tok-inline")
    cfg = Config.model_validate({"upstreams": {"shared": {"base_url": "http://127.0.0.1:1"}}, "models": {
        "a": {"backend": "systemone_http", "upstream": "shared"},
        "b": {"backend": "systemone_http", "base_url": "http://127.0.0.1:3", "token_env": "INLINE_TOKEN"},
        "mock": {"backend": "mock"}}})
    async with client(create_app(cfg, api_key="")) as c:
        r = await c.get("/admin/api/info")
        ups = r.json()["upstreams"]
        assert set(ups) == {"shared", "model:b"}
        assert ups["model:b"]["base_url"] == "http://127.0.0.1:3" and ups["model:b"]["token_set"] is True
        assert "tok-inline" not in r.text
