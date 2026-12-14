"""Logs view (issue #16): files confined to server.log_dir, tail across rotation, filters, live follow."""
import asyncio
import json
import os

import httpx
import pytest

from systemone_gateway import logview
from systemone_gateway.app import create_app
from systemone_gateway.config import Config

LOCAL = "http://127.0.0.1:8700"
REQ = "2026-12-14 10:00:0{i},000 INFO systemone-gateway: POST /v1/systemone {status} 12ms model={model} id=abc"


def make(log_dir, api_key=""):
    cfg = Config.model_validate({"server": {"log_dir": str(log_dir) if log_dir is not None else None},
                                 "models": {"mock": {"backend": "mock"}, "kev-4b": {"backend": "mock"}}})
    return create_app(cfg, api_key=api_key)


def client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=LOCAL)


@pytest.fixture
def logs(tmp_path):
    d = tmp_path / "logs"
    d.mkdir()
    (d / "gateway.log.1").write_text("old line 1\nold line 2\n")
    (d / "gateway.log").write_text("".join([
        REQ.format(i=1, status=200, model="mock") + "\n",
        REQ.format(i=2, status=422, model="kev-4b") + "\n",
        "2026-12-14 10:00:03,000 WARNING systemone-gateway: upstream llama slow\n",
        "2026-12-14 10:00:04,000 ERROR systemone-gateway: upstream llama exited with code 1\n",
    ]))
    (d / "llama.log").write_text("llama says hi\n")
    (tmp_path / "secret.txt").write_text("do not read\n")
    return d


async def test_lists_only_log_files_in_log_dir(logs, tmp_path):
    (logs / "notes.txt").write_text("x")
    os.symlink(tmp_path / "secret.txt", logs / "link.log")
    async with client(make(logs)) as c:
        r = await c.get("/admin/api/logs")
        assert r.status_code == 200, r.text
        names = [f["name"] for f in r.json()["files"]]
        assert names[0] == "gateway.log"
        assert set(names) == {"gateway.log", "gateway.log.1", "llama.log"}


@pytest.mark.parametrize("name", ["../secret.txt", "..%2fsecret.txt", "%2e%2e%2fsecret.txt", "link.log",
                                  "notes.txt", "missing.log"])
async def test_names_outside_listing_are_404(logs, tmp_path, name):
    os.symlink(tmp_path / "secret.txt", logs / "link.log")
    async with client(make(logs)) as c:
        for path in (f"/admin/api/logs/{name}", f"/ui/partials/logs?name={name}"):
            r = await c.get(path)
            assert r.status_code == 404, (path, r.text)
            assert "do not read" not in r.text


def test_absolute_name_refused(logs, tmp_path):
    with pytest.raises(logview.LogNotFound):
        logview.tail(str(logs), str(tmp_path / "secret.txt"), 10)


async def test_tail_continues_into_rotated_file(logs):
    async with client(make(logs)) as c:
        lines = (await c.get("/admin/api/logs/gateway.log", params={"tail": 6})).json()["lines"]
        texts = [x["text"] for x in lines]
        assert texts[:2] == ["old line 1", "old line 2"]
        assert texts[-1].endswith("exited with code 1")
        assert len(texts) == 6


async def test_filters(logs):
    async with client(make(logs)) as c:
        async def get(**p):
            r = await c.get("/admin/api/logs/gateway.log", params={"tail": 100, **p})
            assert r.status_code == 200, r.text
            return [x["text"] for x in r.json()["lines"]]
        assert [t for t in await get(level="WARNING")] and all(
            "WARNING" in t or "ERROR" in t for t in await get(level="WARNING"))
        assert len(await get(level="ERROR")) >= 1 and all("ERROR" in t for t in await get(level="ERROR"))
        assert await get(model="kev-4b") == [REQ.format(i=2, status=422, model="kev-4b")]
        assert await get(status="4xx") == [REQ.format(i=2, status=422, model="kev-4b")]
        assert await get(status="200") == [REQ.format(i=1, status=200, model="mock")]
        assert await get(q="LLAMA SLOW") == ["2026-12-14 10:00:03,000 WARNING systemone-gateway: upstream llama slow"]


async def test_tail_limit_is_bounded(logs):
    async with client(make(logs)) as c:
        assert (await c.get("/admin/api/logs/gateway.log", params={"tail": 999999})).status_code == 422


async def test_logs_page_and_partial(logs):
    async with client(make(logs)) as c:
        page = await c.get("/ui/logs")
        assert page.status_code == 200
        assert 'id="logform"' in page.text and "llama.log" in page.text
        part = await c.get("/ui/partials/logs", params={"name": "gateway.log", "tail": 200, "model": "kev-4b"})
        assert part.status_code == 200, part.text
        assert 'href="/ui/models#model-kev-4b"' in part.text
        assert "every 2s" not in part.text
        follow = await c.get("/ui/partials/logs", params={"name": "gateway.log", "follow": "on"})
        assert "every 2s" in follow.text
        assert "<script" not in follow.text


async def test_partial_escapes_log_text(logs):
    with open(logs / "llama.log", "a") as f:
        f.write('<img src=x onerror="alert(1)">\n')
    async with client(make(logs)) as c:
        r = await c.get("/ui/partials/logs", params={"name": "llama.log"})
        assert "<img" not in r.text and "&lt;img" in r.text


async def test_models_page_has_row_anchors(logs):
    async with client(make(logs)) as c:
        assert 'id="model-kev-4b"' in (await c.get("/ui/models")).text


async def test_file_logging_off():
    async with client(make("")) as c:
        assert (await c.get("/admin/api/logs")).json() == {"enabled": False, "log_dir": "", "files": []}
        page = await c.get("/ui/logs")
        assert "File logging is off" in page.text
        assert (await c.get("/admin/api/logs/gateway.log")).status_code == 404


async def test_logs_need_the_key_when_set(logs):
    async with client(make(logs, api_key="k")) as c:
        assert (await c.get("/admin/api/logs")).status_code == 401
        assert (await c.get("/ui/partials/logs", params={"name": "gateway.log"})).status_code == 401
        r = await c.get("/admin/api/logs", headers={"authorization": "Bearer k"})
        assert r.status_code == 200


async def test_follow_yields_appended_lines(logs):
    gen = logview.follow(str(logs), "llama.log", poll_s=0.01)
    assert (await anext(gen)).startswith(": following")
    with open(logs / "llama.log", "a") as f:
        f.write("new line\n")
    msg = await asyncio.wait_for(anext(gen), 2)
    assert msg == "data: " + json.dumps("new line") + "\n\n"
    # truncation (copytruncate rotation) starts over at the new content
    (logs / "llama.log").write_text("after\n")
    msg = await asyncio.wait_for(anext(gen), 2)
    assert msg == "data: " + json.dumps("after") + "\n\n"
    await gen.aclose()


async def test_follow_stops_when_file_removed(logs):
    gen = logview.follow(str(logs), "llama.log", poll_s=0.01)
    await anext(gen)
    os.remove(logs / "llama.log")
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(anext(gen), 2)


async def test_stream_endpoint_unknown_name_404(logs):
    async with client(make(logs)) as c:
        assert (await c.get("/admin/api/logs/../x/stream")).status_code == 404
        assert (await c.get("/admin/api/logs/nope.log/stream")).status_code == 404


async def test_dashboard_polling_not_logged_at_info(logs):
    """The file handler is process-wide (set up once), so capture the logger's records directly."""
    import logging
    records = []
    h = logging.Handler(logging.DEBUG)
    h.emit = records.append
    lg = logging.getLogger("systemone-gateway")
    lg.addHandler(h)
    try:
        async with client(make(logs)) as c:
            await c.get("/ui/partials/logs", params={"name": "llama.log"})
            await c.get("/ui/static/app.css")
            await c.get("/ui/logs")
            await c.get("/ui/partials/logs", params={"name": "nope.log"})
    finally:
        lg.removeHandler(h)
    seen = {r.getMessage().split(" id=")[0]: r.levelname for r in records if r.getMessage().startswith("GET ")}
    info = [m for m, lvl in seen.items() if lvl == "INFO"]
    assert any(m.startswith("GET /ui/logs 200") for m in info)
    assert not any("/ui/static/" in m or "/ui/partials/" in m for m in info)
    assert any(m.startswith("GET /ui/partials/logs 404") and lvl == "WARNING" for m, lvl in seen.items())


# Codex review on PR 31


def test_listing_survives_log_in_name(logs):
    """An upstream key like `llama.log.server` makes `llama.log.server.log`; only a terminal .N is a rotation."""
    (logs / "llama.log.server.log").write_text("x\n")
    names = [f["name"] for f in logview.list_logs(str(logs))]
    assert names[:2] == ["gateway.log", "gateway.log.1"]
    assert "llama.log.server.log" in names
    assert logview.tail(str(logs), "llama.log.server.log", 5) == ["x"]


async def test_unknown_name_is_not_echoed_as_html(logs):
    async with client(make(logs)) as c:
        r = await c.get("/ui/partials/logs", params={"name": "<h1>injected</h1>"})
        assert r.status_code == 404
        assert r.headers["content-type"].startswith("text/plain") and "<h1>" not in r.text


async def test_level_is_validated_and_case_insensitive(logs):
    async with client(make(logs)) as c:
        assert (await c.get("/admin/api/logs/gateway.log", params={"level": "bogus"})).status_code == 422
        assert (await c.get("/ui/partials/logs", params={"name": "gateway.log", "level": "bogus"})).status_code == 422
        r = await c.get("/admin/api/logs/gateway.log", params={"level": "error"})
        assert r.status_code == 200 and all("ERROR" in x["text"] for x in r.json()["lines"])


def test_tail_bounded_on_newline_free_file(logs):
    (logs / "big.log").write_bytes(b"x" * (logview.MAX_TAIL_BYTES + 3 * logview.CHUNK))
    lines = logview.tail(str(logs), "big.log", 10)
    assert len(lines) == 1 and len(lines[0]) <= logview.MAX_TAIL_BYTES


async def test_follow_drains_old_file_on_rotation(logs):
    gen = logview.follow(str(logs), "llama.log", poll_s=0.05)
    await anext(gen)
    first = asyncio.ensure_future(anext(gen))
    await asyncio.sleep(0.01)                       # generator is now in its poll sleep
    with open(logs / "llama.log", "a") as f:
        f.write("last-before-rotation\n")
    os.rename(logs / "llama.log", logs / "llama.log.1")
    (logs / "llama.log").write_text("first-after\n")
    got = [await asyncio.wait_for(first, 2), await asyncio.wait_for(anext(gen), 2)]
    assert got == ["data: " + json.dumps(s) + "\n\n" for s in ("last-before-rotation", "first-after")]
    await gen.aclose()
