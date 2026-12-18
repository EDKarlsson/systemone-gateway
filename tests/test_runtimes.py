import sys
from importlib.metadata import EntryPoint
from pathlib import Path

import pytest
from pydantic import ValidationError

from systemone_gateway import runtimes
from systemone_gateway.app import create_app
from systemone_gateway.config import Config, UpstreamConfig, local_path
from test_gateway import REQ, client_for, free_port

SHA = "0123456789abcdef0123456789abcdef01234567"


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """A Hugging Face cache holding org/model with one file."""
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    repo = tmp_path / "models--org--model"
    (repo / "refs").mkdir(parents=True)
    (repo / "refs" / "main").write_text(SHA)
    snap = repo / "snapshots" / SHA
    snap.mkdir(parents=True)
    (snap / "decide.py").write_text("")
    return snap


@pytest.fixture
def plugin(monkeypatch):
    """Installs entry points for the fake runtime, one that fails to import and one of the wrong type."""
    sys.path.insert(0, str(Path(__file__).parent / "fixtures"))
    eps = [EntryPoint("fake", "plugin_runtime:RUNTIME", runtimes.GROUP),
           EntryPoint("broken", "no_such_module_here:RUNTIME", runtimes.GROUP),
           EntryPoint("wrong", "plugin_runtime:NOT_A_RUNTIME", runtimes.GROUP),
           EntryPoint("renamed", "plugin_runtime:RUNTIME", runtimes.GROUP),
           EntryPoint("kev", "no_such_module_here:RUNTIME", runtimes.GROUP)]
    monkeypatch.setattr(runtimes, "entry_points", lambda group: eps)
    yield
    sys.path.pop(0)


def up(**kw) -> UpstreamConfig:
    return UpstreamConfig.model_validate(kw)


def test_runtime_fills_in_settings(hub):
    u = up(runtime="knowline", model="org/model", port=8081)
    assert u.base_url == "http://127.0.0.1:8081" and u.health_path == "/health"
    assert u.launch.resolved_cwd() == str(hub)
    cmd = u.launch.resolved_command()
    assert cmd[cmd.index("--port") + 1] == "8081" and "accelerate" not in " ".join(cmd)


def test_settings_in_the_file_win(hub):
    u = up(runtime="knowline", model="org/model", request_timeout_s=5, launch={"startup_timeout_s": 7},
           options={"args": ["--no-read-twice"]})
    assert u.request_timeout_s == 5 and u.launch.startup_timeout_s == 7
    assert u.launch.command[0] == "uv" and u.launch.command[-1] == "--no-read-twice"


def test_expanding_twice_changes_nothing():
    u = up(runtime="llama-router", port=8091, options={"args": ["--verbose"]})
    assert UpstreamConfig.model_validate(u.model_dump()) == u


def test_base_url_sets_the_launch_port():
    u = up(runtime="llama-router", base_url="http://127.0.0.1:8095")
    assert u.launch.command[u.launch.command.index("--port") + 1] == "8095"


def test_base_url_without_a_port_uses_the_schemes():
    u = up(runtime="llama-router", base_url="http://127.0.0.1")
    assert u.launch.command[u.launch.command.index("--port") + 1] == "80"
    with pytest.raises(ValidationError, match="disagree"):
        up(runtime="llama-router", base_url="http://127.0.0.1", port=8090)


def test_explicit_null_launch_is_kept():
    u = up(runtime="llama-router", base_url="http://127.0.0.1:8095", launch=None)
    assert u.launch is None and u.base_url == "http://127.0.0.1:8095"
    assert UpstreamConfig.model_validate(u.model_dump()) == u
    with pytest.raises(ValidationError, match="launch: null"):
        up(runtime="llama-router", launch=None, options={"args": ["--verbose"]})


def test_two_launched_upstreams_cannot_share_an_address():
    wrap = {"runtime": "wrap", "model": "/m", "options": {"module": "d.py", "class": "D"}}
    models = {"a": {"backend": "systemone_http", "upstream": "a"}}
    with pytest.raises(ValidationError, match="share http://127.0.0.1:8791"):
        Config.model_validate({"upstreams": {"a": wrap, "b": wrap}, "models": models})
    with pytest.raises(ValidationError, match="give each its own `port`"):
        Config.model_validate({"upstreams": {"a": wrap, "b": {"base_url": "http://127.0.0.1:8791/"}},
                               "models": models})
    for url in ("http://localhost:8791", "http://127.0.0.2:8791/", "http://[::1]:8791"):
        with pytest.raises(ValidationError, match="give each its own `port`"):
            Config.model_validate({"upstreams": {"a": wrap, "b": {**wrap, "base_url": url}}, "models": models})
    with pytest.raises(ValidationError, match="'a' and 'model:m'"):
        Config.model_validate({"upstreams": {"a": wrap}, "models": {
            **models, "m": {"backend": "systemone_http", "base_url": "http://localhost:8791",
                            "launch": {"command": ["x"]}}}})
    Config.model_validate({"upstreams": {"a": wrap, "b": {**wrap, "port": 8792}}, "models": models})
    Config.model_validate({"upstreams": {"a": {"base_url": "http://127.0.0.1:9"},
                                         "b": {"base_url": "http://127.0.0.1:9"}}, "models": models})


def test_local_model_folders_become_absolute(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "weights" / "glide").mkdir(parents=True)
    for model in ("weights/glide", "./weights/glide"):
        u = up(runtime="glide", model=model, options={"checkout": "/src/glide-mlx"})
        cmd = u.launch.command
        assert cmd[cmd.index("--model") + 1] == str(tmp_path / "weights" / "glide")
    u = up(runtime="kev", model="./weights/glide", options={"checkout": "/src/kev"})
    assert u.launch.command[u.launch.command.index("--run") + 1] == str(tmp_path / "weights" / "glide")
    u = up(runtime="kev", model="org/kev-4b", options={"checkout": "/src/kev"})
    assert u.launch.command[u.launch.command.index("--run") + 1] == "org/kev-4b"
    u = up(runtime="glide", model="org/name", options={"checkout": "/src/glide-mlx"})
    assert u.launch.command[u.launch.command.index("--model") + 1] == "hf://org/name"


def test_wrap_points_at_the_file_in_the_repo(hub):
    u = up(runtime="wrap", model="org/model", options={"module": "decide.py", "class": "D"})
    cmd = u.launch.resolved_command()
    assert cmd[cmd.index("--module") + 1] == str(hub / "decide.py") and cmd[cmd.index("--model") + 1] == str(hub)


@pytest.mark.parametrize("kw, message", [
    ({"runtime": "nope"}, "unknown runtime 'nope'"),
    ({"runtime": "knowline"}, "needs `model`"),
    ({"runtime": "unsloth", "model": "a/b"}, "takes no `model`"),
    ({"runtime": "glide", "model": "a/b"}, "needs options ['checkout']"),
    ({"runtime": "knowline", "model": "a/b", "options": {"devise": "cpu"}}, "unknown options ['devise']"),
    ({"runtime": "omlx", "options": {"args": ["-v"]}}, "launches a server"),
    ({"runtime": "omlx", "port": 1, "base_url": "http://127.0.0.1:2"}, "disagree"),
    ({"base_url": "http://127.0.0.1:2", "model": "a/b"}, "only apply with `runtime`"),
])
def test_bad_settings_are_refused(kw, message):
    with pytest.raises(ValidationError) as e:
        up(**kw)
    assert message in str(e.value)


def test_local_path(hub):
    assert local_path("hf://org/model") == local_path(f"hf://org/model@{SHA[:8]}") == str(hub)
    assert local_path("plain") == "plain"
    for ref, hint in (("hf://org/absent", "hf download org/absent"), ("hf://org/model@beef", "--revision beef"),
                      ("hf://org/model/absent.py", "hf download org/model absent.py")):
        with pytest.raises(FileNotFoundError, match=hint):
            local_path(ref)


async def test_missing_weights_fail_one_model_only(hub):
    app = create_app(Config.model_validate({
        "upstreams": {"k": {"runtime": "knowline", "model": "org/absent", "port": free_port()},
                      "g": {"runtime": "glide", "model": "org/model", "port": free_port(),
                            "options": {"checkout": "~/no/such/folder"}}},
        "models": {"mock": {"backend": "mock"}, "a": {"backend": "systemone_http", "upstream": "k"},
                   "b": {"backend": "systemone_http", "upstream": "g"}}}), api_key="")
    async with app.router.lifespan_context(app):
        async with await client_for(app) as c:
            r = await c.post("/v1/systemone", json={**REQ, "model": "a"})
            assert r.status_code == 503 and "hf download org/absent" in r.text
            r = await c.post("/v1/systemone", json={**REQ, "model": "b"})
            assert r.status_code == 503 and "~/no/such/folder does not exist" in r.text
            assert (await c.post("/v1/systemone", json={**REQ, "model": "mock"})).status_code == 200


async def test_installed_runtime_launches_and_answers(plugin):
    app = create_app(Config.model_validate({
        "upstreams": {"f": {"runtime": "fake", "port": free_port()}},
        "models": {"m": {"backend": "systemone_http", "upstream": "f"}}}), api_key="")
    async with app.router.lifespan_context(app):
        async with await client_for(app) as c:
            r = await c.post("/v1/systemone", json={**REQ, "model": "m"})
            assert r.status_code == 200 and r.json()["model"] == "m"


def test_bad_plugins_are_named_and_built_ins_cannot_be_replaced(plugin, capsys):
    for name, message in (("broken", "failed to load"), ("wrong", "is not a"), ("renamed", "names must match")):
        with pytest.raises(ValidationError, match=message):
            up(runtime=name)
    assert runtimes.get("kev") is runtimes.BUILTIN["kev"]
    assert runtimes.main([]) == 1
    out = capsys.readouterr().out
    assert "fake  (plugin, port 1)" in out and "error: runtime 'broken'" in out
