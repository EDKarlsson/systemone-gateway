"""Runtimes: named recipes for starting and talking to a System One server, so models.yaml need not spell them out.

    upstreams:
      knowline: {runtime: knowline, model: PelaAI/KnowLine-31B-Gen2, port: 8080}

A runtime turns those few settings into the ordinary upstream settings (base_url, launch command, health and unload
paths). It starts nothing itself: processes, health checks and the one-large-model rule work as for a hand-written
upstream, and any setting written in models.yaml wins over the runtime's.

Another package adds a runtime by exposing a `Runtime` object under the entry point group `systemone_gateway.runtimes`:

    [project.entry-points."systemone_gateway.runtimes"]
    my-server = "my_package:RUNTIME"

It is imported only when models.yaml names it (or by `systemone-gateway runtimes`, which lists them all).
"""
import os
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib.metadata import PackageNotFoundError, entry_points, version
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

GROUP = "systemone_gateway.runtimes"


@dataclass(frozen=True)
class Settings:
    """What models.yaml says about an upstream that names a runtime."""
    port: int
    model: str | None = None           # as written: a Hugging Face repo id (optionally @revision) or a local path
    options: dict[str, Any] = field(default_factory=dict)

    @property
    def weights(self) -> str:
        """The model as a launch argument: a local path stays as it is, a repo id becomes an `hf://` reference,
        which the launch replaces with the repo's folder in the local Hugging Face cache."""
        m = self.model or ""
        if m.startswith("hf://"):
            return m
        if m.startswith(("/", "~", ".")) or os.path.isdir(os.path.expanduser(m)):
            # An absolute path: the launch may run in another folder (glide's checkout), where a relative one breaks.
            return os.path.abspath(os.path.expanduser(m))
        return f"hf://{m}"


@dataclass(frozen=True)
class Runtime:
    name: str
    summary: str
    port: int                                        # default port
    build: Callable[[Settings], dict[str, Any]]      # -> UpstreamConfig fields, without base_url
    needs_model: bool = False
    options: dict[str, str] = field(default_factory=dict)      # option name -> what it does
    required: tuple[str, ...] = ()                   # options that must be given


def _unsloth(s: Settings) -> dict:
    # The first request may download the model, hence the long timeout.
    return {"kind": "unsloth", "token_env": "UNSLOTH_TOKEN", "health_path": "/api/settings/systemone",
            "unload_path": "/api/settings/systemone/unload", "request_timeout_s": 3600}


def _omlx(s: Settings) -> dict:
    return {"kind": "omlx", "token_env": "OMLX_API_KEY", "health_path": "/health",
            "unload_path": "/v1/models/{model}/unload", "request_timeout_s": 1800}


def _llama_router(s: Settings) -> dict:
    return {"kind": "llama-router", "health_path": "/health", "unload_path": "/models/unload?wait=1",
            "load_path": "/models/load",
            "launch": {"command": ["llama-server", "--models-preset", str(s.options.get("preset", "llama-presets.ini")),
                                   "--port", str(s.port), "--models-max", str(s.options.get("models_max", 2))],
                       "startup_timeout_s": 120}}


def _knowline(s: Settings) -> dict:
    # `python -m` from the snapshot folder, not a path to the script: snapshot files are symlinks into blobs/, and
    # Python would look for knowline_layout.py there. No `accelerate`: with it transformers loads through a device
    # map, which on a 128 GB Mac pushed swap up by 56 GB for the 31B model; without it the load used no swap.
    return {"health_path": "/health", "request_timeout_s": 900,
            "launch": {"command": ["uv", "run", "--no-project", "--python", "3.12", "--with", "transformers==5.12.1",
                                   "--with", "torch==2.16.0", "--with", "requests", "--with", "jinja2",
                                   "python", "-m", "knowline_server", "--model", ".", "--backend", "hf",
                                   "--device", str(s.options.get("device", "mps")),
                                   "--temperatures", "temperatures.json", "--port", str(s.port)],
                       "cwd": s.weights, "startup_timeout_s": 900}}


def _glide(s: Settings) -> dict:
    return {"health_path": "/health",
            "launch": {"command": ["uv", "run", "--no-project", "--python", "3.12", "--with-requirements",
                                   "requirements.txt", "python", "-m", "glide_mlx.server", "--port", str(s.port),
                                   "--model", s.weights],
                       "cwd": str(s.options["checkout"]), "startup_timeout_s": 900}}


def _kev_run(s: Settings) -> str:
    # kev.serve takes a repo id itself (it downloads), or a local folder, made absolute since it runs in the checkout.
    w = s.weights
    return s.model if w.startswith("hf://") else w


def _kev(s: Settings) -> dict:
    return {"launch": {"command": ["uv", "run", "--extra", "serve", "python", "-m", "kev.serve", "--run", _kev_run(s),
                                   "--port", str(s.port)],
                       "cwd": str(s.options["checkout"]), "startup_timeout_s": 900}}


def _self_requirement() -> list[str]:
    """uv arguments that install this package with its mlx extra: the checkout it runs from, else the release."""
    root = Path(__file__).resolve().parents[2]
    if (root / "pyproject.toml").is_file() and (root / "src" / "systemone_gateway").is_dir():
        return ["--with-editable", f"{root}[mlx]"]
    try:
        return ["--with", f"systemone-gateway[mlx]=={version('systemone-gateway')}"]
    except PackageNotFoundError:
        return ["--with", "systemone-gateway[mlx]"]


def _wrap(s: Settings) -> dict:
    return {"health_path": "/health",
            "launch": {"command": ["uv", "run", "--no-project", "--python", "3.12", *_self_requirement(),
                                   "python", "-m", "systemone_gateway.wrap", "--port", str(s.port),
                                   "--name", str(s.options.get("name", s.options["class"])),
                                   "--class", str(s.options["class"]),
                                   "--module", f"{s.weights.rstrip('/')}/{s.options['module']}", "--model", s.weights],
                       "startup_timeout_s": 600}}


_CHECKOUT = "folder of a git clone of the server's repo"
BUILTIN: dict[str, Runtime] = {r.name: r for r in (
    Runtime("unsloth", "Unsloth Studio; start it yourself", 8888, _unsloth),
    Runtime("omlx", "oMLX (the macOS app); start it yourself", 9111, _omlx),
    Runtime("llama-router", "llama-server in router mode over decision GGUFs", 8090, _llama_router,
            options={"preset": "router preset file (default llama-presets.ini)",
                     "models_max": "models loaded at once (default 2)"}),
    Runtime("knowline", "PelaAI's front end, shipped in the KnowLine model repo, on transformers", 8080, _knowline,
            needs_model=True, options={"device": "torch device (default mps)"}),
    Runtime("glide", "glide-mlx's server", 8790, _glide, needs_model=True,
            options={"checkout": _CHECKOUT}, required=("checkout",)),
    Runtime("kev", "kev.serve", 8008, _kev, needs_model=True,
            options={"checkout": _CHECKOUT}, required=("checkout",)),
    Runtime("wrap", "systemone_gateway.wrap around a model repo's own Python decision class (MLX)", 8791, _wrap,
            needs_model=True, required=("module", "class"),
            options={"module": "Python file in the model repo", "class": "decision class in that file",
                     "name": "name the server reports"}),
)}


def _plugins() -> dict[str, Any]:
    return {ep.name: ep for ep in entry_points(group=GROUP) if ep.name not in BUILTIN}


def _load(ep) -> Runtime:
    try:
        rt = ep.load()
    except Exception as e:             # a broken plugin is reported by name, not as a bare traceback
        raise ValueError(f"runtime {ep.name!r} ({ep.value}) failed to load: {type(e).__name__}: {e}") from e
    if not isinstance(rt, Runtime):
        raise ValueError(f"runtime {ep.name!r}: {ep.value} is not a systemone_gateway.runtimes.Runtime")
    if rt.name != ep.name:          # models.yaml names the entry point, so the listing must show that name
        raise ValueError(f"runtime {ep.name!r}: {ep.value} calls itself {rt.name!r}; the names must match")
    return rt


def get(name: str) -> Runtime:
    if name in BUILTIN:
        return BUILTIN[name]
    plugins = _plugins()
    if name not in plugins:
        raise ValueError(f"unknown runtime {name!r}; known: {sorted([*BUILTIN, *plugins])}")
    return _load(plugins[name])


def expand(data: dict[str, Any]) -> dict[str, Any]:
    """Upstream settings as written in models.yaml -> the same settings with the runtime's filled in beneath them."""
    rt = get(data["runtime"])
    where = f"runtime {rt.name!r}"
    options = dict(data.get("options") or {})
    args = options.pop("args", [])
    if not isinstance(args, list):
        raise ValueError(f"{where}: option `args` must be a list")
    if unknown := sorted(set(options) - set(rt.options)):
        raise ValueError(f"{where}: unknown options {unknown}; known: {sorted([*rt.options, 'args'])}")
    if missing := [o for o in rt.required if not options.get(o)]:
        raise ValueError(f"{where}: needs options {missing}")
    if rt.needs_model and not data.get("model"):
        raise ValueError(f"{where}: needs `model` (a Hugging Face repo id or a local folder)")
    if not rt.needs_model and data.get("model"):
        raise ValueError(f"{where}: takes no `model`; it serves several, named by each model's `upstream_model`")

    port = data.get("port")
    if data.get("base_url"):
        url = urlsplit(data["base_url"])
        url_port = url.port or {"http": 80, "https": 443}.get(url.scheme)   # no port in the URL: the scheme's
        if port is not None and url_port != int(port):
            raise ValueError(f"{where}: `port` {port} and `base_url` {data['base_url']} disagree; give one of them")
        port = port or url_port
    port = int(port or rt.port)

    built = rt.build(Settings(port, data.get("model"), options))
    launch = built.get("launch")
    if "launch" in data and data["launch"] is None:
        # `launch: null` in the file: a server managed elsewhere, so the gateway must never start the runtime's own.
        if args:
            raise ValueError(f"{where}: option `args` has no command to add to with `launch: null`")
        built = {**built, "launch": None}
    else:
        if args:
            if not launch:
                raise ValueError(f"{where}: option `args` needs a runtime that launches a server")
            launch = {**launch, "command": [*launch["command"], *map(str, args)]}
        if launch or data.get("launch"):
            built = {**built, "launch": {**(launch or {}), **(data.get("launch") or {})}}
    return {"base_url": f"http://127.0.0.1:{port}", **built, **{k: v for k, v in data.items() if k != "launch"}}


def main(argv: list[str] | None = None) -> int:
    """`systemone-gateway runtimes`: list the built-in and installed runtimes."""
    import argparse
    argparse.ArgumentParser(prog="systemone-gateway runtimes", description=main.__doc__).parse_args(argv)
    failed = 0
    rows: list[tuple[Runtime, str]] = [(r, "built in") for r in BUILTIN.values()]
    for ep in _plugins().values():
        try:
            rows.append((_load(ep), f"from {ep.dist.name}" if ep.dist else "plugin"))
        except ValueError as e:
            failed = 1
            print(f"error: {e}")
    for r, origin in rows:
        print(f"{r.name}  ({origin}, port {r.port}{', needs model' if r.needs_model else ''})\n    {r.summary}")
        for o, text in r.options.items():
            print(f"    options.{o}{' (required)' if o in r.required else ''}: {text}")
    return failed
