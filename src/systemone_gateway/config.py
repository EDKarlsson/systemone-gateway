"""Load models.yaml."""
import glob
import os
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

import yaml
from pydantic import BaseModel, Field, model_validator

from . import runtimes


def local_path(value: str) -> str:
    """A launch argument or folder as a local path: a leading `~` is expanded, and `hf://org/name[@revision][/file]`
    becomes that repo's snapshot in the local Hugging Face cache (the revision `main` points to when none is given).
    Never downloads: raises FileNotFoundError, with the command to run, when the repo or file is not there."""
    if not value.startswith("hf://"):
        return os.path.expanduser(value) if value.startswith("~") else value
    org, _, rest = value[len("hf://"):].partition("/")
    name, _, file = rest.partition("/")
    name, _, rev = name.partition("@")
    repo = f"{org}/{name}"
    hub = os.environ.get("HF_HUB_CACHE") or os.path.join(
        os.path.expanduser(os.environ.get("HF_HOME") or "~/.cache/huggingface"), "hub")
    root = Path(hub) / f"models--{org}--{name}"
    ref = root / "refs" / (rev or "main")
    commit = ref.read_text().strip() if ref.is_file() else rev
    hits = glob.glob(f"{glob.escape(str(root / 'snapshots'))}/{glob.escape(commit)}*") if commit else []
    if len(hits) != 1:
        raise FileNotFoundError(f"{repo}{'@' + rev if rev else ''} is not in the Hugging Face cache; run: "
                                f"hf download {repo}{' --revision ' + rev if rev else ''}")
    path = os.path.join(hits[0], file) if file else hits[0]
    if not os.path.exists(path):
        raise FileNotFoundError(f"{repo} has no {file} in the Hugging Face cache; run: hf download {repo} {file}")
    return path


class LaunchConfig(BaseModel):
    command: list[str]
    cwd: str | None = None
    env: dict[str, str] = Field(default_factory=dict)
    startup_timeout_s: float = 600

    def resolved_cwd(self) -> str | None:
        return local_path(self.cwd) if self.cwd else None

    def resolved_command(self) -> list[str]:
        """The command with a leading `~` or `hf://` in each argument resolved, so configs need no absolute paths."""
        return [local_path(a) for a in self.command]


class UpstreamConfig(BaseModel):
    """A System One server that one or more models are served by (kev.serve, Unsloth, a llama-server router, ...)."""
    base_url: str
    launch: LaunchConfig | None = None
    token_env: str | None = None          # name of the env var holding a Bearer token; never the token itself
    health_path: str = "/v1/models"       # GET that answers 200 once the server is ready (llama-server: /health)
    request_timeout_s: float = 300
    # POST here with {"model": <upstream model>} to free one model's memory without stopping the server
    # (llama-server router: "/models/unload?wait=1"). `{model}` in the path is replaced by the upstream model
    # (oMLX: "/v1/models/{model}/unload"). Used by the one-large-model rule; see SPEC 3.3.
    unload_path: str | None = None
    # POST here with {"model": <upstream model>} to load a model ahead of its first request, from the dashboard
    # (llama-server router: "/models/load"). `{model}` is replaced as in unload_path. Unset: "load" only makes sure
    # the server is running, and the model loads on its first request.
    load_path: str | None = None
    # What the server is, so the dashboard can ask it which models it has loaded (SPEC 3.4). Unset: not asked.
    kind: Literal["llama-router", "unsloth", "omlx"] | None = None
    # Link to the server's own web UI on the dashboard. Unset: derived from `kind` (oMLX: <base_url>/admin;
    # Unsloth Studio and llama-server: <base_url>), else no link.
    ui_url: str | None = None
    # A named recipe (runtimes.py) that fills in every setting above that is not given here.
    runtime: str | None = None
    model: str | None = None              # what the runtime serves: a Hugging Face repo id, or a local folder
    port: int | None = None               # default: the runtime's
    options: dict[str, Any] = Field(default_factory=dict)      # the runtime's own; see `systemone-gateway runtimes`

    @model_validator(mode="before")
    @classmethod
    def _fill_from_runtime(cls, data):
        if not isinstance(data, dict):
            return data
        if data.get("runtime"):
            return runtimes.expand(data)
        if extra := [k for k in ("model", "port", "options") if data.get(k)]:
            raise ValueError(f"{extra} only apply with `runtime`")
        return data

    def token(self) -> str | None:
        return os.environ.get(self.token_env) if self.token_env else None


class ModelConfig(BaseModel):
    backend: str
    start: Literal["lazy", "eager"] = "lazy"
    large: bool = False                   # at most one large model is resident at a time (SPEC 3.3)
    description: str = ""
    license: str | None = None
    # systemone_http: either name a shared upstream, or give base_url (and optionally launch, token_env) inline
    upstream: str | None = None
    upstream_model: str | None = None     # the `model` value the upstream expects; defaults to this model's name
    base_url: str | None = None
    launch: LaunchConfig | None = None
    token_env: str | None = None
    health_path: str = "/v1/models"
    request_timeout_s: float = 300
    # free-form options for other backends
    options: dict[str, Any] = Field(default_factory=dict)


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8700
    default_model: str | None = None
    log_dir: str | None = None            # load() defaults it to "logs" next to the config file; "" or null: off
    # Dashboard (/ui) and admin API (/admin/api). Unset: on when bound to loopback; on a non-loopback bind only
    # with SYSTEMONE_GATEWAY_API_KEY set. false: always off. See SPEC 3.4.
    dashboard: bool | None = None
    allowed_hosts: list[str] = Field(default_factory=list)   # extra Host names the dashboard answers to
    # Keep each /v1/systemone request body with its entry in the in-memory recent-requests buffer (dashboard).
    # Off by default: bodies may hold user data.
    keep_request_bodies: bool = False


def _address(base_url: str) -> tuple[str, int | None]:
    """Where a base_url's server listens, with every loopback spelling (localhost, 127.x, ::1) as one host."""
    u = urlsplit(base_url)
    host = (u.hostname or "").lower()
    if host in ("localhost", "::1") or host.startswith("127."):
        host = "loopback"
    return host, u.port or {"http": 80, "https": 443}.get(u.scheme)


class Config(BaseModel):
    server: ServerConfig = Field(default_factory=ServerConfig)
    upstreams: dict[str, UpstreamConfig] = Field(default_factory=dict)
    models: dict[str, ModelConfig] = Field(min_length=1)

    @model_validator(mode="after")
    def _one_launch_per_address(self):
        # Two upstreams at one address where either launches a process: the second would find the first one's
        # server healthy and send its requests there (two `wrap` runtimes on the default port, say).
        seen: dict[tuple[str, int | None], str] = {}
        ups = dict(self.upstreams)
        for name in self.models:            # a model's inline base_url (and launch) is an upstream too
            if self.models[name].base_url:
                ups[f"model:{name}"] = self.upstream_for(name)[1]
        launched = {k for k, u in ups.items() if u.launch is not None}
        for key, u in ups.items():
            addr = _address(u.base_url)
            if (other := seen.get(addr)) and (key in launched or other in launched):
                raise ValueError(f"upstreams {other!r} and {key!r} share {u.base_url.rstrip('/')} and one of them "
                                 f"launches a server; give each its own `port`")
            seen.setdefault(addr, key)
        return self

    def upstream_for(self, name: str) -> tuple[str, UpstreamConfig] | None:
        """The (key, config) of the upstream that serves model `name`; an inline base_url gets its own key."""
        m = self.models[name]
        if m.upstream:
            return m.upstream, self.upstreams[m.upstream]
        if m.base_url:
            return f"model:{name}", UpstreamConfig(base_url=m.base_url, launch=m.launch, token_env=m.token_env,
                                                   health_path=m.health_path, request_timeout_s=m.request_timeout_s)
        return None


def load(path: str | Path) -> Config:
    with open(path) as f:
        cfg = Config.model_validate(yaml.safe_load(f))
    if "log_dir" not in cfg.server.model_fields_set:
        cfg.server.log_dir = "logs"
    if cfg.server.log_dir:
        cfg.server.log_dir = str((Path(path).resolve().parent / os.path.expanduser(cfg.server.log_dir)).resolve())
    validate(cfg)
    return cfg


def validate(cfg: Config) -> None:
    if cfg.server.default_model and cfg.server.default_model not in cfg.models:
        raise ValueError(f"default_model {cfg.server.default_model!r} is not in models")
    for name, m in cfg.models.items():
        if m.upstream and m.upstream not in cfg.upstreams:
            raise ValueError(f"model {name!r}: upstream {m.upstream!r} is not in upstreams")
        if m.upstream and m.base_url:
            raise ValueError(f"model {name!r}: give either upstream or base_url, not both")
