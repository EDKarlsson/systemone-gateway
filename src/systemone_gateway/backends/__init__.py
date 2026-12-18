"""Build the backends (and the shared upstreams they use) from a Config."""
from ..config import Config
from .base import Backend, BackendRejected, BackendUnavailable
from .mock import MockBackend
from .systemone_http import SystemOneHTTPBackend
from .upstream import Upstream

KINDS = {"mock", "systemone_http"}


def check(cfg: Config) -> None:
    """Raise ValueError for a model build_all cannot build. Runs before anything is created."""
    for name, m in cfg.models.items():
        if m.backend not in KINDS:
            raise ValueError(f"model {name!r}: unknown backend {m.backend!r}; known: {sorted(KINDS)}")
        if m.backend == "systemone_http" and cfg.upstream_for(name) is None:
            raise ValueError(f"model {name!r}: systemone_http needs `upstream` or `base_url`")


_FROM_CFG = object()


def build_all(cfg: Config, old_backends: dict[str, Backend] | None = None,
              old_upstreams: dict[str, Upstream] | None = None,
              log_dir: str | None | object = _FROM_CFG) -> tuple[dict[str, Backend], dict[str, Upstream]]:
    """Backends and upstreams for `cfg`. `log_dir` overrides cfg.server.log_dir. On a reload, pass the running ones: an upstream whose key and settings
    are unchanged is reused (its process and client stay), and so is a backend whose settings and upstream are."""
    check(cfg)
    old_backends, old_upstreams = old_backends or {}, old_upstreams or {}
    log_dir = cfg.server.log_dir if log_dir is _FROM_CFG else log_dir    # an explicit None means "no file logs"
    upstreams: dict[str, Upstream] = {}
    backends: dict[str, Backend] = {}
    for name, m in cfg.models.items():
        old = old_backends.get(name)
        if m.backend == "mock":
            b = old if isinstance(old, MockBackend) and old.cfg == m else MockBackend(name, m)
        else:
            key, ucfg = cfg.upstream_for(name)
            if key not in upstreams:
                prev = old_upstreams.get(key)
                upstreams[key] = prev if prev is not None and prev.cfg == ucfg else Upstream(key, ucfg, log_dir)
            up = upstreams[key]
            same = isinstance(old, SystemOneHTTPBackend) and old.upstream is up
            b = old if same and old.cfg == m else SystemOneHTTPBackend(name, m, up)
            if same and b is not old:              # settings changed, server did not: keep what is known of it
                b.status, b.last_error = old.status, old.last_error
            elif b is not old and up is old_upstreams.get(key) and up.ready:
                b.status = "ready"                 # new model on a running upstream: start() would only confirm it
        backends[name] = b
    return backends, upstreams


__all__ = ["Backend", "BackendRejected", "BackendUnavailable", "Upstream", "build_all", "check"]
