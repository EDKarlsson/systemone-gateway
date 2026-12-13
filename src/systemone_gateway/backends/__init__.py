"""Build the backends (and the shared upstreams they use) from a Config."""
from ..config import Config
from .base import Backend, BackendRejected, BackendUnavailable
from .mock import MockBackend
from .systemone_http import SystemOneHTTPBackend
from .upstream import Upstream

KINDS = {"mock", "systemone_http"}


def build_all(cfg: Config) -> tuple[dict[str, Backend], dict[str, Upstream]]:
    upstreams: dict[str, Upstream] = {}
    backends: dict[str, Backend] = {}
    for name, m in cfg.models.items():
        if m.backend == "mock":
            backends[name] = MockBackend(name, m)
        elif m.backend == "systemone_http":
            found = cfg.upstream_for(name)
            if found is None:
                raise ValueError(f"model {name!r}: systemone_http needs `upstream` or `base_url`")
            key, ucfg = found
            if key not in upstreams:
                upstreams[key] = Upstream(key, ucfg, cfg.server.log_dir)
            backends[name] = SystemOneHTTPBackend(name, m, upstreams[key])
        else:
            raise ValueError(f"model {name!r}: unknown backend {m.backend!r}; known: {sorted(KINDS)}")
    return backends, upstreams


__all__ = ["Backend", "BackendRejected", "BackendUnavailable", "Upstream", "build_all"]
