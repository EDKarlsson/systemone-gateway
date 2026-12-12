"""Backend registry: maps the `backend:` field of models.yaml to a class."""
from ..config import ModelConfig
from .base import Backend, BackendRejected, BackendUnavailable
from .mock import MockBackend
from .systemone_http import SystemOneHTTPBackend

BACKENDS: dict[str, type[Backend]] = {
    MockBackend.kind: MockBackend,
    SystemOneHTTPBackend.kind: SystemOneHTTPBackend,
}


def build(name: str, cfg: ModelConfig) -> Backend:
    try:
        cls = BACKENDS[cfg.backend]
    except KeyError:
        raise ValueError(f"model {name!r}: unknown backend {cfg.backend!r}; known: {sorted(BACKENDS)}") from None
    return cls(name, cfg)


__all__ = ["Backend", "BackendRejected", "BackendUnavailable", "BACKENDS", "build"]
