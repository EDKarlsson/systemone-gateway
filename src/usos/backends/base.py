"""The interface every backend implements."""
import abc
from typing import Literal

from ..config import ModelConfig
from ..schema import SystemOneRequest

Status = Literal["stopped", "starting", "ready", "error"]


class BackendUnavailable(RuntimeError):
    """The backend could not be started or reached (HTTP 503)."""


class BackendRejected(ValueError):
    """The backend refused the request as invalid (HTTP 422). `detail` is passed to the client."""

    def __init__(self, detail, status: int = 422):
        super().__init__(str(detail))
        self.detail, self.status = detail, status


class Backend(abc.ABC):
    kind: str = "base"

    def __init__(self, name: str, cfg: ModelConfig):
        self.name, self.cfg = name, cfg
        self.status: Status = "stopped"
        self.last_error: str | None = None

    async def start(self) -> None:
        """Make the backend ready to answer. Idempotent; concurrent callers share one start."""
        self.status = "ready"

    @abc.abstractmethod
    async def decide(self, req: SystemOneRequest) -> dict:
        """Answer one request. Returns a System One response body. Called only after start()."""

    async def stop(self) -> None:
        self.status = "stopped"

    def info(self) -> dict:
        d = {"name": self.name, "backend": self.kind, "status": self.status, "description": self.cfg.description}
        if self.cfg.large:
            d["large"] = True
        if self.cfg.license:
            d["license"] = self.cfg.license
        if self.last_error:
            d["error"] = self.last_error
        return d
