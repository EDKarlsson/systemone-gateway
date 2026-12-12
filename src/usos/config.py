"""Load models.yaml."""
import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field


class LaunchConfig(BaseModel):
    command: list[str]
    cwd: str | None = None
    env: dict[str, str] = Field(default_factory=dict)
    startup_timeout_s: float = 600

    def resolved_cwd(self) -> str | None:
        return os.path.expanduser(self.cwd) if self.cwd else None


class ModelConfig(BaseModel):
    backend: str
    start: Literal["lazy", "eager"] = "lazy"
    description: str = ""
    license: str | None = None
    # systemone_http
    base_url: str | None = None
    upstream_model: str | None = None
    request_timeout_s: float = 300
    launch: LaunchConfig | None = None
    # free-form options for other backends
    options: dict[str, Any] = Field(default_factory=dict)


class ServerConfig(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8700
    default_model: str | None = None


class Config(BaseModel):
    server: ServerConfig = Field(default_factory=ServerConfig)
    models: dict[str, ModelConfig] = Field(min_length=1)


def load(path: str | Path) -> Config:
    with open(path) as f:
        cfg = Config.model_validate(yaml.safe_load(f))
    if cfg.server.default_model and cfg.server.default_model not in cfg.models:
        raise ValueError(f"default_model {cfg.server.default_model!r} is not in models")
    return cfg
