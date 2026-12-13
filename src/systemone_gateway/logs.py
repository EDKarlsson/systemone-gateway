"""File logging: the gateway's own log (gateway.log, rotated) and one file per launched upstream (<upstream>.log)."""
import logging
import logging.handlers
import re
from pathlib import Path

log = logging.getLogger("systemone-gateway")
FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"
_file_handler: logging.Handler | None = None


def setup(log_dir: str | None, level: int = logging.INFO) -> None:
    """Log `systemone-gateway` (and uvicorn's errors) to stderr and, when log_dir is set, to <log_dir>/gateway.log."""
    global _file_handler
    log.setLevel(level)
    if not any(getattr(h, "_gateway_console", False) for h in log.handlers):
        console = logging.StreamHandler()
        console.setFormatter(logging.Formatter(FORMAT))
        console._gateway_console = True
        log.addHandler(console)
    if log_dir and _file_handler is None:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        _file_handler = logging.handlers.RotatingFileHandler(Path(log_dir) / "gateway.log", maxBytes=10_000_000,
                                                             backupCount=5, encoding="utf-8")
        _file_handler.setFormatter(logging.Formatter(FORMAT))
        log.addHandler(_file_handler)
    log.propagate = False


def attach_uvicorn() -> None:
    """uvicorn sets up its loggers when it starts; call this after that (app startup) to copy its errors to the file."""
    if _file_handler is not None:
        lg = logging.getLogger("uvicorn.error")
        if _file_handler not in lg.handlers:
            lg.addHandler(_file_handler)


def upstream_log_path(log_dir: str | None, key: str) -> Path | None:
    if not log_dir:
        return None
    return Path(log_dir) / (re.sub(r"[^A-Za-z0-9._-]+", "_", key) + ".log")
