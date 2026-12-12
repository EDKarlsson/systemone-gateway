"""usos [--config models.yaml] [--host H] [--port P]"""
import argparse

import uvicorn

from .app import create_app
from .config import load


def main() -> None:
    ap = argparse.ArgumentParser(prog="usos", description="Unified System One Server")
    ap.add_argument("--config", default="models.yaml")
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    a = ap.parse_args()
    cfg = load(a.config)
    uvicorn.run(create_app(cfg), host=a.host or cfg.server.host, port=a.port or cfg.server.port)


if __name__ == "__main__":
    main()
