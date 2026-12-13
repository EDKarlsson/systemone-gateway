"""systemone-gateway [--config models.yaml] [--host H] [--port P]
systemone-gateway check [--url URL] [--model NAME ...]   (see systemone_gateway.check)
systemone-gateway bench [--set FILE] [--model NAME ...] (see systemone_gateway.bench)"""
import argparse
import sys

import uvicorn

from .app import create_app
from .config import load


def main() -> None:
    if sys.argv[1:2] == ["check"]:
        from .check import main as check
        sys.exit(check(sys.argv[2:]))
    if sys.argv[1:2] == ["bench"]:
        from .bench import main as bench
        sys.exit(bench(sys.argv[2:]))
    ap = argparse.ArgumentParser(prog="systemone-gateway", description="systemone-gateway: one endpoint for many System One decision models")
    ap.add_argument("--config", default="models.yaml")
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    ap.add_argument("--log-dir", help='overrides server.log_dir; "" turns file logging off')
    a = ap.parse_args()
    cfg = load(a.config)
    if a.log_dir is not None:
        cfg.server.log_dir = a.log_dir or None
    uvicorn.run(create_app(cfg), host=a.host or cfg.server.host, port=a.port or cfg.server.port)


if __name__ == "__main__":
    main()
