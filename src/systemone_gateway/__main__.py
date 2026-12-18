"""systemone-gateway [--config models.yaml] [--host H] [--port P]
systemone-gateway check [--url URL] [--model NAME ...]   (see systemone_gateway.check)
systemone-gateway bench [--set FILE] [--model NAME ...] (see systemone_gateway.bench)
systemone-gateway runtimes                              (see systemone_gateway.runtimes)"""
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
    if sys.argv[1:2] == ["runtimes"]:
        from .runtimes import main as runtimes
        sys.exit(runtimes(sys.argv[2:]))
    ap = argparse.ArgumentParser(prog="systemone-gateway", description="systemone-gateway: one endpoint for many System One decision models")
    ap.add_argument("--config", default="models.yaml")
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    ap.add_argument("--log-dir", help='overrides server.log_dir; "" turns file logging off')
    ap.add_argument("--no-dashboard", action="store_true", help="turn off the dashboard (/ui) and admin API (/admin/api)")
    a = ap.parse_args()
    cfg = load(a.config)
    if a.log_dir is not None:
        cfg.server.log_dir = a.log_dir or None
    cfg.server.host = a.host or cfg.server.host     # set before create_app: the dashboard guard depends on the bind
    cfg.server.port = a.port or cfg.server.port
    if a.no_dashboard:
        cfg.server.dashboard = False
    uvicorn.run(create_app(cfg, config_path=a.config), host=cfg.server.host, port=cfg.server.port)


if __name__ == "__main__":
    main()
