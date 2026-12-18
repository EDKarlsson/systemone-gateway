"""A stand-in for a third-party runtime package: launches tests/fake_upstream.py."""
import sys
from pathlib import Path

from systemone_gateway.runtimes import Runtime

FAKE = str(Path(__file__).parent.parent / "fake_upstream.py")


def build(s):
    return {"health_path": "/health", "launch": {"command": [sys.executable, FAKE, str(s.port)]}}


RUNTIME = Runtime("fake", "the fake upstream", 1, build)
NOT_A_RUNTIME = object()
