"""Recent /v1/systemone requests, kept in memory for the dashboard (issue #17).

A bounded ring buffer: the newest `size` requests, nothing on disk, gone on restart. Request bodies are kept only
when `server.keep_request_bodies` is true, because they may hold user data.
"""
import math
import time
from collections import deque
from dataclasses import asdict, dataclass, replace

SIZE = 500


@dataclass
class Entry:
    time: float            # epoch seconds, when the request finished
    model: str | None
    status: int
    ms: float
    id: str
    error: str | None = None
    body: dict | None = None


def percentile(values: list[float], p: float) -> float | None:
    """Nearest-rank percentile: the smallest value with at least p% of values at or below it."""
    if not values:
        return None
    s = sorted(values)
    return s[max(0, math.ceil(p / 100 * len(s)) - 1)]


class RecentRequests:
    def __init__(self, size: int = SIZE, keep_bodies: bool = False):
        self.size, self.keep_bodies = size, keep_bodies
        self._buf: deque[Entry] = deque(maxlen=size)

    def record(self, model: str | None, status: int, ms: float, rid: str, error: str | None = None,
               body: dict | None = None) -> None:
        self._buf.append(Entry(time.time(), model, status, round(ms, 1), rid, error,
                               body if self.keep_bodies else None))

    def set_keep_bodies(self, keep: bool) -> None:
        """Turning capture off also drops the bodies already kept, so turning it on later cannot show them."""
        self.keep_bodies = keep
        if not keep:
            for i, e in enumerate(self._buf):
                if e.body is not None:
                    self._buf[i] = replace(e, body=None)

    def __len__(self) -> int:
        return len(self._buf)

    def list(self, model: str | None = None, limit: int | None = None) -> list[dict]:
        """Newest first."""
        out = [asdict(e) for e in reversed(self._buf) if model is None or e.model == model]
        if not self.keep_bodies:
            for e in out:
                e.pop("body")
        return out[:limit] if limit is not None else out

    def summary(self) -> dict[str, dict]:
        """Per model over the buffer: count, errors (status 400 or more), error rate, p50 and p95 latency (ms).
        Latency covers every request, failed ones included. Requests without a model are left out."""
        by: dict[str, list[Entry]] = {}
        for e in self._buf:
            if e.model:
                by.setdefault(e.model, []).append(e)
        out = {}
        for name, es in sorted(by.items()):
            ms = [e.ms for e in es]
            errors = sum(e.status >= 400 for e in es)
            out[name] = {"count": len(es), "errors": errors, "error_rate": round(errors / len(es), 3),
                         "p50_ms": percentile(ms, 50), "p95_ms": percentile(ms, 95), "last": es[-1].time}
        return out
