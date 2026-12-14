"""Read the gateway's log files for the dashboard (issue #16, SPEC 3.4).

Only files directly inside `server.log_dir` whose names look like `<name>.log` or `<name>.log.<n>` (rotated) are
served, and a requested name must be one of them: names are looked up in the listing, never joined into a path
from request input. Symlinks are skipped and files are opened with O_NOFOLLOW, so a link placed in the log
directory cannot point the dashboard at another file.

Request lines written by app.py look like
    2026-12-13 08:19:47,908 WARNING systemone-gateway: POST /v1/systemone 503 12ms model=kev-4b id=ab12 error=...
and are parsed for the level, model and status filters. Lines from upstream servers are free text: only the text
filter applies to them.
"""
import asyncio
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

NAME_RE = re.compile(r"^[A-Za-z0-9_.-]+\.log(\.[0-9]+)?$")
LINE_RE = re.compile(r"^(?P<time>\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+) (?P<level>[A-Z]+) (?P<logger>[\w.-]+): (?P<msg>.*)$")
REQ_RE = re.compile(r"^(?P<method>[A-Z]+) (?P<path>\S+) (?P<status>\d{3}) (?P<ms>\d+)ms(?: model=(?P<model>\S+))?")
MAX_TAIL = 5000
MAX_TAIL_BYTES = 8 * 1024 * 1024   # a tail never reads more than this per file, even without newlines
CHUNK = 64 * 1024
LEVELS = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


class LogNotFound(LookupError):
    pass


def list_logs(log_dir: str | None) -> list[dict]:
    """Current log files first (gateway.log, then upstreams), each followed by its rotated copies."""
    if not log_dir or not os.path.isdir(log_dir):
        return []
    out = []
    with os.scandir(log_dir) as it:
        for e in it:
            if NAME_RE.match(e.name) and e.is_file(follow_symlinks=False):
                st = e.stat(follow_symlinks=False)
                out.append({"name": e.name, "size": st.st_size, "modified": st.st_mtime})

    def key(d):
        m = NAME_RE.match(d["name"])                # group 1 is only a terminal ".N" rotation suffix
        n = m.group(1)
        base = d["name"][:-len(n)] if n else d["name"]
        return (base != "gateway.log", base, int(n[1:]) if n else 0)
    return sorted(out, key=key)


def _resolve(log_dir: str | None, name: str) -> Path:
    if not any(d["name"] == name for d in list_logs(log_dir)):
        raise LogNotFound(name)
    return Path(log_dir) / name                     # name is one of the listed plain names, no separators


def _open(path: Path):
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    return os.fdopen(fd, "rb")


def _last_lines(path: Path, n: int) -> list[str]:
    """The last n lines of one file, reading backwards in chunks."""
    chunks, newlines, read = [], 0, 0
    with _open(path) as f:
        f.seek(0, os.SEEK_END)
        pos = f.tell()
        while pos > 0 and newlines <= n and read < MAX_TAIL_BYTES:
            step = min(CHUNK, pos)
            pos -= step
            f.seek(pos)
            chunk = f.read(step)
            chunks.append(chunk)
            newlines += chunk.count(b"\n")
            read += len(chunk)
    lines = b"".join(reversed(chunks)).decode("utf-8", "replace").splitlines()
    return lines[-n:] if n else []


def tail(log_dir: str | None, name: str, n: int) -> list[str]:
    """The last n lines of `name`. For a current file shorter than n, older lines come from its rotated copies
    (name.1, name.2, ...), as logging.handlers.RotatingFileHandler writes them."""
    n = max(0, min(n, MAX_TAIL))
    path = _resolve(log_dir, name)
    lines = _last_lines(path, n)
    if NAME_RE.match(name).group(1) is None:        # a current file: continue into its rotations
        listed = {d["name"] for d in list_logs(log_dir)}
        i = 1
        while len(lines) < n and f"{name}.{i}" in listed:
            lines = _last_lines(Path(log_dir) / f"{name}.{i}", n - len(lines)) + lines
            i += 1
    return lines


@dataclass
class Line:
    text: str
    time: str | None = None
    level: str | None = None
    model: str | None = None
    status: int | None = None


def parse(text: str) -> Line:
    m = LINE_RE.match(text)
    if not m:
        return Line(text)
    line = Line(text, time=m["time"], level=m["level"])
    r = REQ_RE.match(m["msg"])
    if r:
        line.model, line.status = r["model"], int(r["status"])
    return line


def valid_level(level: str | None) -> bool:
    return not level or level.upper() in LEVELS


def matches(line: Line, level: str | None = None, model: str | None = None, status: str | None = None,
            q: str | None = None) -> bool:
    """level: that level or worse. status: "200", "4xx" or "5xx". q: case-insensitive substring."""
    if level:
        level = level.upper()
        if line.level is None or line.level not in LEVELS or LEVELS.index(line.level) < LEVELS.index(level):
            return False
    if model and line.model != model:
        return False
    if status:
        if line.status is None:
            return False
        if status.endswith("xx"):
            if str(line.status)[0] != status[0]:
                return False
        elif str(line.status) != status:
            return False
    if q and q.lower() not in line.text.lower():
        return False
    return True


def _event(raw: bytes) -> str:
    return "data: " + json.dumps(raw.decode("utf-8", "replace")) + "\n\n"


async def follow(log_dir: str | None, name: str, poll_s: float = 0.5):
    """Yield SSE messages for lines appended to `name` after the call. Reopens the file when it is rotated or
    truncated. Ends when the file disappears from the listing."""
    path = _resolve(log_dir, name)
    f = _open(path)
    f.seek(0, os.SEEK_END)
    ino, partial = os.fstat(f.fileno()).st_ino, b""
    yield ": following " + name + "\n\n"            # comment line: lets the client see the stream is open
    try:
        while True:
            chunk = await asyncio.to_thread(f.read, CHUNK)  # file reads stay off the event loop
            if chunk:
                data = partial + chunk
                *complete, partial = data.split(b"\n")
                for raw in complete:
                    yield _event(raw)
                continue
            await asyncio.sleep(poll_s)
            try:
                st = os.stat(path, follow_symlinks=False)
            except FileNotFoundError:
                st = None
            if st is None or st.st_ino != ino:      # rotated or removed: drain what the old file still has
                rest = partial + await asyncio.to_thread(f.read)
                for raw in rest.split(b"\n"):
                    if raw:
                        yield _event(raw)
                partial = b""
                if st is None:
                    return
            if st.st_ino != ino or st.st_size < f.tell():   # rotated or truncated: start the new file
                f.close()
                try:
                    f = _open(path)
                except OSError:                     # replaced by a link or removed: stop following
                    return
                ino, partial = os.fstat(f.fileno()).st_ino, b""
    finally:
        f.close()
