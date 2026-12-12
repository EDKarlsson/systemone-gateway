"""One System One server process/endpoint, shared by every model it serves.

With a `launch` block the gateway starts the server on first use, waits until `health_path` answers 200,
and stops it (and its process group) on shutdown. Without one, it only checks that the server answers.
"""
import asyncio
import os
import signal
import time

import httpx

from ..config import UpstreamConfig
from .base import BackendUnavailable


class Upstream:
    def __init__(self, key: str, cfg: UpstreamConfig):
        self.key, self.cfg = key, cfg
        self.base_url = cfg.base_url.rstrip("/")
        token = cfg.token()
        self.client = httpx.AsyncClient(timeout=cfg.request_timeout_s,
                                        headers={"authorization": f"Bearer {token}"} if token else None)
        self.proc: asyncio.subprocess.Process | None = None
        self.ready = False
        self._lock = asyncio.Lock()

    async def _healthy(self) -> bool:
        try:
            r = await self.client.get(f"{self.base_url}{self.cfg.health_path}", timeout=5)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    async def ensure(self) -> None:
        async with self._lock:
            if self.ready and (self.proc is None or self.proc.returncode is None):
                return
            self.ready = False
            if await self._healthy():          # already running: started by hand, or by us earlier
                self.ready = True
                return
            if self.cfg.launch is None:
                raise BackendUnavailable(f"{self.base_url} is not answering and no launch command is configured")
            try:
                await self._launch()
            except BaseException:
                await self.stop()
                raise
            self.ready = True

    async def _launch(self) -> None:
        lc = self.cfg.launch
        try:
            self.proc = await asyncio.create_subprocess_exec(
                *lc.command, cwd=lc.resolved_cwd(), env={**os.environ, **lc.env},
                start_new_session=True)        # own process group, so stop() also ends its children
        except OSError as e:
            raise BackendUnavailable(f"could not run {lc.command[0]!r}: {e}") from e
        deadline = time.monotonic() + lc.startup_timeout_s
        while time.monotonic() < deadline:
            if self.proc.returncode is not None:
                raise BackendUnavailable(f"launch command exited with code {self.proc.returncode} before it was ready")
            if await self._healthy():
                return
            await asyncio.sleep(1)
        raise BackendUnavailable(f"not ready after {lc.startup_timeout_s:.0f}s")

    def mark_down(self) -> None:
        self.ready = False

    async def stop(self) -> None:
        self.ready = False
        p, self.proc = self.proc, None
        if p is None or p.returncode is not None:
            return
        try:
            os.killpg(p.pid, signal.SIGTERM)
            await asyncio.wait_for(p.wait(), 20)
        except (ProcessLookupError, asyncio.TimeoutError):
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    async def close(self) -> None:
        await self.stop()
        await self.client.aclose()
