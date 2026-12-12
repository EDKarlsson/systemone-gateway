"""Proxy to any server that already speaks POST /v1/systemone (kev.serve, a clef server, a hosted endpoint).

With a `launch` block the gateway starts that server as a child process on first use (or at boot with
start: eager), waits until GET /v1/models answers, and stops it on shutdown.
"""
import asyncio
import os
import signal
import time

import httpx

from ..schema import SystemOneRequest
from .base import Backend, BackendRejected, BackendUnavailable


class SystemOneHTTPBackend(Backend):
    kind = "systemone_http"

    def __init__(self, name, cfg):
        super().__init__(name, cfg)
        if not cfg.base_url:
            raise ValueError(f"model {name!r}: systemone_http needs base_url")
        self.base_url = cfg.base_url.rstrip("/")
        self.client = httpx.AsyncClient(timeout=cfg.request_timeout_s)
        self.proc: asyncio.subprocess.Process | None = None
        self._start_lock = asyncio.Lock()

    async def _reachable(self) -> bool:
        try:
            r = await self.client.get(f"{self.base_url}/v1/models", timeout=5)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    async def start(self) -> None:
        async with self._start_lock:
            if self.status == "ready" and (self.proc is None or self.proc.returncode is None):
                return
            self.status, self.last_error = "starting", None
            try:
                if await self._reachable():          # already running (started by hand, or by us earlier)
                    self.status = "ready"
                    return
                if self.cfg.launch is None:
                    raise BackendUnavailable(f"{self.base_url} is not answering and no launch command is configured")
                await self._launch()
                self.status = "ready"
            except Exception as e:
                self.status, self.last_error = "error", str(e)
                await self._kill()
                raise BackendUnavailable(str(e)) from e

    async def _launch(self) -> None:
        lc = self.cfg.launch
        self.proc = await asyncio.create_subprocess_exec(
            *lc.command, cwd=lc.resolved_cwd(), env={**os.environ, **lc.env},
            start_new_session=True)              # own process group, so stop() also ends its children
        deadline = time.monotonic() + lc.startup_timeout_s
        while time.monotonic() < deadline:
            if self.proc.returncode is not None:
                raise BackendUnavailable(f"launch command exited with code {self.proc.returncode} before it was ready")
            if await self._reachable():
                return
            await asyncio.sleep(1)
        raise BackendUnavailable(f"not ready after {lc.startup_timeout_s:.0f}s")

    async def decide(self, req: SystemOneRequest) -> dict:
        body = req.model_dump(mode="json", exclude_none=False)
        body["model"] = self.cfg.upstream_model or self.name
        try:
            r = await self.client.post(f"{self.base_url}/v1/systemone", json=body)
        except httpx.HTTPError as e:
            self.status, self.last_error = "error", f"{type(e).__name__}: {e}"
            raise BackendUnavailable(self.last_error) from e
        if r.status_code == 422:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            raise BackendRejected(detail)
        if r.status_code != 200:
            raise BackendUnavailable(f"upstream returned HTTP {r.status_code}: {r.text[:300]}")
        out = r.json()
        if isinstance(out, dict):
            out["model"] = self.name             # report the public name, not the upstream one
        return out

    async def _kill(self) -> None:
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

    async def stop(self) -> None:
        await self._kill()
        await self.client.aclose()
        self.status = "stopped"
