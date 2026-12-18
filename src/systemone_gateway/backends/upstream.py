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
from ..logs import log, upstream_log_path
from .base import BackendUnavailable


class Upstream:
    def __init__(self, key: str, cfg: UpstreamConfig, log_dir: str | None = None):
        self.key, self.cfg = key, cfg
        self.log_path = upstream_log_path(log_dir, key)
        self._log_file = None
        self.base_url = cfg.base_url.rstrip("/")
        token = cfg.token()
        self.client = httpx.AsyncClient(timeout=cfg.request_timeout_s,
                                        headers={"authorization": f"Bearer {token}"} if token else None)
        self.proc: asyncio.subprocess.Process | None = None
        self.ready = False
        self.last_health: tuple[float, bool] | None = None    # (unix time, answered 200), for the dashboard
        self.last_auth_error: int | None = None                # 401/403 from the health check: running, token wrong
        self.retired = False                  # set when a config reload removes or replaces this upstream
        # Set by a reload when retired upstreams at the same base_url are still draining: ensure() waits for it,
        # so this one never adopts a process that is about to be stopped.
        self.after_retired: list[asyncio.Event] = []
        self._lock = asyncio.Lock()

    async def _healthy(self) -> bool:
        try:
            r = await self.client.get(f"{self.base_url}{self.cfg.health_path}", timeout=5)
            ok = r.status_code == 200
            self.last_auth_error = r.status_code if r.status_code in (401, 403) else None
        except (httpx.HTTPError, RuntimeError):  # RuntimeError: a reload closed this client mid-probe
            ok, self.last_auth_error = False, None
        self.last_health = (time.time(), ok)
        return ok

    async def ensure(self) -> None:
        for e in self.after_retired:
            await e.wait()
        async with self._lock:
            if self.retired:                   # a request that began before a reload must not relaunch it
                raise BackendUnavailable("this upstream was removed or changed by a config reload; retry")
            if self.ready and (self.proc is None or self.proc.returncode is None):
                return
            self.ready = False
            if await self._healthy():          # already running: started by hand, or by us earlier
                self.ready = True
                log.info("upstream %s: already answering at %s", self.key, self.base_url)
                return
            if self.last_auth_error:
                env = self.cfg.token_env
                hint = (f"check {env}" + ("" if os.environ.get(env) else f" ({env} is not set)")) if env \
                    else "set token_env on this upstream"
                raise BackendUnavailable(f"{self.base_url} is running but answered HTTP {self.last_auth_error} to "
                                         f"its health check: {hint}")
            if self.cfg.launch is None:
                raise BackendUnavailable(f"{self.base_url} is not answering and no launch command is configured")
            t = time.monotonic()
            try:
                await self._launch()
            except BaseException as e:
                log.error("upstream %s: launch failed: %s%s", self.key, e,
                          f" (output in {self.log_path})" if self.log_path else "")
                await self.stop()
                raise
            self.ready = True
            log.info("upstream %s: ready after %.1fs (pid %s)", self.key, time.monotonic() - t, self.proc.pid)

    async def _launch(self) -> None:
        lc = self.cfg.launch
        try:
            command, cwd = lc.resolved_command(), lc.resolved_cwd()
        except FileNotFoundError as e:         # weights not downloaded
            raise BackendUnavailable(str(e)) from e
        if cwd and not os.path.isdir(cwd):     # else the OS blames the command for the missing folder
            raise BackendUnavailable(f"launch folder {lc.cwd} does not exist")
        out = None
        if self.log_path:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_file = out = open(self.log_path, "ab", buffering=0)
            out.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} launch: {' '.join(lc.command)}\n".encode())
        log.info("upstream %s: launching %s%s", self.key, lc.command[0],
                 f", output to {self.log_path}" if self.log_path else "")
        try:
            self.proc = await asyncio.create_subprocess_exec(
                *command, cwd=cwd, env={**os.environ, **lc.env},
                stdout=out, stderr=asyncio.subprocess.STDOUT if out else None,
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
        if self.ready:
            log.warning("upstream %s: not reachable, will re-check on the next request", self.key)
        self.ready = False

    async def stop(self) -> None:
        self.ready = False
        p, self.proc = self.proc, None
        f, self._log_file = self._log_file, None
        try:
            await self._kill(p)
        finally:
            if f is not None:
                f.close()

    async def _kill(self, p) -> None:
        if p is None:
            return
        if p.returncode is not None:
            log.warning("upstream %s: process had exited with code %s", self.key, p.returncode)
            return
        log.info("upstream %s: stopping pid %s", self.key, p.pid)
        try:
            os.killpg(p.pid, signal.SIGTERM)
            await asyncio.wait_for(p.wait(), 20)
            # the server may be a child that outlives the launcher by a moment (llama-server does): wait for the
            # whole group, so a replacement at the same address cannot adopt a process that is about to exit
            await asyncio.wait_for(_group_gone(p.pid), 10)
        except (ProcessLookupError, asyncio.TimeoutError):
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                return
            try:
                await asyncio.wait_for(_group_gone(p.pid), 5)
            except asyncio.TimeoutError:
                log.warning("upstream %s: process group %s still present after SIGKILL", self.key, p.pid)

    async def close(self) -> None:
        await self.stop()
        await self.client.aclose()


async def _group_gone(pgid: int) -> None:
    """Return once no process is left in process group `pgid`."""
    while True:
        try:
            os.killpg(pgid, 0)
        except ProcessLookupError:
            return
        except PermissionError:            # a member we may not signal still exists
            pass
        await asyncio.sleep(0.05)
