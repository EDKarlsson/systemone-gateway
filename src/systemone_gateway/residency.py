"""The one-large-model rule (SPEC 3.3): at most one model marked `large: true` is resident at a time.

Before a large model serves a request, the gateway frees the previous large model, if it was a different one:
  1. its upstream has `unload_path`: POST {"model": ...} there (llama-server router: /models/unload?wait=1). A
     `{model}` in the path is replaced by the model, for servers that take it in the URL (oMLX:
     /v1/models/{model}/unload);
  2. otherwise, if the gateway launched that upstream, stop the upstream's process group;
  3. otherwise (a server started by hand, such as Unsloth Studio) the gateway cannot free it: it logs a warning.
It first waits for requests already running on that upstream to finish, so nothing is cut off mid-answer.
Switches are serialised by one lock; small models never take it.

This sits above llama-server's own limits (--models-max, --models-memory-margin), which only see the models of
one router process. Large models on the same upstream with no unload_path are left to that upstream.
"""
import asyncio
from urllib.parse import quote
from contextlib import asynccontextmanager

import httpx

from .backends import Backend, Upstream
from .backends.systemone_http import SystemOneHTTPBackend
from .logs import log


class LargeModelGate:
    def __init__(self, registry: dict[str, Backend], upstreams: dict[str, Upstream]):
        self.registry, self.upstreams = registry, upstreams
        self.resident: str | None = None          # the large model that was last made resident
        self._switch = asyncio.Lock()
        self._busy: dict[str, int] = {}           # running requests per upstream key (or model name for others)
        self._idle: dict[str, asyncio.Event] = {}
        self.last_eviction: dict | None = None    # for /v1/models and tests

    def _key(self, name: str) -> str:
        b = self.registry[name]
        return b.upstream.key if isinstance(b, SystemOneHTTPBackend) else f"model:{name}"

    def _enter(self, key: str) -> None:
        self._busy[key] = self._busy.get(key, 0) + 1
        self._idle.setdefault(key, asyncio.Event()).clear()

    def _leave(self, key: str) -> None:
        self._busy[key] -= 1
        if self._busy[key] == 0:
            self._idle[key].set()

    async def _drain(self, key: str) -> None:
        if self._busy.get(key, 0):
            log.info("large-model rule: waiting for %d running request(s) on %s", self._busy[key], key)
            await self._idle[key].wait()

    @asynccontextmanager
    async def use(self, name: str):
        """Hold this around start() and decide() for model `name`."""
        b = self.registry[name]
        key = self._key(name)
        if not b.cfg.large:
            self._enter(key)
            try:
                yield
            finally:
                self._leave(key)
            return
        async with self._switch:
            prev = self.resident
            if prev is not None and prev != name:
                await self._evict(prev, for_model=name)
            self.resident = name
            self._enter(key)                      # counted before the lock is released, so a switch waits for it
        try:
            yield
        finally:
            self._leave(key)

    async def _evict(self, name: str, for_model: str) -> None:
        b = self.registry[name]
        key = self._key(name)
        if not isinstance(b, SystemOneHTTPBackend):
            await b.stop()
            self.last_eviction = {"model": name, "for": for_model, "how": "stopped"}
            return
        up = b.upstream
        same = isinstance(self.registry[for_model], SystemOneHTTPBackend) and self.registry[for_model].upstream is up
        if up.cfg.unload_path:
            await self._drain(key)
            target = b.cfg.upstream_model or name
            try:
                path = up.cfg.unload_path.replace("{model}", quote(target, safe=""))
                r = await up.client.post(f"{up.base_url}{path}", json={"model": target})
                # oMLX answers 400 "Model not loaded" when it already freed the model itself: the goal is met
                ok = r.status_code < 400 or (r.status_code == 400 and "not loaded" in r.text.lower())
                why = "" if ok else f"HTTP {r.status_code}: {r.text[:200]}"
            except httpx.HTTPError as e:
                ok, why = False, f"{type(e).__name__}: {e}"
            if ok:
                b.status = "stopped"
                log.info("large-model rule: unloaded %s from %s to make room for %s", name, up.key, for_model)
                self.last_eviction = {"model": name, "for": for_model, "how": "unloaded"}
            else:
                log.warning("large-model rule: could not unload %s from %s (%s)", name, up.key, why)
                self.last_eviction = {"model": name, "for": for_model, "how": "failed", "error": why}
            return
        if same:
            log.info("large-model rule: %s and %s share upstream %s, which manages its own memory",
                     name, for_model, up.key)
            self.last_eviction = {"model": name, "for": for_model, "how": "left to upstream"}
            return
        if up.proc is None and not up.ready:
            self.last_eviction = {"model": name, "for": for_model, "how": "already stopped"}
            return
        if up.proc is not None:
            await self._drain(key)
            await up.stop()
            for other in self.registry.values():  # every model on that server is gone with it
                if isinstance(other, SystemOneHTTPBackend) and other.upstream is up:
                    other.status = "stopped"
            log.info("large-model rule: stopped upstream %s (%s) to make room for %s", up.key, name, for_model)
            self.last_eviction = {"model": name, "for": for_model, "how": "stopped upstream"}
            return
        log.warning("large-model rule: cannot free %s: upstream %s was not started by the gateway and has no "
                    "unload_path; both large models may now be in memory", name, up.key)
        self.last_eviction = {"model": name, "for": for_model, "how": "not freed"}

    def info(self) -> dict:
        return {"resident": self.resident, "last_eviction": self.last_eviction}
