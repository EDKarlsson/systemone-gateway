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
import contextlib
from urllib.parse import quote
from contextlib import asynccontextmanager

import httpx

from .backends import Backend, BackendUnavailable, Upstream
from .backends.systemone_http import SystemOneHTTPBackend
from .config import _address
from .logs import log



class ControlError(RuntimeError):
    """A dashboard action that cannot be done; `status` is the HTTP status to answer with."""

    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


FREED = {"unloaded", "stopped", "stopped upstream", "already stopped"}


class LargeModelGate:
    def __init__(self, registry: dict[str, Backend], upstreams: dict[str, Upstream]):
        self.registry, self.upstreams = registry, upstreams
        self.resident: str | None = None          # the large model that was last made resident
        self._switch = asyncio.Lock()
        self._held: set[str] = set()              # small models a reload is making large (see holding())
        # Running requests per Upstream object (or "model:<name>" for other backends). Keyed by the object, not
        # its config key, so that after a reload an upstream being retired drains apart from its replacement.
        self._busy: dict[object, int] = {}
        self._idle: dict[object, asyncio.Event] = {}
        self.last_eviction: dict | None = None    # for /v1/models and tests

    def _key(self, name: str) -> object:
        b = self.registry[name]
        return b.upstream if isinstance(b, SystemOneHTTPBackend) else f"model:{name}"

    def _enter(self, key: str) -> None:
        self._busy[key] = self._busy.get(key, 0) + 1
        self._idle.setdefault(key, asyncio.Event()).clear()

    def _leave(self, key: str) -> None:
        self._busy[key] -= 1
        if self._busy[key] == 0:
            self._idle[key].set()

    def busy(self, key: object) -> int:
        """Requests running on an Upstream object (or "model:<name>")."""
        return self._busy.get(key, 0)

    def forget(self, key: object) -> None:
        """Drop the bookkeeping for an upstream a reload retired, once it has drained (no requests left)."""
        if not self._busy.get(key):
            self._busy.pop(key, None)
            self._idle.pop(key, None)

    async def _drain(self, key: object) -> None:
        if self._busy.get(key, 0):
            log.info("waiting for %d running request(s) on %s", self._busy[key], getattr(key, "key", key))
            await self._idle[key].wait()

    @asynccontextmanager
    async def use(self, name: str):
        """Hold this around start() and decide() for model `name`."""
        b = self.registry[name]
        key = self._key(name)
        if not b.cfg.large and name in self._held:
            # a reload is freeing this model as it becomes large: wait for it, then go by what it decided
            async with self._switch:
                pass
            if self.registry.get(name) is not b:
                raise BackendUnavailable(f"model {name!r} was changed by a config reload while this request "
                                         "waited; retry")
        if not b.cfg.large:
            self._enter(key)
            try:
                yield
            finally:
                self._leave(key)
            return
        async with self._switch:
            if self.registry.get(name) is not b:
                # a config reload replaced or removed this model while the request waited for the lock: it must
                # not start the old backend or be recorded as resident (SPEC 3.5)
                raise BackendUnavailable(f"model {name!r} was changed by a config reload while this request "
                                         "waited; retry")
            prev = self.resident
            if prev is not None and prev != name:
                await self._evict(prev, for_model=name)
            self.resident = name
            self._enter(key)                      # counted before the lock is released, so a switch waits for it
        try:
            yield
        except BaseException:
            # start() or the request failed: if the model never came up, it holds no memory, so it must not be
            # recorded as resident (the next switch would try to free it)
            if self.resident == name and b.status in ("error", "stopped"):
                self.resident = None
            raise
        finally:
            self._leave(key)

    @contextlib.contextmanager
    def holding(self, names):
        """While held (with self._switch), new small-model requests for `names` wait instead of starting."""
        self._held |= set(names)
        try:
            yield
        finally:
            self._held -= set(names)

    async def _evict(self, name: str, for_model: str) -> None:
        self.last_eviction = await self._free(name, for_model)

    async def _free(self, name: str, for_model: str | None, reason: str = "dashboard") -> dict:
        """Free model `name`'s memory (steps 1 to 3 in the module docstring). Call with self._switch held.
        for_model None: an explicit unload, from the dashboard or a config reload (`reason`)."""
        b = self.registry[name]
        key = self._key(name)
        why_for = f" to make room for {for_model}" if for_model else f" ({reason})"
        res = {"model": name, "for": for_model} if for_model else {"model": name}
        if not isinstance(b, SystemOneHTTPBackend):
            await b.stop()
            return {**res, "how": "stopped"}
        up = b.upstream
        other = self.registry.get(for_model) if for_model is not None else None
        # two upstream keys at one address (only allowed when neither launches) are one server
        same = isinstance(other, SystemOneHTTPBackend) and (
            other.upstream is up or _address(other.upstream.base_url) == _address(up.base_url))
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
                log.info("large-model rule: unloaded %s from %s%s", name, up.key, why_for)
                return {**res, "how": "unloaded"}
            log.warning("large-model rule: could not unload %s from %s (%s)", name, up.key, why)
            return {**res, "how": "failed", "error": why}
        if same:
            log.info("large-model rule: %s and %s share upstream %s, which manages its own memory",
                     name, for_model, up.key)
            return {**res, "how": "left to upstream"}
        if up.proc is None and not up.ready:
            b.status = "stopped"
            return {**res, "how": "already stopped"}
        if up.proc is not None:
            await self._drain(key)
            await self._stop_upstream(up)
            log.info("large-model rule: stopped upstream %s (%s)%s", up.key, name, why_for)
            return {**res, "how": "stopped upstream"}
        log.warning("large-model rule: cannot free %s: upstream %s was not started by the gateway and has no "
                    "unload_path%s", name, up.key, "; both large models may now be in memory" if for_model else "")
        return {**res, "how": "not freed"}

    async def _stop_upstream(self, up: Upstream) -> None:
        await up.stop()
        for other in self.registry.values():      # every model on that server is gone with it
            if isinstance(other, SystemOneHTTPBackend) and other.upstream is up:
                other.status = "stopped"
                if other.name == self.resident:
                    self.resident = None

    # Dashboard actions (issue #15). Each goes through the same lock and drain as a request-driven switch.

    async def load(self, name: str) -> dict:
        """Warm `name` the way a request would: the one-large-model rule first, then start(), then the
        upstream's load_path if it has one."""
        b = self.registry[name]
        async with self.use(name):
            await b.start()                       # BackendUnavailable propagates (503)
            if not (isinstance(b, SystemOneHTTPBackend) and b.upstream.cfg.load_path):
                return {"model": name, "how": "started", "resident": self.resident}
            up, target = b.upstream, b.cfg.upstream_model or name
            path = up.cfg.load_path.replace("{model}", quote(target, safe=""))
            try:
                r = await up.client.post(f"{up.base_url}{path}", json={"model": target})
            except httpx.HTTPError as e:
                raise ControlError(502, f"load request to {up.key} failed: {type(e).__name__}: {e}") from e
            # llama-server answers 400 when the model is already loaded: the goal is met
            if r.status_code >= 400 and "already" not in r.text.lower():
                raise ControlError(502, f"{up.key} refused to load {target}: HTTP {r.status_code}: {r.text[:200]}")
            # llama-server answers once the load has started; GET /models shows "loading" until it is done
            return {"model": name, "how": "loading", "resident": self.resident}

    async def unload(self, name: str) -> dict:
        async with self._switch:
            if name not in self.registry:          # a config reload removed it while this waited for the lock
                raise ControlError(404, f"unknown model {name!r} (removed by a config reload)")
            res = await self._free(name, None)
            if res["how"] in FREED and self.resident == name:
                self.resident = None
        if res["how"] == "failed":
            raise ControlError(502, f"could not unload {name}: {res['error']}")
        if res["how"] == "not freed":
            up = self.registry[name].upstream
            raise ControlError(409, f"cannot unload {name}: upstream {up.key} has no unload_path and was not "
                                    "started by the gateway; unload it in that server's own UI")
        return res

    async def start_upstream(self, key: str) -> dict:
        up = self.upstreams[key]
        if up.cfg.launch is None:
            raise ControlError(409, f"upstream {key} has no launch command; start it yourself")
        served = [n for n, b in self.registry.items() if isinstance(b, SystemOneHTTPBackend) and b.upstream is up]
        if len(served) == 1:
            # A server for one model may load it as the process starts (`wrap` does), so starting it is loading
            # that model: the same path as a request, so a large one frees the resident first and is recorded as
            # resident, and the model shows as ready (issue #41). A server for several models loads them on
            # request (a router), where the rule runs per request.
            b = self.registry[served[0]]
            async with self.use(served[0]):       # counted like a request, so a reload retiring it waits for it
                await b.start()                   # BackendUnavailable propagates (503)
        else:
            self._enter(up)                       # counted like a request, so a reload retiring it waits for it
            try:
                await up.ensure()                 # BackendUnavailable propagates (503)
            finally:
                self._leave(up)
        return {"upstream": key, "how": "started", "pid": up.proc.pid if up.proc else None,
                "resident": self.resident}

    async def stop_upstream(self, key: str) -> dict:
        up = self.upstreams[key]
        if up.proc is None:
            raise ControlError(409, f"upstream {key} is not running under the gateway (the gateway did not start it, "
                                    "or it is already stopped), so there is nothing for it to stop")
        async with self._switch:
            if self.upstreams.get(key) is not up:  # a config reload retired it while this waited; it stops it
                raise ControlError(409, f"upstream {key} was changed or removed by a config reload; retry")
            await self._drain(up)
            await self._stop_upstream(up)
        return {"upstream": key, "how": "stopped"}

    def info(self) -> dict:
        return {"resident": self.resident, "last_eviction": self.last_eviction}
