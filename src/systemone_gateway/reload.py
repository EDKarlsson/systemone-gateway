"""Reload models.yaml without restarting the gateway (issue #22, SPEC 3.5).

Triggered by POST /admin/api/reload, the dashboard's Config page, or SIGHUP. Steps:
  1. Load and validate the file. Any error leaves the running config untouched and is returned.
  2. Build the new registry, reusing every upstream whose key and settings are unchanged (its process, client
     and readiness stay) and every model whose settings and upstream are unchanged.
  3. With the one-large-model lock held: if the resident large model was removed or changed, free it first;
     then swap the new models and upstreams in. Requests that arrive after this see the new config.
  4. Upstreams that were removed or changed are retired: they never launch again, each waits for its running
     requests to finish, then it is closed (an upstream the gateway launched is stopped with its process group).
  5. New models with `start: eager` are started.

Only `models`, `upstreams` and `server.default_model` / `server.keep_request_bodies` are applied. The other server
settings (host, port, log_dir, dashboard, allowed_hosts) are read once at start; a reload reports which of them
differ in the file so the caller knows a restart is needed.
"""
import asyncio

import httpx
import yaml

from . import backends
from .backends import BackendUnavailable
from .backends.systemone_http import SystemOneHTTPBackend
from .config import Config, load
from .logs import log

RELOADABLE_SERVER = ("default_model", "keep_request_bodies")


class ReloadError(Exception):
    """The reload was refused; nothing changed. `status` is the HTTP status to answer with."""

    def __init__(self, status: int, detail: str):
        super().__init__(detail)
        self.status, self.detail = status, detail


async def reload(app) -> dict:
    """Apply the config file again (steps in the module docstring). Raises ReloadError; nothing changes then."""
    path = app.state.config_path
    if path is None:
        raise ReloadError(409, "this gateway was not started from a config file, so there is nothing to reload")
    async with app.state.reload_lock:          # one reload at a time
        if getattr(app.state, "shutting_down", False):
            raise ReloadError(503, "the gateway is shutting down")
        try:
            new: Config = await asyncio.to_thread(load, path)
            backends.check(new)
        except (OSError, ValueError, yaml.YAMLError) as e:     # pydantic's ValidationError is a ValueError
            detail = f"{path}: {type(e).__name__}: {e}"[:2000]
            log.warning("config reload refused, running config unchanged: %s", detail)
            raise ReloadError(422, detail) from e
        return await _apply(app, new)


async def _apply(app, new: Config) -> dict:
    cfg: Config = app.state.cfg
    registry, upstreams, gate = app.state.registry, app.state.upstreams, app.state.gate
    # log_dir is read once at start: new upstreams log where the running ones do (None: file logging off)
    new_reg, new_ups = backends.build_all(new, registry, upstreams, log_dir=cfg.server.log_dir)

    added = sorted(set(new_reg) - set(registry))
    removed = sorted(set(registry) - set(new_reg))
    changed = sorted(n for n in set(new_reg) & set(registry) if new_reg[n] is not registry[n])
    retired = {k: u for k, u in upstreams.items() if new_ups.get(k) is not u}
    ups_added = sorted(set(new_ups) - set(upstreams))
    ups_removed = sorted(set(upstreams) - set(new_ups))
    ups_changed = sorted(k for k in retired if k in new_ups)
    stopped = sorted(k for k, u in retired.items() if u.proc is not None)   # launched by the gateway
    # A new upstream at the address of one being retired waits until that one is stopped, so its first ensure()
    # does not take the old process (still answering health checks while it drains) for its own.
    # Only a retired upstream with a launch block can own a process; one started by hand is never stopped, so
    # its replacement need not wait.
    # Retirements still running from earlier reloads (one that was cancelled, or that removed an address this one
    # adds back) count too, so the barrier is kept by address, not by which upstream replaced which.
    pending = app.state.retire_barriers
    pending[:] = [(url, e) for url, e in pending if not e.is_set()]
    done = {u: asyncio.Event() for u in retired.values() if u.cfg.launch is not None}
    barriers = pending + [(u.base_url, e) for u, e in done.items()]
    for n in new_ups.values():
        if any(n is o for o in upstreams.values()):
            continue
        n.after_retired.extend(e for url, e in barriers if _same_address(n.base_url, url))

    freed = None

    # Small models that become large: new requests for them wait (then get 503 and retry on the new config) while
    # they are freed and the swap is made, so none can load them again outside the rule's bookkeeping.
    promoted = {n for n, m in new.models.items() if m.large and n in registry and not registry[n].cfg.large}
    async with gate._switch:
        with gate.holding(promoted):
            r = gate.resident
            if r is not None and (new_reg.get(r) is not registry.get(r) or not new.models[r].large):
                freed = await gate._free(r, None, "config reload")  # old registry still in place: frees it where it runs now
                # if it is still loaded, swapping now would lose track of it and let the next large model load beside it
                await _refuse_unless_freed(freed, f"the resident large model {r}", new_ups, upstreams)
                gate.resident = None
                log.info("config reload: large model %s was removed or changed; freed it (%s)", r, freed["how"])
            # A model that was small and becomes large may be loaded already, outside the rule's bookkeeping: free it
            # now, or the next large model would load beside it.
            for n in sorted(promoted):
                # a request already running for it (perhaps its first load) finishes first; new ones are held
                await gate._drain(gate._key(n))
                if registry[n].status == "stopped":   # "error" may still hold memory (a timeout, say)
                    continue
                res = await gate._free(n, None, "config reload: now large")
                await _refuse_unless_freed(res, f"{n}, which became large,", new_ups, upstreams)
                log.info("config reload: %s became large; freed it (%s)", n, res["how"])
            _reconcile(new_reg, registry, upstreams)
            for u in retired.values():
                u.retired = True                   # a request that already picked it up gets a 503, not a relaunch
            registry.clear()
            registry.update(new_reg)
            upstreams.clear()
            upstreams.update(new_ups)
            cfg.models, cfg.upstreams = new.models, new.upstreams
            for k in RELOADABLE_SERVER:
                setattr(cfg.server, k, getattr(new.server, k))
            app.state.recent.set_keep_bodies(cfg.server.keep_request_bodies)
            pending.extend((u.base_url, e) for u, e in done.items())

    stopped_now = set(stopped)

    async def retire(k, u):
        try:
            await gate._drain(u)               # running requests on it finish first
            if u.proc is not None:             # also one an admin start launched while the reload waited
                stopped_now.add(k)
            await u.close()                    # stops its process group if the gateway launched it
            gate.forget(u)                     # the gate keeps no reference to it
        finally:
            if u in done:
                done[u].set()
    # Each retirement runs as its own task, tracked on app.state so shutdown waits for it, and shielded so that a
    # cancelled reload cannot leave a launched process behind.
    tasks = [asyncio.ensure_future(retire(k, u)) for k, u in retired.items()]
    app.state.retiring.update(tasks)
    for t in tasks:
        t.add_done_callback(app.state.retiring.discard)
    if tasks:
        await asyncio.shield(asyncio.gather(*tasks))

    for name in added + changed:
        if new.models[name].start == "eager":
            try:
                async with gate.use(name):
                    await new_reg[name].start()
            except BackendUnavailable:
                pass                           # reported by /v1/models; retried on the next request
    if getattr(app.state, "status", None) is not None:
        app.state.status.invalidate()
    stopped = sorted(stopped_now)

    restart = sorted(k for k in type(new.server).model_fields
                     if k not in RELOADABLE_SERVER and getattr(new.server, k) != getattr(cfg.server, k))
    out = {"ok": True, "models": {"added": added, "removed": removed, "changed": changed},
           "upstreams": {"added": ups_added, "removed": ups_removed, "changed": ups_changed,
                         "stopped": stopped},
           "restart_needed": restart}
    if freed is not None:
        out["freed"] = freed
    log.info("config reload: models +%s -%s ~%s; upstreams retired %s, stopped %s%s",
             added or "[]", removed or "[]", changed or "[]", sorted(retired) or "[]", stopped or "[]",
             f"; restart needed for server.{', server.'.join(restart)}" if restart else "")
    return out



async def _refuse_unless_freed(res: dict, what: str, new_ups: dict, running: dict) -> None:
    """Raise ReloadError (nothing changed) when `what` is still in memory after _free()."""
    if res["how"] == "failed":
        status, why = 502, res["error"]
    elif res["how"] == "not freed":
        status, why = 409, ("its upstream has no unload_path and was not started by the gateway; unload it in that "
                            "server's own UI, then reload")
    else:
        return
    await _discard(new_ups, running)
    detail = f"could not unload {what} ({why}); running config unchanged"
    log.warning("config reload refused: %s", detail)
    raise ReloadError(status, detail)


def _same_address(a: str, b: str) -> bool:
    """Whether two base URLs reach the same server: scheme, host (case-insensitive) and port, default port filled in."""
    ua, ub = httpx.URL(a), httpx.URL(b)
    default = {"http": 80, "https": 443}
    return ((ua.scheme, ua.host.lower(), ua.port or default.get(ua.scheme))
            == (ub.scheme, ub.host.lower(), ub.port or default.get(ub.scheme)))


def _reconcile(new_reg: dict, old_reg: dict, old_ups: dict) -> None:
    """Bring new backends' status in line with the running state after any frees: a changed model on the same
    upstream takes its predecessor's status; a new one on a reused upstream is ready if that server is."""
    reused = [u for u in old_ups.values()]
    for name, b in new_reg.items():
        old = old_reg.get(name)
        if b is old or not isinstance(b, SystemOneHTTPBackend):
            continue
        if isinstance(old, SystemOneHTTPBackend) and old.upstream is b.upstream and old.status != "starting":
            b.status, b.last_error = old.status, old.last_error
        elif any(b.upstream is u for u in reused):
            # "starting" belongs to a request still running on the old object; the next request settles it
            b.status, b.last_error = ("ready" if b.upstream.ready else "stopped"), None


async def _discard(new_ups: dict, running: dict) -> None:
    """Close the HTTP clients of upstreams built for a reload that was then refused (none has a process yet)."""
    for u in new_ups.values():
        if all(u is not o for o in running.values()):
            await u.client.aclose()
