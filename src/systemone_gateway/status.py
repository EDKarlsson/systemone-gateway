"""Live state for the dashboard's Overview and GET /admin/api/status (SPEC 3.4).

Reads only: it probes each upstream's health_path and, for upstreams with a `kind`, asks the server which models
it has loaded. It never launches, loads or unloads anything. Upstream answers are mapped back to the gateway's
public model names where a configured model matches (`upstream_model` or the model's own name).
"""
import asyncio
import time

import httpx

from .backends import Upstream
from .backends.systemone_http import SystemOneHTTPBackend
from .config import Config

PROBE_TIMEOUT_S = 3
MIN_PROBE_INTERVAL_S = 2       # several open tabs refreshing do not multiply the probes


def ui_url(up: Upstream) -> str | None:
    if up.cfg.ui_url:
        return up.cfg.ui_url
    return {"omlx": f"{up.base_url}/admin", "unsloth": up.base_url, "llama-router": up.base_url}.get(up.cfg.kind)


async def _loaded(up: Upstream) -> dict:
    """{"models": [{"id", "state"}], "detail"?} from the upstream's own API, or {"error": ...}."""
    kind = up.cfg.kind
    try:
        if kind == "llama-router":           # llama.cpp tools/server README: GET /models, status.value
            r = await up.client.get(f"{up.base_url}/models", timeout=PROBE_TIMEOUT_S)
            r.raise_for_status()
            out = []
            for m in r.json().get("data", []):
                st = (m.get("status") or {}).get("value")
                if st and st != "unloaded":
                    out.append({"id": m.get("id"), "state": st})
            return {"models": out}
        if kind == "unsloth":                # Unsloth Studio GET /api/settings/systemone: one decision model
            r = await up.client.get(f"{up.base_url}/api/settings/systemone", timeout=PROBE_TIMEOUT_S)
            r.raise_for_status()
            d = r.json()
            out = []
            if d.get("loaded_model"):
                out.append({"id": d["loaded_model"], "state": "loaded",
                            "backend": d.get("loaded_backend"), "device": d.get("loaded_device")})
            if d.get("loading_model") and d.get("loading_model") != d.get("loaded_model"):
                out.append({"id": d["loading_model"], "state": "loading"})
            res = {"models": out}
            if d.get("error"):
                res["detail"] = str(d["error"])[:300]
            return res
        if kind == "omlx":                   # oMLX GET /v1/models/status: loaded, is_loading per model
            r = await up.client.get(f"{up.base_url}/v1/models/status", timeout=PROBE_TIMEOUT_S)
            r.raise_for_status()
            out = []
            for m in r.json().get("models", []):
                if m.get("loaded") or m.get("is_loading"):
                    out.append({"id": m.get("id"), "state": "loaded" if m.get("loaded") else "loading",
                                "pinned": bool(m.get("pinned"))})
            return {"models": out}
    except httpx.HTTPStatusError as e:
        return {"error": f"HTTP {e.response.status_code} from {e.request.url.path}"}
    except (httpx.HTTPError, ValueError, AttributeError, TypeError) as e:
        return {"error": f"{type(e).__name__}: {e}"[:300]}
    return {}


def _state(d: dict, can_launch: bool) -> str:
    """One word for the dashboard: up, starting, exited, stopped (will launch on demand) or down."""
    if d["healthy"]:
        return "up"
    if d["running"]:
        return "starting"
    if d["launched"]:
        return "exited"
    return "stopped" if can_launch else "down"


class StatusReader:
    def __init__(self, cfg: Config, registry: dict, upstreams: dict[str, Upstream], gate):
        self.cfg, self.registry, self.upstreams, self.gate = cfg, registry, upstreams, gate
        self._cache: tuple[float, dict] | None = None
        self._lock = asyncio.Lock()

    def invalidate(self) -> None:
        """Drop the cached reading, so the next read shows the effect of a dashboard action at once."""
        self._cache = None

    def _public_names(self, up: Upstream) -> dict[str, str]:
        """upstream model id -> public model name, for the models this upstream serves."""
        out = {}
        for name, b in self.registry.items():
            if isinstance(b, SystemOneHTTPBackend) and b.upstream is up:
                out[b.cfg.upstream_model or name] = name
        return out

    async def _upstream(self, up: Upstream) -> dict:
        healthy = await up._healthy()
        proc = up.proc
        d = {
            "base_url": up.base_url, "kind": up.cfg.kind, "ui_url": ui_url(up),
            "launchable": up.cfg.launch is not None, "can_unload": bool(up.cfg.unload_path),
            "launched": proc is not None, "pid": proc.pid if proc is not None else None,
            "running": proc is not None and proc.returncode is None,
            "exit_code": proc.returncode if proc is not None else None,
            "ready": up.ready, "healthy": healthy,
            "checked_at": up.last_health[0] if up.last_health else None,
            "log_file": str(up.log_path) if up.log_path else None,
            "models": sorted(self._public_names(up).values()),
        }
        if up.cfg.token_env:                  # the variable's name and whether it is set, never its value
            d["token_env"], d["token_set"] = up.cfg.token_env, up.cfg.token() is not None
        d["state"] = _state(d, up.cfg.launch is not None)
        if healthy and up.cfg.kind:
            loaded = await _loaded(up)
            names = self._public_names(up)
            for m in loaded.get("models", []):
                if m.get("id") in names:
                    m["name"] = names[m["id"]]
            d["loaded"] = loaded
        return d

    async def read(self) -> dict:
        async with self._lock:
            now = time.monotonic()
            if self._cache and now - self._cache[0] < MIN_PROBE_INTERVAL_S:
                return self._cache[1]
            items = list(self.upstreams.items())     # a snapshot: a reload may swap the dict during the probes
            keys = [k for k, _ in items]
            ups = await asyncio.gather(*(self._upstream(u) for _, u in items))
            out = {
                "time": time.time(),
                "upstreams": dict(zip(keys, ups)),
                "models": [{**b.info(), **({"upstream": b.upstream.key} if isinstance(b, SystemOneHTTPBackend)
                                           else {})} for b in self.registry.values()],
            }
            if any(m.large for m in self.cfg.models.values()):
                out["large_model"] = self.gate.info()
            # stamped when the probes finish: a slow round (health checks wait up to 5 s) is still fresh for the
            # readers queued on the lock, so they reuse it instead of probing again
            self._cache = (time.monotonic(), out)
            return out
