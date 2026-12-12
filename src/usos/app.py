"""The gateway: one FastAPI app that routes /v1/systemone to a backend by `model`."""
import hmac
import os
import time
import uuid
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from . import backends
from .config import Config
from .schema import BadBackendResponse, SystemOneRequest, check_response


def create_app(cfg: Config, api_key: str | None = None) -> FastAPI:
    api_key = api_key if api_key is not None else os.environ.get("USOS_API_KEY") or None
    registry, upstreams = backends.build_all(cfg)

    @asynccontextmanager
    async def lifespan(app):
        for name, b in registry.items():
            if cfg.models[name].start == "eager":
                try:
                    await b.start()
                except backends.BackendUnavailable:
                    pass                    # reported by /v1/models; retried on the next request
        yield
        for b in registry.values():
            await b.stop()
        for u in upstreams.values():
            await u.close()

    app = FastAPI(title="Unified System One Server", lifespan=lifespan)
    app.state.registry, app.state.upstreams = registry, upstreams

    @app.middleware("http")
    async def auth_and_ids(request: Request, call_next):
        started = time.perf_counter()
        if api_key and request.url.path.startswith("/v1") and not hmac.compare_digest(
                request.headers.get("authorization", ""), f"Bearer {api_key}"):
            resp = JSONResponse({"detail": "missing or invalid API key"}, 401, {"www-authenticate": "Bearer"})
        else:
            resp = await call_next(request)
        resp.headers["x-typesafe-request-id"] = request.headers.get("x-typesafe-request-id") or uuid.uuid4().hex
        resp.headers["server-timing"] = f"gateway;dur={(time.perf_counter() - started) * 1000:.1f}"
        return resp

    @app.get("/healthz")
    async def healthz():
        return {"ok": True}

    @app.get("/v1/models")
    async def models():
        return {"models": [b.info() for b in registry.values()], "default_model": cfg.server.default_model}

    @app.post("/v1/systemone")
    async def systemone(req: SystemOneRequest):
        name = req.model or cfg.server.default_model
        if name is None:
            raise HTTPException(422, "no `model` given and no default_model configured")
        b = registry.get(name)
        if b is None:
            raise HTTPException(404, f"unknown model {name!r}; see GET /v1/models")
        try:
            await b.start()
            body = check_response(await b.decide(req), req)
        except backends.BackendRejected as e:
            raise HTTPException(e.status, e.detail) from e
        except backends.BackendUnavailable as e:
            raise HTTPException(503, f"model {name!r} unavailable: {e}") from e
        except BadBackendResponse as e:
            raise HTTPException(502, f"model {name!r} returned an invalid response: {e}") from e
        return JSONResponse(body, headers={"x-usos-backend": b.kind})

    return app
