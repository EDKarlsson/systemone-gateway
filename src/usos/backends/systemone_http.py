"""Proxy a model to a System One server: kev.serve, Unsloth Studio, a llama-server (single model or router mode),
the KnowLine front end, or any other endpoint that speaks POST /v1/systemone."""
import httpx

from ..schema import SystemOneRequest
from .base import Backend, BackendRejected, BackendUnavailable
from .upstream import Upstream


class SystemOneHTTPBackend(Backend):
    kind = "systemone_http"

    def __init__(self, name, cfg, upstream: Upstream):
        super().__init__(name, cfg)
        self.upstream = upstream

    async def start(self) -> None:
        self.status = "starting" if not self.upstream.ready else self.status
        try:
            await self.upstream.ensure()
        except BackendUnavailable as e:
            self.status, self.last_error = "error", str(e)
            raise
        self.status, self.last_error = "ready", None

    async def decide(self, req: SystemOneRequest) -> dict:
        body = req.model_dump(mode="json")
        body["model"] = self.cfg.upstream_model or self.name
        try:
            r = await self.upstream.client.post(f"{self.upstream.base_url}/v1/systemone", json=body)
        except httpx.HTTPError as e:
            self.upstream.mark_down()
            self.status, self.last_error = "error", f"{type(e).__name__}: {e}"
            raise BackendUnavailable(self.last_error) from e
        # kev.serve refuses bad input with 422, llama-server with 400, and a non-decision model with 501
        if r.status_code in (400, 404, 422, 501):
            try:
                detail = r.json()
                detail = detail.get("detail") or detail.get("error") or detail
            except ValueError:
                detail = r.text
            message = detail.get("message", "") if isinstance(detail, dict) else str(detail)
            if r.status_code in (400, 404) and "not found" in message.lower() and "model" in message.lower():
                # llama-server router: "model 'x' not found". A config problem, not a bad request.
                raise BackendUnavailable(f"upstream {self.upstream.key!r} has no model {body['model']!r} ({message}); "
                                         "check that the model file is on disk and in the upstream's model list")
            raise BackendRejected(detail, status=501 if r.status_code == 501 else 422)
        if r.status_code != 200:
            raise BackendUnavailable(f"upstream returned HTTP {r.status_code}: {r.text[:300]}")
        out = r.json()
        if isinstance(out, dict):
            out["model"] = self.name           # report the public name, not the upstream one
        return out

    def info(self) -> dict:
        d = super().info()
        d["upstream"] = self.upstream.key
        return d
