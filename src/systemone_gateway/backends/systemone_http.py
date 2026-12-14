"""Proxy a model to a System One server: kev.serve, Unsloth Studio, a llama-server (single model or router mode),
the KnowLine front end, oMLX, or any other endpoint that speaks POST /v1/systemone."""
import httpx

from ..schema import SystemOneRequest
from .base import Backend, BackendRejected, BackendUnavailable
from .upstream import Upstream

# OpenAI error `type` -> the HTTP status it stands for (oMLX's _status_to_error_type, read in reverse).
_ERROR_TYPE_STATUS = {"invalid_request_error": 400, "not_found_error": 404, "authentication_error": 401,
                      "rate_limit_error": 429, "server_error": 500}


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
        out = None
        if r.status_code == 200:
            try:
                out = r.json()
            except ValueError:
                out = None
            # oMLX commits to HTTP 200 once a request runs past ~2 s (it streams keepalive spaces), so an error
            # found later, for example while the model loads, arrives as a 200 with an OpenAI error body.
            if isinstance(out, dict) and isinstance(out.get("error"), dict) and "answers" not in out:
                err = out["error"]
                self._raise_for(_ERROR_TYPE_STATUS.get(err.get("type"), 500), out, f"{err.get('message')}")
        else:
            try:
                body = r.json()
            except ValueError:
                body = r.text
            self._raise_for(r.status_code, body, r.text[:300])
        if out is None:
            raise BackendUnavailable(f"upstream returned a body that is not JSON: {r.text[:300]}")
        if isinstance(out, dict):
            out["model"] = self.name           # report the public name, not the upstream one
        return out

    def _raise_for(self, status: int, body, text: str):
        """Turn an upstream error into BackendRejected (the request is at fault) or BackendUnavailable."""
        # kev.serve refuses bad input with 422, llama-server and oMLX with 400 (413: state too long for the
        # context), and a non-decision model with 501
        if status in (400, 404, 413, 422, 501):
            detail = body
            if isinstance(body, dict):
                detail = body.get("detail") or body.get("error") or body
            message = detail.get("message", "") if isinstance(detail, dict) else str(detail)
            if status in (400, 404) and "not found" in message.lower() and "model" in message.lower():
                # llama-server router: "model 'x' not found"; oMLX: "Model 'x' not found. Available models: ..."
                # A config problem, not a bad request.
                raise BackendUnavailable(f"upstream {self.upstream.key!r} has no model "
                                         f"{self.cfg.upstream_model or self.name!r} ({message}); "
                                         "check that the model file is on disk and in the upstream's model list")
            raise BackendRejected(detail, status=501 if status == 501 else 422)
        if status == 409:
            # Unsloth Studio: {"detail": {"error_type": "gpu_busy", "message": "Unload the resident chat ..."}}.
            # The server is up but will not serve this model now: 503 (SPEC 3.2), without marking it down.
            raise BackendUnavailable(f"upstream {self.upstream.key!r} is busy (HTTP 409): {text}; free what it "
                                     "has loaded (in its own UI) and retry")
        raise BackendUnavailable(f"upstream returned HTTP {status}: {text}")

    def info(self) -> dict:
        d = super().info()
        d["upstream"] = self.upstream.key
        return d
