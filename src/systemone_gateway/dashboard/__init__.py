"""Dashboard pages at /ui: server-rendered Jinja2 templates with htmx, assets shipped in this package (SPEC 3.4).

Everything is served by the gateway itself; pages load nothing from other hosts. The guard in admin.py runs before
every route here. Pages carry the CSRF token in `hx-headers`, so htmx requests pass the guard without page script.
"""
import time
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from ..config import Config

HERE = Path(__file__).parent
STATIC = HERE / "static"
templates = Jinja2Templates(directory=HERE / "templates")

# (path, title, template). The order is the navigation order.
PAGES = [
    ("/ui", "Overview", "overview.html"),
    ("/ui/models", "Models", "models.html"),
    ("/ui/logs", "Logs", "logs.html"),
    ("/ui/hf", "Hugging Face", "hf.html"),
    ("/ui/config", "Config", "config.html"),
]


def mount(app: FastAPI, cfg: Config, guard) -> None:
    from ..admin import _csrf_token, _set_csrf, gateway_info

    app.mount("/ui/static", StaticFiles(directory=STATIC), name="ui-static")

    def render(request: Request, template: str, title: str, **ctx) -> HTMLResponse:
        token = _csrf_token(request)
        authed = guard.authenticated(request)
        resp = templates.TemplateResponse(request, template if authed else "login.html", {
            "title": title if authed else "Sign in", "pages": PAGES, "path": request.url.path,
            "csrf_token": token, "auth": "key" if guard.api_key else "none", "authed": authed, **ctx})
        _set_csrf(resp, token)
        return resp

    def page(path: str, title: str, template: str):
        async def handler(request: Request):
            extra = {"info": gateway_info(cfg, guard), "models": cfg.models} if guard.authenticated(request) else {}
            return render(request, template, title, **extra)
        handler.__name__ = "ui_" + (path.rsplit("/", 1)[-1] or "overview")
        app.add_api_route(path, handler, methods=["GET"], response_class=HTMLResponse, include_in_schema=False)

    for path, title, template in PAGES:
        page(path, title, template)

    @app.get("/ui/partials/status", response_class=HTMLResponse, include_in_schema=False)
    async def ui_status(request: Request):
        """The live part of the Overview, polled by htmx. No session (key set): 401, nothing rendered."""
        if not guard.authenticated(request):
            return HTMLResponse("Sign in again to see live state.", 401)
        return templates.TemplateResponse(request, "status.html", {"s": await app.state.status.read(),
                                                                   "now": time.time()})
