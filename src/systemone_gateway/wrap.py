"""Serve any Python decision class behind POST /v1/systemone, for models that ship inference code but no server.

    python -m systemone_gateway.wrap --module <path/to/file.py> --class KnowLine --model <weights dir or HF repo> --port 8791

The class must offer `from_pretrained(path)` and `decide(state, questions, images=None) -> {question id: answer}`,
answers in System One shapes (as knowline_mlx.KnowLine does). The module's own folder goes on sys.path, so sibling
files it imports (knowline_mlx imports d3_mlx) load too. All model calls run on one worker thread, because MLX
streams are per thread (the same choice glide-mlx's server makes). GET /health answers 503 until the model is loaded.
"""
import argparse
import asyncio
import concurrent.futures
import importlib.util
import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse

from .schema import SystemOneRequest


def load_class(module_path: str, class_name: str):
    # absolute(), not resolve(): in a Hugging Face snapshot every file is a symlink into blobs/, and the blob has
    # neither a .py suffix (so spec_from_file_location finds no loader) nor the module's sibling files beside it.
    path = Path(os.path.expanduser(module_path)).absolute()
    sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot import {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[path.stem] = mod
    spec.loader.exec_module(mod)
    return getattr(mod, class_name)


def create_app(loader, name: str) -> FastAPI:
    """`loader()` returns the model object; it runs on the worker thread at startup."""
    worker = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="gateway-wrap")
    ctx: dict = {"model": None, "error": None, "load_s": None}

    def load():
        t = time.perf_counter()
        try:
            ctx["model"] = loader()
            ctx["load_s"] = round(time.perf_counter() - t, 1)
        except Exception as e:  # reported by /health; the process stays up so the error can be read
            ctx["error"] = f"{type(e).__name__}: {e}"

    @asynccontextmanager
    async def lifespan(_app):
        await asyncio.wrap_future(worker.submit(load))
        yield
        worker.shutdown(wait=False)

    app = FastAPI(title=f"systemone_gateway.wrap: {name}", lifespan=lifespan)

    @app.get("/health")
    def health():
        if ctx["model"] is None:
            return JSONResponse({"status": "error" if ctx["error"] else "loading", "error": ctx["error"]}, 503)
        return {"status": "ok", "model": name, "load_s": ctx["load_s"]}

    @app.get("/v1/models")
    def models():
        return {"models": [{"name": name, "loaded": ctx["model"] is not None}]}

    @app.post("/v1/systemone")
    async def systemone(req: SystemOneRequest):
        if ctx["model"] is None:
            raise HTTPException(503, ctx["error"] or "loading")
        questions = {k: q.model_dump(mode="json", exclude_none=True) for k, q in req.questions.items()}
        t = time.perf_counter()
        try:
            answers = await asyncio.wrap_future(worker.submit(ctx["model"].decide, req.state, questions))
        except ValueError as e:
            raise HTTPException(422, str(e)) from e
        return {"model": name, "answers": answers, "latency_ms": round((time.perf_counter() - t) * 1000, 1)}

    return app


def main() -> None:
    ap = argparse.ArgumentParser(prog="systemone_gateway.wrap", description=__doc__.split("\n\n")[0])
    ap.add_argument("--module", required=True, help="path to the .py file that defines the class")
    ap.add_argument("--class", dest="cls", required=True)
    ap.add_argument("--model", required=True, help="weights directory or HF repo, passed to from_pretrained")
    ap.add_argument("--name", default=None, help="model name reported in responses")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8791)
    a = ap.parse_args()
    import uvicorn
    cls = load_class(a.module, a.cls)
    app = create_app(lambda: cls.from_pretrained(os.path.expanduser(a.model)), a.name or a.cls)
    uvicorn.run(app, host=a.host, port=a.port)


if __name__ == "__main__":
    main()
