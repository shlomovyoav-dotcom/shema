"""The trainer page and its small API. Starlette only, which the MCP server already needs.

    python -m shema.shared.web          your own trainer, on this computer
    python -m shema.shared.web --hub    the shared model many people teach (set SHEMA_HUB_OWNER first)
"""
from __future__ import annotations

import argparse
import os
import threading
from pathlib import Path

from starlette.applications import Starlette
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, RedirectResponse
from starlette.routing import Route

from . import store as S

PAGE = Path(__file__).resolve().parents[1] / "app" / "web" / "train"
FILES = {"": "index.html", "engine.js": "engine.js", "worker.js": "worker.js", "page.js": "page.js", "base.json": None}
MAX_BODY = 200_000


def routes(hub: bool = False) -> list[Route]:
    hub_store = S.Store(S.root() / "hub", owner=os.environ.get("SHEMA_HUB_OWNER") or "nobody") if hub else None
    local: dict = {}

    def place():
        if hub_store:
            return hub_store
        url = os.environ.get("SHEMA_HUB_URL")
        key = (url, str(S.root()))
        if key not in local:
            local[key] = S.current()
        return local[key]

    def token(request: Request) -> str:
        return request.headers.get("x-shema-token", "") if hub else S.my_token()

    def page(request: Request):
        name = request.path_params.get("name", "")
        if name not in FILES:
            return JSONResponse({"error": "not found"}, 404)
        return FileResponse(PAGE / FILES[name] if FILES[name] else Path(__file__).parent / name)

    async def api(request: Request):
        action = request.path_params["action"]
        try:
            who, at = token(request), place()
            if request.method == "GET":
                if action != "state":
                    return JSONResponse({"error": "not found"}, 404)
                state = await run_in_threadpool(at.state, who)
                if not hub:
                    state["me"] = S.private_rules()  # read from this computer, for this computer's page
                return JSONResponse(dict(state, where="hub" if hub or isinstance(at, S.Remote) else "local"))
            if request.headers.get("content-type", "").split(";")[0] != "application/json":
                raise S.Refused("send JSON")  # also keeps other sites' forms away from the local trainer
            raw = b""
            async for part in request.stream():
                raw += part
                if len(raw) > MAX_BODY:
                    raise S.Refused("too large")
            body = S.json.loads(raw)
            if not isinstance(body, dict):
                raise S.Refused("send a JSON object")
            if action in ("ear", "rule") and body.get("general", True) and body.get("consent") is not True:
                raise S.Refused("sharing needs a yes")
            if action == "ear":
                await run_in_threadpool(at.add_ear, who, body.get("ex"))
            elif action == "rule":
                rule = S.clean_rule(body.get("kind"), body.get("rating"), body.get("rule"))
                general = body.get("general") is True
                if general:
                    await run_in_threadpool(at.add_rule, who, **rule)
                elif hub:
                    raise S.Refused("personal rules stay on your computer")
                if not hub:
                    S.keep_private(dict(rule, general=general, **{k: str(body.get(k) or "")[:20000] for k in ("task", "draft", "note")}))
            elif action == "review":
                await run_in_threadpool(at.review, who, str(body.get("id")), body.get("approved") is True)
            elif action == "forget":
                await run_in_threadpool(at.forget, who)
            else:
                return JSONResponse({"error": "not found"}, 404)
            return JSONResponse({"ok": True})
        except (S.Refused, S.json.JSONDecodeError, UnicodeDecodeError) as e:
            return JSONResponse({"error": str(e)}, 400)

    out = [Route("/api/train/{action}", api, methods=["GET", "POST"])]
    if not hub:
        out += [Route("/train", lambda r: RedirectResponse("/train/")), Route("/train/", page), Route("/train/{name}", page)]
    return out


def serve(host="127.0.0.1", port=8341, hub=False) -> None:
    import uvicorn

    uvicorn.run(Starlette(routes=routes(hub)), host=host, port=port, log_level="warning")


_running: threading.Thread | None = None


def start_in_background(port: int = 8341) -> str:
    """Start the trainer beside the MCP server and return its address. Safe to call twice."""
    import socket

    global _running
    url = f"http://127.0.0.1:{port}/train/"
    if _running and _running.is_alive():
        return url
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", port)) == 0:
            raise S.Refused(f"port {port} is already in use; if that is an open trainer, use {url}")
    _running = threading.Thread(target=serve, kwargs={"port": port}, daemon=True)
    _running.start()
    return url


if __name__ == "__main__":
    a = argparse.ArgumentParser(description="Shema trainer")
    a.add_argument("--host", default="127.0.0.1")
    a.add_argument("--port", type=int, default=8341)
    a.add_argument("--hub", action="store_true", help="run the shared model that many people teach")
    o = a.parse_args()
    print(f"shema {'hub' if o.hub else 'trainer'} -> http://{o.host}:{o.port}" + ("" if o.hub else "/train/"))
    serve(o.host, o.port, o.hub)
