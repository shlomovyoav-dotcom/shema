"""The trainer page and its small API. Starlette only, which the MCP server already needs.

    python -m shema.shared.web    your own trainer, on this computer

The shared model many people teach runs from ``hub.py`` and uses the same API without the page.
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
from . import terms

PAGE = Path(__file__).resolve().parents[1] / "app" / "web" / "train"
FILES = {"": "index.html", "engine.js": "engine.js", "worker.js": "worker.js", "page.js": "page.js", "base.json": None}
MAX_BODY = 200_000


def routes(hub=None) -> list[Route]:
    """``hub``: a ``hub.Hub``, or None for this computer's own trainer."""
    local: dict = {}

    def place():
        if hub:
            return hub
        return S.current()

    def shared():
        """What sign-in talks to. Kept between calls, because it remembers the sign-in under way."""
        if hub:
            return hub
        key = (os.environ.get("SHEMA_HUB_URL", S.HUB), str(S.root()))
        if key not in local:
            local[key] = S.hub()
        return local[key]

    def token(request: Request) -> str:
        return request.headers.get("x-shema-token", "") if hub else S.my_token()

    async def read_json(request: Request) -> dict:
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
        return body

    def page(request: Request):
        name = request.path_params.get("name", "")
        if name not in FILES:
            return JSONResponse({"error": "not found"}, 404)
        return FileResponse(PAGE / FILES[name] if FILES[name] else Path(__file__).parent / name)

    async def api(request: Request):
        action = request.path_params["action"]
        try:
            who, at = token(request), place()
            if hub:
                hub.allow(who, request.client.host if request.client else "", request.method != "GET", action == "forget")
            if request.method == "GET":
                if action != "state":
                    return JSONResponse({"error": "not found"}, 404)
                try:
                    state = await run_in_threadpool(at.state, who)
                except S.SignIn as e:
                    if hub:
                        raise
                    state = await run_in_threadpool(S.Store(S.root()).state, who)  # signed out meanwhile: this computer only
                if not hub:
                    if shared() and not state.get("signed_in"):
                        state["signed_in"] = False
                    state["terms"] = {"accepted": terms.accepted(), "version": terms.VERSION, "en": terms.text("en"), "he": terms.text("he")}
                    state["me"] = S.private_rules()  # read from this computer, for this computer's page
                return JSONResponse(dict(state, where="hub" if hub or state.get("signed_in") else "local"))
            body = await read_json(request)
            if action == "agree" and not hub:
                if body.get("version") != terms.VERSION:
                    raise S.Refused("reload the page to see the current terms")
                terms.accept()
                return JSONResponse({"ok": True})
            if not hub and action != "forget":
                terms.require()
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
            return JSONResponse({"error": str(e)}, getattr(e, "status", 400))

    async def signin(request: Request):
        """On the hub: GitHub's device flow. On this computer: the same steps, passed on to the hub."""
        step = request.path_params["step"]
        try:
            body, at = await read_json(request), shared()
            if step not in ("start", "finish", "out") or not at:
                return JSONResponse({"error": "not found"}, 404)
            if not hub and step != "out":
                terms.require()
            if step == "start":
                return JSONResponse(await run_in_threadpool(at.signin_start))
            if step == "finish":
                return JSONResponse(await run_in_threadpool(at.signin_finish, *([str(body.get("handle")), str(body.get("terms"))] if hub else [])))
            await run_in_threadpool(at.signout, *([token(request)] if hub else []))
            return JSONResponse({"ok": True})
        except (S.Refused, S.json.JSONDecodeError, UnicodeDecodeError) as e:
            return JSONResponse({"error": str(e)}, getattr(e, "status", 400))

    out = [Route("/api/train/{action}", api, methods=["GET", "POST"]), Route("/api/signin/{step}", signin, methods=["POST"])]
    if hub:
        out.append(Route("/health", lambda r: JSONResponse({"ok": True})))
    else:
        out += [Route("/train", lambda r: RedirectResponse("/train/")), Route("/train/", page), Route("/train/{name}", page)]
    return out


def serve(host="127.0.0.1", port=8341) -> None:
    import uvicorn

    uvicorn.run(Starlette(routes=routes()), host=host, port=port, log_level="warning")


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
    o = a.parse_args()
    print(f"shema trainer -> http://{o.host}:{o.port}/train/")
    serve(o.host, o.port)
