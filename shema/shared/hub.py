"""The hub: one shared model that many signed-in people teach.

    SHEMA_HUB_CLIENT_ID=...   a GitHub OAuth app with device flow on (no secret needed)
    SHEMA_HUB_OWNER=123456    the owner's numeric GitHub id; the owner approves manager rules
    SHEMA_HUB_PEOPLE=...      "everyone", or numeric GitHub ids and user names, separated by commas
    python -m shema.shared.hub            run it (one process only)
    python -m shema.shared.hub --people   who taught how much, by person id

Sign-in only proves that one teacher is one GitHub account. The GitHub token is used once, to read the account's
public id, and is dropped. What is kept is a keyed hash of that id: no name, no email, no address.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import hmac
import json
import logging
import os
import secrets
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import deque
from pathlib import Path

import numpy as np

from . import model as M
from . import store as S
from . import terms

log = logging.getLogger("shema.hub")
MIN_ACCOUNT_DAYS, SESSION_DAYS, MAX_SESSIONS, MAX_PENDING, FIT_CHORDS = 30, 180, 10, 500, 20_000


class GitHub:
    """Device flow: the person types a short code at github.com. No scope is asked for."""

    def __init__(self, client_id: str):
        self.client_id = client_id

    def _call(self, url: str, form: dict | None = None, token: str | None = None) -> dict:
        head = {"accept": "application/json", "user-agent": "shema-hub"}
        if token:
            head["authorization"] = "Bearer " + token
        req = urllib.request.Request(url, data=urllib.parse.urlencode(form).encode() if form else None, headers=head)
        try:
            with urllib.request.urlopen(req, timeout=15) as r:
                return json.loads(r.read())
        except (OSError, ValueError) as e:
            log.warning("github sign-in: %s", type(e).__name__)
            raise S.Refused("GitHub did not answer, try again") from None

    def start(self) -> dict:
        r = self._call("https://github.com/login/device/code", {"client_id": self.client_id})
        if "device_code" not in r:
            log.error("github refused to start sign-in: %s", r.get("error"))
            raise S.Refused("sign-in is not set up correctly on the shared model")
        return r

    def poll(self, device_code: str) -> dict:
        return self._call("https://github.com/login/oauth/access_token", {"client_id": self.client_id, "device_code": device_code,
                                                                       "grant_type": "urn:ietf:params:oauth:grant-type:device_code"})

    def user(self, token: str) -> dict:
        return self._call("https://api.github.com/user", token=token)


class Limit:
    """At most ``n`` calls per ``seconds`` for each key."""

    def __init__(self, n: int, seconds: float):
        self.n, self.seconds, self.hits, self.lock = n, seconds, {}, threading.Lock()

    def check(self, key: str) -> None:
        now = time.monotonic()
        with self.lock:
            if len(self.hits) > 10_000:
                self.hits = {k: q for k, q in self.hits.items() if q and q[-1] > now - self.seconds}
            q = self.hits.setdefault(key, deque())
            while q and q[0] <= now - self.seconds:
                q.popleft()
            if len(q) >= self.n:
                raise S.TooMany("too many requests, wait a minute")
            q.append(now)


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class Hub(S.Store):
    """A Store whose tokens come from sign-in, held in memory over files, refitted in the background."""

    def __init__(self, folder: Path, owner: str, people: str, provider, blocked: str = "", freeze: bool = False, fit_every: float = 30.0):
        if not str(owner).isdigit():
            raise S.Refused("SHEMA_HUB_OWNER must be the owner's numeric GitHub id")
        self.invited = {p.strip().lower() for p in people.split(",") if p.strip()}
        if not self.invited:
            raise S.Refused('SHEMA_HUB_PEOPLE must be "everyone" or a list of GitHub accounts')
        self.open = self.invited == {"everyone"}
        super().__init__(folder)
        self.dir.mkdir(parents=True, exist_ok=True)
        key = self.dir / "key"
        if not key.exists():
            key.touch(0o600)
            key.write_text(secrets.token_hex(32))
        self._key = key.read_text().strip().encode()
        if len(self._key) != 64:
            raise S.Refused(f"{key} is damaged; restore it from a backup")
        self.owner_id, self.owner = str(owner), self.pid(owner)
        self.provider, self.freeze, self.fit_every = provider, freeze, fit_every
        self.blocked = {b.strip() for b in blocked.split(",") if b.strip()}
        self._mem = {w: super(Hub, self)._people(w) for w in ("ear", "manager")}
        self._sessions = S._read(self.dir / "sessions.json", {})
        self._pending: dict[str, dict] = {}
        self._starts, self._reads, self._writes = Limit(60, 60), Limit(120, 60), Limit(30, 60)
        self._dirty = threading.Event()
        self._dirty.set()  # a fit can take minutes, so start on the last one and check it in the background
        last = S._read(self.dir / "model.json", {})
        if last.get("blocked") != sorted(self.blocked):  # someone was blocked since: do not use what they taught
            last = {"model": M.shared_model([])}
        self._fitted = self._use({k: np.array(v) if k in ("weights", "candidate") else v for k, v in last["model"].items()})

    # -------------------------------------------------------------- people
    def pid(self, account) -> str:
        return hmac.new(self._key, f"github:{account}".encode(), hashlib.sha256).hexdigest()[:20]

    def who(self, token: str) -> str:
        with S._LOCK:
            s = self._sessions.get(_hash(token)) if token else None
        if not s or s["day"] < (dt.date.today() - dt.timedelta(days=SESSION_DAYS)).isoformat():
            raise S.SignIn("sign in to the shared model first")
        if s["who"] in self.blocked:
            raise S.Refused("this account can no longer teach the shared model")
        return s["who"]

    def reader(self, token: str) -> str:
        """Reading needs no account when everyone may teach."""
        return "" if self.open and not token else self.who(token)

    def allow(self, token: str, address: str, writing: bool, leaving: bool = False) -> None:
        who = self.who(token) if writing else self.reader(token)
        if writing:
            with S._LOCK:
                s = self._sessions.get(_hash(token), {})
            if s.get("terms") != terms.VERSION and not leaving:
                raise S.SignIn("the terms changed: agree to them, then sign in again")
        (self._writes if writing else self._reads).check(who or "at " + address)

    def signin_start(self) -> dict:
        self._starts.check("all")
        with S._LOCK:
            now = time.monotonic()
            self._pending = {k: p for k, p in self._pending.items() if p["ends"] > now}
            if len(self._pending) >= MAX_PENDING:
                raise S.TooMany("many people are signing in, try again in a few minutes")
        r = self.provider.start()
        wait, handle = int(r.get("interval", 5)), secrets.token_urlsafe(32)
        with S._LOCK:
            self._pending[handle] = {"code": r["device_code"], "wait": wait, "next": now + wait, "ends": now + int(r.get("expires_in", 900))}
        return {"handle": handle, "code": r["user_code"], "url": r["verification_uri"], "wait": wait}

    def signin_finish(self, handle: str, agreed: str = "") -> dict:
        if agreed != terms.VERSION:
            raise S.Terms("update Shema and agree to its terms before signing in")
        now = time.monotonic()
        with S._LOCK:
            p = self._pending.get(handle)
            if not p or p["ends"] <= now:
                raise S.Refused("this sign-in ran out, start again")
            if now < p["next"]:
                return {"wait": p["wait"]}
            p["next"] = now + p["wait"] + 15  # nobody else polls while this call is out
        r = self.provider.poll(p["code"])
        if r.get("error") in ("authorization_pending", "slow_down"):
            with S._LOCK:
                p["wait"] = int(r.get("interval") or p["wait"] + 5 * (r["error"] == "slow_down"))
                p["next"] = time.monotonic() + p["wait"]
            return {"wait": p["wait"]}
        with S._LOCK:
            self._pending.pop(handle, None)
        if not r.get("access_token"):
            raise S.Refused("GitHub did not confirm the sign-in, start again")
        return {"token": self._admit(self.provider.user(r["access_token"]))}

    def _admit(self, user: dict) -> str:
        if type(user.get("id")) is not int or user.get("type") != "User":
            raise S.Refused("only personal GitHub accounts can teach")
        account = str(user["id"])
        if account != self.owner_id:
            if not self.open and not {account, str(user.get("login", "")).lower()} & self.invited:
                raise S.Refused("the shared model is open to invited people only for now")
            born = dt.datetime.fromisoformat(user["created_at"].replace("Z", "+00:00"))
            if (dt.datetime.now(dt.timezone.utc) - born).days < MIN_ACCOUNT_DAYS:
                raise S.Refused(f"this GitHub account is newer than {MIN_ACCOUNT_DAYS} days, try again later")
        who = self.pid(account)
        if who in self.blocked:
            raise S.Refused("this account can no longer teach the shared model")
        token = secrets.token_urlsafe(32)
        with S._LOCK:
            cut = (dt.date.today() - dt.timedelta(days=SESSION_DAYS)).isoformat()
            live = {k: s for k, s in self._sessions.items() if s["day"] >= cut}
            for k in [k for k, s in live.items() if s["who"] == who][: -(MAX_SESSIONS - 1)]:
                del live[k]
            live[_hash(token)] = {"who": who, "day": S._today(), "terms": terms.VERSION}
            S._write(self.dir / "sessions.json", live)
            self._sessions = live
        return token

    def signout(self, token: str) -> None:
        with S._LOCK:
            live = {k: s for k, s in self._sessions.items() if k != _hash(token)}
            S._write(self.dir / "sessions.json", live)
            self._sessions = live

    # -------------------------------------------------------------- lessons, in memory over files
    def _people(self, what):
        return self._mem[what]

    def _load(self, what, me):
        return list(self._mem[what].get(me, []))

    def _save(self, what, me, items):
        super()._save(what, me, items)
        with S._LOCK:
            self._mem[what] = {k: v for k, v in dict(self._mem[what], **{me: items}).items() if v}
        if what == "ear":
            self._dirty.set()

    # -------------------------------------------------------------- the model
    def model(self):
        return self._fitted

    def _use(self, m: dict) -> dict:
        return dict(m, released=False, weights=M.base_weights()) if self.freeze else m

    def refit(self) -> None:
        with S._LOCK:
            ear = {who: v for who, v in self._mem["ear"].items() if who not in self.blocked}
        r = np.random.default_rng(0)
        each = max(8, FIT_CHORDS // max(1, len(ear)))  # keeps memory flat however many people teach
        people = []
        for who, lessons in ear.items():
            ex = [e for les in lessons for e in les["ex"]]
            people.append({"id": who, "ex": ex if len(ex) <= each else [ex[i] for i in r.choice(len(ex), each, replace=False)]})
        m = M.shared_model(people)
        m["chords"] = sum(len(les["ex"]) for v in ear.values() for les in v)
        S._write(self.dir / "model.json", {"blocked": sorted(self.blocked), "model": {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in m.items()}})
        self._fitted = self._use(m)

    def keep_fitting(self) -> None:
        def loop():
            while True:
                self._dirty.wait()
                self._dirty.clear()
                try:
                    self.refit()
                except Exception:
                    log.exception("refit failed; the last model stays in use")
                time.sleep(self.fit_every)
        threading.Thread(target=loop, daemon=True).start()

    def table(self) -> list[dict]:
        w = self._fitted["weights"]
        ids = sorted(set(self._mem["ear"]) | set(self._mem["manager"]))
        ex = {i: [e for les in self._mem["ear"].get(i, []) for e in les["ex"]] for i in ids}
        return [{"person": i, "chords": len(ex[i]), "rules": len(self._mem["manager"].get(i, [])), "blocked": i in self.blocked,
                 "model_agrees": round(M.accuracy(w, ex[i]), 2) if ex[i] else None} for i in ids]


def from_env() -> Hub:
    e = os.environ
    if not e.get("SHEMA_HUB_CLIENT_ID"):
        raise S.Refused("set SHEMA_HUB_CLIENT_ID")
    return Hub(S.root() / "hub", e.get("SHEMA_HUB_OWNER", ""), e.get("SHEMA_HUB_PEOPLE", ""), GitHub(e["SHEMA_HUB_CLIENT_ID"]),
               e.get("SHEMA_HUB_BLOCKED", ""), e.get("SHEMA_HUB_FREEZE") == "1")


def app(hub: Hub):
    from starlette.applications import Starlette

    from .web import routes

    hub.keep_fitting()
    return Starlette(routes=routes(hub))


def main() -> None:
    a = argparse.ArgumentParser(description="Shema hub")
    a.add_argument("--host", default="127.0.0.1")
    a.add_argument("--port", type=int, default=int(os.environ.get("PORT", 8342)))
    a.add_argument("--people", action="store_true", help="print who taught how much, and stop")
    o = a.parse_args()
    try:
        hub = from_env()
    except S.Refused as e:
        raise SystemExit(f"shema hub: {e}") from None
    if o.people:
        print(json.dumps(hub.table(), indent=1))
        return
    import uvicorn

    logging.basicConfig(level=logging.INFO)
    print(f"shema hub -> http://{o.host}:{o.port}, open to {'everyone' if hub.open else 'invited people'}")
    uvicorn.run(app(hub), host=o.host, port=o.port, log_level="warning", limit_concurrency=100)


if __name__ == "__main__":
    main()
