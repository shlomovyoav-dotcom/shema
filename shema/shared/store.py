"""Where lessons live. ``Store`` is a folder (this computer, or the hub); ``Remote`` is a hub over HTTP.

What is shared: the ear lessons (numbers and chord names) and the manager *rules* a musician marks as general.
What never leaves the computer: audio, charts, tasks, drafts, notes, and anything marked "only about me".
A general rule reaches other people only after the owner approves it, because rules are read by Claude.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import secrets
import threading
import urllib.error
import urllib.request
from pathlib import Path

from . import model as M

KINDS = ["booking", "application", "promotion", "scoring notes", "scheduling", "money", "other"]
MAX_LESSON, MAX_KEPT, MAX_PER_DAY, MAX_RULE = 400, 2000, 10, 400
_LOCK = threading.RLock()


class Refused(ValueError):
    """The request cannot be accepted; the message is safe to show."""


def _today() -> str:
    return dt.date.today().isoformat()


def root() -> Path:
    return Path(os.environ.get("SHEMA_SHARED_DIR") or Path.home() / ".shema" / "shared")


def _read(path: Path, default):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def my_token() -> str:
    """This computer's secret. Others only ever see a hash of it."""
    f = root() / "me.json"
    with _LOCK:
        if not f.exists():
            _write(f, {"token": secrets.token_urlsafe(32)})
            f.chmod(0o600)
        return json.loads(f.read_text())["token"]


def person_id(token: str) -> str:
    if not isinstance(token, str) or len(token) < 20:
        raise Refused("missing or short token")
    return hashlib.sha256(token.encode()).hexdigest()[:20]


def clean_rule(kind, rating, rule) -> dict:
    if kind not in KINDS:
        raise Refused("unknown kind of task")
    if type(rating) is not int or not 1 <= rating <= 5:
        raise Refused("rating must be 1 to 5")
    rule = " ".join(str(rule or "").split())
    if not 8 <= len(rule) <= MAX_RULE:
        raise Refused(f"write the rule in 8 to {MAX_RULE} characters")
    return {"kind": kind, "rating": rating, "rule": rule}


class Store:
    def __init__(self, folder: Path, owner: str | None = None):
        self.dir, self.owner = Path(folder), owner  # owner: a person id, or None when everyone here is the owner
        self._cache: tuple[str, dict] | None = None

    def is_owner(self, me: str) -> bool:
        return self.owner is None or me == self.owner

    def _people(self, what: str) -> dict[str, list]:
        return {f.stem: _read(f, []) for f in sorted((self.dir / what).glob("*.json"))}

    def model(self) -> dict:
        with _LOCK:
            people = [{"id": who, "ex": [e for les in lessons for e in les["ex"]]} for who, lessons in self._people("ear").items()]
            key = hashlib.sha256(json.dumps(people).encode()).hexdigest()
            if not self._cache or self._cache[0] != key:
                self._cache = (key, M.shared_model(people))
            return self._cache[1]

    def state(self, token: str) -> dict:
        me = person_id(token)
        ear, rules, playbook = self._people("ear"), self._people("manager"), _read(self.dir / "playbook.json", [])
        days: dict[str, dict] = {}
        for what, people in (("ear", ear), ("manager", rules)):
            for who, items in people.items():
                for it in items:
                    d = days.setdefault(it["day"], {"ear": 0, "manager": 0, "mine_ear": False, "mine_manager": False})
                    d[what] += 1
                    d["mine_" + what] |= who == me
        m = self.model()
        shown = {k: v for k, v in m.items() if k not in ("weights", "candidate")}
        done = {p["id"] for p in playbook}
        pending = [dict(r) for items in rules.values() for r in items if r["id"] not in done]
        return {
            "today": _today(), "owner": self.is_owner(me), "days": days,
            "mine": {"chords": sum(len(x["ex"]) for x in ear.get(me, [])), "rules": len(rules.get(me, []))},
            "model": dict(shown, weights=[round(float(v), 4) for v in m["weights"]], candidate=[round(float(v), 4) for v in m["candidate"]]),
            "playbook": [p for p in playbook if p["approved"]],
            "pending": pending if self.is_owner(me) else [],
        }

    def add_ear(self, token: str, ex: list) -> None:
        me = person_id(token)
        if not isinstance(ex, list) or not 4 <= len(ex) <= MAX_LESSON or not all(M.valid_example(e) for e in ex):
            raise Refused(f"a lesson is 4 to {MAX_LESSON} checked chords")
        with _LOCK:
            f = self.dir / "ear" / f"{me}.json"
            lessons = _read(f, [])
            if sum(x["day"] == _today() for x in lessons) >= MAX_PER_DAY:
                raise Refused("that is enough lessons for one day")
            lessons.append({"day": _today(), "ex": ex})
            while sum(len(x["ex"]) for x in lessons) > MAX_KEPT:
                lessons.pop(0)
            _write(f, lessons)

    def add_rule(self, token: str, kind, rating, rule) -> dict:
        me, r = person_id(token), clean_rule(kind, rating, rule)
        with _LOCK:
            f = self.dir / "manager" / f"{me}.json"
            rules = _read(f, [])
            if sum(x["day"] == _today() for x in rules) >= MAX_PER_DAY:
                raise Refused("that is enough rules for one day")
            r.update(id=secrets.token_hex(8), day=_today())
            _write(f, (rules + [r])[-200:])
        return r

    def review(self, token: str, rule_id: str, approved: bool) -> None:
        if not self.is_owner(person_id(token)):
            raise Refused("only the owner reviews rules")
        with _LOCK:
            found = next((r for items in self._people("manager").values() for r in items if r["id"] == rule_id), None)
            if not found:
                raise Refused("no such rule")
            book = [p for p in _read(self.dir / "playbook.json", []) if p["id"] != rule_id]
            _write(self.dir / "playbook.json", book + [{"id": rule_id, "kind": found["kind"], "rule": found["rule"], "approved": bool(approved)}])

    def forget(self, token: str) -> None:
        """Take back everything this person taught. The model is refitted without it."""
        me = person_id(token)
        with _LOCK:
            gone = {r["id"] for r in _read(self.dir / "manager" / f"{me}.json", [])}
            for what in ("ear", "manager"):
                (self.dir / what / f"{me}.json").unlink(missing_ok=True)
            _write(self.dir / "playbook.json", [p for p in _read(self.dir / "playbook.json", []) if p["id"] not in gone])


class Remote:
    """The same calls against a hub started with ``python -m shema.shared.web --hub``."""

    def __init__(self, url: str):
        if not url.startswith("https://") and not url.startswith("http://127.0.0.1"):
            raise Refused("SHEMA_HUB_URL must be https")
        self.url = url.rstrip("/")

    def _call(self, token: str, path: str, body=None):
        req = urllib.request.Request(self.url + path, data=None if body is None else json.dumps(body).encode(),
                                     headers={"content-type": "application/json", "x-shema-token": token})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            try:
                raise Refused(json.loads(e.read())["error"]) from None
            except (ValueError, KeyError):
                raise Refused(f"the shared model answered {e.code}") from None
        except urllib.error.URLError:
            raise Refused("the shared model cannot be reached") from None

    def state(self, token):
        return self._call(token, "/api/train/state")

    def add_ear(self, token, ex):
        self._call(token, "/api/train/ear", {"ex": ex, "consent": True})

    def add_rule(self, token, kind, rating, rule):
        return self._call(token, "/api/train/rule", dict(clean_rule(kind, rating, rule), general=True, consent=True))

    def review(self, token, rule_id, approved):
        self._call(token, "/api/train/review", {"id": rule_id, "approved": approved})

    def forget(self, token):
        self._call(token, "/api/train/forget", {})


def current():
    """The hub when SHEMA_HUB_URL is set; otherwise this computer only."""
    url = os.environ.get("SHEMA_HUB_URL")
    return Remote(url) if url else Store(root())


def keep_private(entry: dict) -> None:
    """Append the full manager lesson (task, draft, note, fix) to a file on this computer only."""
    with _LOCK:
        f = root() / "private" / "manager.jsonl"
        f.parent.mkdir(parents=True, exist_ok=True)
        with f.open("a", encoding="utf-8") as out:
            out.write(json.dumps(dict(entry, day=_today()), ensure_ascii=False) + "\n")


def private_rules() -> list[dict]:
    f = root() / "private" / "manager.jsonl"
    rows = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line] if f.exists() else []
    return [{"kind": r["kind"], "rule": r["rule"]} for r in rows if not r["general"] and r["rule"]]
