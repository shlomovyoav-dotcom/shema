"""The hub: one GitHub account is one teacher, nothing personal is kept, and the plugin signs in through it."""
import datetime as dt
import json
import threading
import time

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from shema.shared import hub as H
from shema.shared import model as M
from shema.shared import store as S
from shema.shared import terms
from shema.shared.web import routes

OWNER, ANN, BOB = 1, 1000001, 1000002


class FakeGitHub:
    """Hands out codes; ``yes`` says who typed them."""

    def __init__(self):
        self.said, self.n, self.age, self.kind = {}, 0, 400, "User"

    def start(self):
        self.n += 1
        return {"device_code": f"d{self.n}", "user_code": f"CODE-{self.n}", "verification_uri": "https://github.com/login/device", "interval": 0, "expires_in": 900}

    def yes(self, user_code, account):
        self.said["d" + user_code.split("-")[1]] = account

    def poll(self, code):
        who = self.said.get(code)
        return {"error": "authorization_pending", "interval": 0} if who is None else {"error": "access_denied"} if who == "no" else {"access_token": f"gh-secret-{who}"}

    def user(self, token):
        who = int(token.rsplit("-", 1)[1])
        born = dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=self.age)
        return {"id": who, "login": f"Login{who}", "name": "Real Name", "email": "someone at mail.example", "type": self.kind, "created_at": born.strftime("%Y-%m-%dT%H:%M:%SZ")}


@pytest.fixture
def make(tmp_path, monkeypatch):
    monkeypatch.setenv("SHEMA_SHARED_DIR", str(tmp_path / "me"))
    monkeypatch.delenv("SHEMA_HUB_URL", raising=False)

    def go(people="everyone", **k):
        hub = H.Hub(tmp_path / "hub", str(OWNER), people, FakeGitHub(), **k)
        return hub, TestClient(Starlette(routes=routes(hub)))
    return go


def sign_in(hub, c, account):
    s = c.post("/api/signin/start", json={}).json()
    assert c.post("/api/signin/finish", json={"handle": s["handle"], "terms": terms.VERSION}).json() == {"wait": 0}
    hub.provider.yes(s["code"], account)
    r = c.post("/api/signin/finish", json={"handle": s["handle"], "terms": terms.VERSION})
    assert r.status_code == 200, r.text
    assert c.post("/api/signin/finish", json={"handle": s["handle"], "terms": terms.VERSION}).status_code == 400, "a sign-in works once"
    return {"x-shema-token": r.json()["token"]}


def lesson(seed=0, n=6):
    return [[[(seed * 7 + i) % 100] * 24, i] for i in range(n)]


def teach(c, head, ex):
    return c.post("/api/train/ear", json={"ex": ex}, headers=head)


def test_two_computers_are_one_person_and_two_accounts_are_two(make):
    hub, c = make()
    a1, a2, b = (sign_in(hub, c, who) for who in (ANN, ANN, BOB))
    assert teach(c, a1, lesson(1)).status_code == 200 and teach(c, a2, lesson(2)).status_code == 200 and teach(c, b, lesson(3)).status_code == 200
    assert teach(c, a2, lesson(1)).status_code == 400, "the same lesson twice"
    hub.refit()
    s = c.get("/api/train/state", headers=a1).json()
    assert s["model"]["people"] == 2 and s["model"]["chords"] == 18 and s["mine"]["chords"] == 12


def test_the_hub_takes_only_people_who_agreed_to_the_current_terms(make, monkeypatch):
    hub, c = make()
    s = c.post("/api/signin/start", json={}).json()
    assert c.post("/api/signin/finish", json={"handle": s["handle"]}).status_code == 403
    head = sign_in(hub, c, ANN)
    assert teach(c, head, lesson()).status_code == 200
    monkeypatch.setattr(terms, "VERSION", "later")
    assert teach(c, head, lesson(2)).status_code == 401 and c.get("/api/train/state", headers=head).status_code == 200
    assert c.post("/api/train/forget", json={}, headers=head).status_code == 200, "leaving is always possible"


def test_nothing_personal_or_secret_is_on_disk(make, tmp_path):
    hub, c = make()
    head = sign_in(hub, c, ANN)
    teach(c, head, lesson())
    kept = "".join(str(f) + f.read_text() for f in (tmp_path / "hub").rglob("*") if f.is_file())
    for private in (str(ANN), "Login", "Real Name", "mail.example", "gh-secret", head["x-shema-token"]):
        assert private not in kept


def test_forget_and_sign_out_leave_nothing(make, tmp_path):
    hub, c = make()
    head = sign_in(hub, c, ANN)
    teach(c, head, lesson())
    c.post("/api/train/rule", json={"kind": "money", "rating": 3, "rule": "Ask for half up front", "general": True}, headers=head)
    assert c.post("/api/train/forget", json={}, headers=head).status_code == 200
    assert c.post("/api/signin/out", json={}, headers=head).status_code == 200
    assert teach(c, head, lesson()).status_code == 401
    hub.refit()
    assert hub.model()["chords"] == 0
    assert hub.pid(ANN) not in "".join(str(f) + f.read_text() for f in (tmp_path / "hub").rglob("*") if f.is_file())


def test_only_the_owner_approves_and_others_see_only_approved(make):
    hub, c = make()
    owner, ann = sign_in(hub, c, OWNER), sign_in(hub, c, ANN)
    post = lambda who, act, **b: c.post("/api/train/" + act, json=b, headers=who).status_code
    assert post(ann, "rule", kind="money", rating=3, rule="Ask for half the fee up front", general=True) == 200
    assert post(ann, "rule", kind="money", rating=3, rule="my fee is private", general=False) == 400
    mine = c.get("/api/train/state", headers=ann).json()
    assert "me" not in mine and mine["pending"] == [] and mine["playbook"] == [] and not mine["owner"]
    rid = c.get("/api/train/state", headers=owner).json()["pending"][0]["id"]
    assert post(ann, "review", id=rid, approved=True) == 400 and post(owner, "review", id=rid, approved=True) == 200
    assert [p["rule"] for p in c.get("/api/train/state").json()["playbook"]] == ["Ask for half the fee up front"], "an open hub can be read without an account"
    assert c.get("/train/").status_code == 404, "the hub serves no page"


@pytest.mark.parametrize("change,said", [({"age": 3}, "newer"), ({"kind": "Organization"}, "personal")])
def test_accounts_that_cannot_teach(make, change, said):
    hub, c = make()
    vars(hub.provider).update(change)
    s = c.post("/api/signin/start", json={}).json()
    hub.provider.yes(s["code"], ANN)
    r = c.post("/api/signin/finish", json={"handle": s["handle"], "terms": terms.VERSION})
    assert r.status_code == 400 and said in r.json()["error"]


def test_invited_only(make):
    hub, c = make(people=f"login{ANN}")
    assert c.get("/api/train/state").status_code == 401, "a closed hub shows nothing"
    assert c.get("/api/train/state", headers=sign_in(hub, c, ANN)).status_code == 200 and sign_in(hub, c, OWNER)
    s = c.post("/api/signin/start", json={}).json()
    hub.provider.yes(s["code"], BOB)
    assert "invited" in c.post("/api/signin/finish", json={"handle": s["handle"], "terms": terms.VERSION}).json()["error"]


def test_made_up_and_old_tokens_are_refused(make):
    hub, c = make()
    head = sign_in(hub, c, ANN)
    for bad in ("", "x" * 43, hub.pid(ANN), next(iter(hub._sessions))):
        assert teach(c, {"x-shema-token": bad}, lesson()).status_code == 401
    for s in hub._sessions.values():
        s["day"] = "2020-01-01"
    assert teach(c, head, lesson()).status_code == 401


def test_blocked_person_is_out_of_the_model_after_a_restart(make):
    hub, c = make()
    head = sign_in(hub, c, ANN)
    teach(c, head, lesson())
    hub.refit()
    assert make()[0].model()["chords"] == 6, "a restart goes on with the last model"
    hub, c = make(blocked=hub.pid(ANN))
    assert hub.model()["chords"] == 0 and teach(c, head, lesson(4)).status_code == 400 and hub.table()[0]["blocked"]
    hub, c = make()
    hub.refit()
    assert hub.model()["chords"] == 6 and c.get("/api/train/state", headers=head).json()["mine"]["chords"] == 6, "a restart keeps people signed in"


def test_floods_are_stopped(make):
    hub, c = make()
    head = sign_in(hub, c, ANN)
    codes = [teach(c, head, None).status_code for _ in range(40)]
    assert codes[0] == 400 and codes[-1] == 429
    assert teach(c, sign_in(hub, c, BOB), lesson()).status_code == 200, "one person's flood does not stop another"
    assert 429 in [c.post("/api/signin/start", json={}).status_code for _ in range(70)]


def test_freeze_puts_everyone_back_on_the_starting_model(make, monkeypatch):
    monkeypatch.setattr(M, "shared_model", lambda people: {"released": True, "weights": M.base_weights() + 1, "candidate": M.base_weights() + 1})
    hub = make()[0]
    hub.refit()
    assert hub.model()["released"]
    m = make(freeze=True)[0].model()
    assert not m["released"] and (m["weights"] == M.base_weights()).all()


def test_the_hub_will_not_start_half_configured(tmp_path):
    for owner, people in (("", "everyone"), ("name", "everyone"), ("1", ""), ("1", " , ")):
        with pytest.raises(S.Refused):
            H.Hub(tmp_path, owner, people, FakeGitHub())


# ------------------------------------------------------------------ the plugin's side, over real HTTP
@pytest.fixture
def live(make, monkeypatch):
    import uvicorn

    hub, _ = make(fit_every=0.05)
    server = uvicorn.Server(uvicorn.Config(H.app(hub), host="127.0.0.1", port=0, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.01)
    url = f"http://127.0.0.1:{server.servers[0].sockets[0].getsockname()[1]}"
    monkeypatch.setenv("SHEMA_HUB_URL", url)
    yield hub, TestClient(Starlette(routes=routes())), url
    server.should_exit = True


def test_the_plugin_signs_in_teaches_and_signs_out(live, tmp_path):
    hub, c, url = live
    s = c.get("/api/train/state").json()
    assert s["signed_in"] is False and "closed" not in s and s["where"] == "local" and len(s["model"]["weights"]) == 200
    assert teach(c, {}, lesson()).status_code == 403
    assert c.post("/api/signin/start", json={}).status_code == 403, "the terms come first"
    terms.accept()
    assert teach(c, {}, lesson(9)).status_code == 200 and not hub._mem["ear"], "before sign-in it stays on this computer"
    code = c.post("/api/signin/start", json={}).json()
    assert "handle" not in code
    hub.provider.yes(code["code"], ANN)
    r = c.post("/api/signin/finish", json={})
    assert r.json() == {"done": True}, "the page never sees the token"
    saved = tmp_path / "me" / "hub.json"
    assert saved.stat().st_mode & 0o077 == 0 and json.loads(saved.read_text())["url"] == url
    assert teach(c, {}, lesson()).status_code == 200
    until = time.monotonic() + 20
    while hub.model()["chords"] != 6 and time.monotonic() < until:
        time.sleep(0.05)
    s = c.get("/api/train/state").json()
    assert s["signed_in"] and "closed" not in s and s["mine"]["chords"] == 6 and s["model"]["chords"] == 6 and s["where"] == "hub"
    c.post("/api/train/rule", json={"kind": "money", "rating": 3, "rule": "PRIVATE to this computer", "general": False, "task": "PRIVATE"})
    assert "PRIVATE" not in "".join(f.read_text() for f in hub.dir.rglob("*") if f.is_file())
    assert c.post("/api/signin/out", json={}).status_code == 200 and not saved.exists() and not hub._sessions
    assert c.get("/api/train/state").json()["where"] == "local"


def test_a_token_goes_only_to_the_hub_that_gave_it(live):
    hub, c, url = live
    here = S.Remote(url)
    here._keep("t" * 43)
    assert here._token() and S.Remote("https://other.example")._token() == ""
    with pytest.raises(S.Refused):
        S.Remote("http://other.example")
    assert here.state(None)["signed_in"] is False, "a token the hub does not know is dropped, and reading goes on"


def test_many_people_teach_at_once(live):
    hub, _, url = live
    c = TestClient(Starlette(routes=routes(hub)))
    heads, wrong = [sign_in(hub, c, 2000 + i) for i in range(20)], []

    def one(i):
        for k in range(3):
            if teach(c, heads[i], lesson(100 * i + k, 8)).status_code != 200 or c.get("/api/train/state", headers=heads[i]).status_code != 200:
                wrong.append((i, k))
    jobs = [threading.Thread(target=one, args=(i,)) for i in range(20)]
    [j.start() for j in jobs], [j.join() for j in jobs]
    assert not wrong
    hub.refit()
    assert hub.model()["people"] == 20 and hub.model()["chords"] == 480
    assert sum(len(les["ex"]) for f in (hub.dir / "ear").glob("*.json") for les in json.loads(f.read_text())) == 480


def test_a_sign_in_that_ended_falls_back_to_this_computer(live):
    hub, c, url = live
    terms.accept()
    S.Remote(url)._keep("t" * 43)
    hub.open = False
    s = c.get("/api/train/state")
    assert s.status_code == 200 and s.json()["where"] == "local" and s.json()["signed_in"] is False
    assert teach(c, {}, lesson()).status_code == 200


def test_no_hub_when_it_is_switched_off(make, monkeypatch):
    monkeypatch.setenv("SHEMA_HUB_URL", "")
    c = TestClient(Starlette(routes=routes()))
    terms.accept()
    assert "signed_in" not in c.get("/api/train/state").json() and c.post("/api/signin/start", json={}).status_code == 404
