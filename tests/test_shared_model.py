"""The shared model: both implementations agree, the release gate holds, and sharing asks first."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from shema.shared import model as M
from shema.shared import store as S
from shema.shared.web import routes

HERE = Path(__file__).parent


@pytest.fixture(scope="module")
def js():
    if not shutil.which("node"):
        pytest.skip("needs node")
    return json.loads(subprocess.run(["node", str(HERE / "shared_probe.js")], capture_output=True, check=True, text=True).stdout)


def test_python_and_page_hear_the_same(js):
    ch = M.chroma(np.array(js["audio"]))
    for (a, b), want in zip([(0.1, 1.9), (2.1, 3.9)], js["pooled"]):
        assert np.allclose(M.pool(ch, a, b), want, atol=1e-3)
    v = np.array(js["people"][0]["ex"][0][0]) / 99
    assert np.allclose(M.log_probs(M.base_weights(), v)[0], js["logp"], atol=1e-6)


def test_python_and_page_learn_the_same(js):
    w, V = M.fit(js["people"], M.base_weights()), np.array([e[0] for p in js["people"] for e in p["ex"]]) / 99
    a, b = np.exp(M.log_probs(w, V)), np.exp(M.log_probs(np.array(js["fitted"]), V))
    assert np.abs(a - b).max() < 0.12


def test_chart_lands_even_when_the_beat_is_half_time(js):
    assert js["good"]["fits"] and js["good"]["key"] == 0 and js["good"]["step"] == 0.5 and js["good"]["at4"] == "Dm7"
    assert not js["bad"]["fits"]


def test_chord_spellings(js):
    assert js["names"] == {"C": "C", "Bb-7": "Bbm7", "F#ø": "F#m7b5", "Ebmaj9": "Ebmaj7", "G13": "G7", "Dm6": "Dm", "A7sus4": "Asus4", "C^7": "Cmaj7",
                           "Bdim7": "Bdim", "G/B": "G", "E7alt": "E7", "Caug": None, "H7": None, "CM7": "Cmaj7", "Dmi7": "Dm7", "Go": "Gdim"}


def test_chat_and_page_read_chord_names_alike(js):
    assert {n: None if M.parse_chord(n) < 0 else M.label(M.parse_chord(n)) for n in js["names"]} == js["names"]


def _people(n, wrong=False, seed=0):
    """People who all voice chords in one way the starting weights get wrong."""
    r, start = np.random.default_rng(seed), np.zeros(200)
    for q, tones in enumerate([(0, 4, 7), (0, 4, 7, 10), (0, 4, 7, 11), (0, 3, 7), (0, 3, 7, 10), (0, 3, 6, 10), (0, 3, 6), (0, 5, 7)]):
        start[[q * 25 + t for t in tones]] = 3
    out = []
    for i in range(n):
        ex = []
        for _ in range(24):
            k = int(r.integers(96))
            v = r.random(24) * 0.25
            for t in np.flatnonzero(start[k // 12 * 25: k // 12 * 25 + 12])[1:]:  # no root in the right hand
                v[(k + t) % 12] = 0.6
            v[12 + k % 12] = 0.95
            ex.append([[int(99 * x) for x in v], int(r.integers(96)) if wrong else k])
        out.append({"id": f"p{i}", "ex": ex})
    return out, start


def test_gate_releases_real_learning_and_blocks_the_rest():
    good, start = _people(8)
    m = M.shared_model(good, start)
    assert m["released"] and m["after"] > m["before"] + 0.1
    assert not M.shared_model(good[:4], start)["released"], "too few people"
    bad, _ = _people(8, wrong=True)
    m = M.shared_model(bad, start)
    assert not m["released"] and np.array_equal(m["weights"], start)


def test_one_person_cannot_outweigh_the_rest():
    good, start = _people(6)
    loud = {"id": "loud", "ex": [[e[0], (e[1] + 1) % 96] for e in good[0]["ex"]] * 80}
    test, _ = _people(1, seed=9)
    assert M.accuracy(M.fit(good + [loud], start), test[0]["ex"]) > M.accuracy(start, test[0]["ex"])


# ------------------------------------------------------------------ sharing
@pytest.fixture
def client(tmp_path, monkeypatch):
    from starlette.applications import Starlette
    from starlette.testclient import TestClient

    monkeypatch.setenv("SHEMA_SHARED_DIR", str(tmp_path))
    monkeypatch.delenv("SHEMA_HUB_URL", raising=False)

    from shema.shared import terms
    terms.accept()
    return lambda: TestClient(Starlette(routes=routes()))


LESSON = [[[10] * 24, k] for k in range(6)]


def test_lesson_needs_a_yes_and_can_be_taken_back(client):
    c = client()
    from shema.shared import terms
    terms.withdraw()
    assert c.post("/api/train/ear", json={"ex": LESSON}).status_code == 403
    assert not c.get("/api/train/state").json()["terms"]["accepted"]
    assert c.post("/api/train/agree", json={"version": "old"}).status_code == 400
    assert c.post("/api/train/agree", json={"version": terms.VERSION}).status_code == 200
    assert c.post("/api/train/ear", json={"ex": LESSON}).status_code == 200
    assert c.get("/api/train/state").json()["mine"]["chords"] == 6
    c.post("/api/train/forget", json={})
    s = c.get("/api/train/state").json()
    assert s["mine"]["chords"] == 0 and s["model"]["chords"] == 0


@pytest.mark.parametrize("ex", [None, [], LESSON * 100, [[[10] * 23, 1]] * 6, [[[100] * 24, 1]] * 6, [[[1.5] * 24, 1]] * 6, [[[1] * 24, 96]] * 6])
def test_bad_lessons_are_refused(client, ex):
    assert client().post("/api/train/ear", json={"ex": ex}).status_code == 400


def test_other_sites_cannot_post_to_the_local_trainer(client):
    body = json.dumps({"ex": LESSON})
    assert client().post("/api/train/ear", content=body, headers={"content-type": "text/plain"}).status_code == 400


def test_private_rule_and_draft_never_reach_the_shared_side(client, tmp_path):
    c = client()
    rule = {"kind": "booking", "rating": 2, "rule": "I play guitar, never piano", "task": "SECRET-TASK", "draft": "SECRET-DRAFT", "note": "SECRET-NOTE"}
    assert c.post("/api/train/rule", json=dict(rule, general=False)).status_code == 200
    assert c.post("/api/train/rule", json=dict(rule, rule="Open with the music and the date", general=True)).status_code == 200
    state = c.get("/api/train/state").json()
    assert [r["rule"] for r in state.pop("me")] == ["I play guitar, never piano"], "my own page shows my own rule"
    state = json.dumps(state)
    shared = "".join(f.read_text() for d in ("manager", "ear") for f in (tmp_path / d).glob("*"))
    assert "Open with the music" in state and "Open with the music" in shared
    assert "guitar" not in state + shared and "SECRET" not in state + shared
    assert [r["rule"] for r in S.private_rules()] == ["I play guitar, never piano"]


def test_page_files_are_served_and_nothing_else(client):
    c = client()
    for name in ("", "engine.js", "page.js", "worker.js", "base.json"):
        assert c.get("/train/" + name).status_code == 200
    assert c.get("/train/model.py").status_code == 404 and c.get("/train/..%2f..%2fserver.py").status_code == 404


def test_shared_ear_hears_a_synthetic_chord_and_says_it_is_unmeasured(tmp_path, monkeypatch, progression_wav):
    monkeypatch.setenv("SHEMA_SHARED_DIR", str(tmp_path))
    from shema.shared import tools

    got = {}

    class Fake:
        def tool(self):
            return lambda f: got.setdefault(f.__name__, f)
    tools.register(Fake(), RuntimeError)
    out = json.loads(got["hear_with_shared_ear"](str(progression_wav)))
    assert out["chords"] and out["real_audio_accuracy"] == "unmeasured" and out["model"].startswith("base")
    assert json.loads(got["training_status"]())["my_ear_lesson_done"] is False
    with pytest.raises(RuntimeError):
        got["save_manager_lesson"]("booking", 9, "a rule that is long enough", False)


# ------------------------------------------------------------------ the chat's side
def _call(name, **args):
    import asyncio

    from shema import server

    return asyncio.run(server.mcp.call_tool(name, args))


def _text(r):
    return "".join(c.text for c in (r[0] if isinstance(r, tuple) else getattr(r, "content", r)))


def test_no_tool_runs_before_the_terms(tmp_path, monkeypatch, progression_wav):
    import asyncio

    from shema import server
    from shema.shared import terms

    monkeypatch.setenv("SHEMA_SHARED_DIR", str(tmp_path))
    monkeypatch.delenv("SHEMA_HUB_URL", raising=False)
    names = [t.name for t in asyncio.run(server.mcp.list_tools())]
    assert len(names) > 25
    for name in ("list_charts", "listen", "learn_chords", "open_trainer"):
        with pytest.raises(Exception, match="terms"):
            _call(name, **{"listen": {"source": "x"}, "learn_chords": {"source": "x", "chords": []}}.get(name, {}))
    assert "\u05e9\u05de\u05e2" in _text(_call("shema_terms", language="he"))
    with pytest.raises(Exception, match="own yes"):
        _call("agree_to_terms", version=terms.VERSION, user_said_yes=False)
    _call("agree_to_terms", version=terms.VERSION, user_said_yes=True)
    _call("list_charts")
    got = json.loads(_text(_call("learn_chords", source=str(progression_wav), chords=[{"start": 0, "end": 1.5, "chord": "C"}, {"start": 2, "end": 3, "chord": "Caug"}])))
    assert got["learned"] == 1 and got["chord_types_shema_does_not_know"] == ["Caug"] and got["where"] == "this computer only"
    assert S.current().state(S.my_token())["mine"]["chords"] == 1
    _call("take_back_everything", user_said_yes=True)
    assert not terms.accepted() and not list((tmp_path / "ear").glob("*.json"))


@pytest.mark.parametrize("rule", ["Write to dana@club.example first", "Ask for 1500 up front", "Never under $90 a night", "Call 054 123 4567 before", "See www.club.example"])
def test_personal_details_cannot_go_in_a_shared_rule(tmp_path, rule):
    with pytest.raises(S.Refused):
        S.Store(tmp_path).add_rule("t" * 30, "money", 3, rule)


def test_an_ordinary_rule_can_be_shared(tmp_path):
    S.Store(tmp_path).add_rule("t" * 30, "booking", 3, "Offer 2 sets of 45 minutes and name the date first")
