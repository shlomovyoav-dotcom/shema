"""What reaches Claude when a tool fails: the words, not a bare "Error executing tool"."""
from __future__ import annotations

import asyncio

import pytest


@pytest.fixture()
def server(tmp_path, monkeypatch):
    monkeypatch.setenv("SHEMA_SHARED_DIR", str(tmp_path / "shared"))
    monkeypatch.setenv("SHEMA_CACHE", str(tmp_path / "cache"))
    monkeypatch.setenv("SHEMA_STYLE_DIR", str(tmp_path / "styles"))
    monkeypatch.setenv("SHEMA_HUB_URL", "")
    monkeypatch.delenv("SHEMA_ALLOW_DOWNLOAD", raising=False)
    import shema.server as s

    return s


def failure(server, name: str, **arguments) -> str:
    with pytest.raises(Exception) as caught:
        asyncio.run(server.mcp.call_tool(name, arguments))
    return str(caught.value)


def agree(server) -> None:
    from shema.shared import terms

    asyncio.run(server.mcp.call_tool("agree_to_terms", {"version": terms.VERSION, "user_said_yes": True}))


def test_terms_come_first(server):
    assert "shema_terms" in failure(server, "listen", source="x.wav")


def test_a_missing_file_is_named(server):
    agree(server)
    assert "audio file not found" in failure(server, "listen", source="/no/such/file.wav")


def test_a_link_says_downloads_are_opt_in(server):
    agree(server)
    assert "SHEMA_ALLOW_DOWNLOAD" in failure(server, "listen", source="https://example.com/a.mp3")


def test_a_spotify_link_points_to_resolve_spotify(server):
    agree(server)
    assert "resolve_spotify" in failure(server, "listen", source="https://open.spotify.com/track/4uLU6hMCjMI75M1A2tKUQC")


def test_an_unknown_style_points_to_list_styles(server):
    agree(server)
    assert "list_styles" in failure(server, "describe_style", style_name="nobody")


def test_vocals_without_demucs_is_refused_not_silent(server, progression_wav, monkeypatch):
    agree(server)
    from shema import stems

    monkeypatch.setattr(stems, "demucs_available", lambda: False)
    assert "deep tier" in failure(server, "analyze_tuning", source=progression_wav, stem="vocals", duration=5.0)
    assert "silent" in stems.separate(progression_wav)["note"]


def test_a_fallback_split_is_redone_once_demucs_is_there(server, progression_wav, monkeypatch):
    from shema import stems

    monkeypatch.setattr(stems, "demucs_available", lambda: False)
    assert stems.separate(progression_wav)["engine"].startswith("hpss")
    monkeypatch.setattr(stems, "demucs_available", lambda: True)
    monkeypatch.setattr(stems, "_separate_demucs", lambda path, cache, model: {n: str(cache / f"{n}.wav") for n in stems.STEM_NAMES})
    assert stems.separate(progression_wav)["engine"] == "demucs:htdemucs"
