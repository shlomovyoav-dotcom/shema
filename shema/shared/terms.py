"""The terms, and whether the person at this computer agreed to them. Nothing in Shema runs before that."""
from __future__ import annotations

from pathlib import Path

from . import store as S

VERSION = "2026-12-28"  # change it with the text: everyone is asked again


def text(language: str = "en") -> str:
    return (Path(__file__).parent / f"terms.{'he' if language == 'he' else 'en'}.md").read_text(encoding="utf-8")


def accepted() -> bool:
    return S._read(S.root() / "terms.json", {}).get("version") == VERSION


def accept() -> None:
    S._write(S.root() / "terms.json", {"version": VERSION, "day": S._today()})


def withdraw() -> None:
    (S.root() / "terms.json").unlink(missing_ok=True)


def require() -> None:
    if not accepted():
        raise S.Terms("Shema's terms are not agreed to yet. Call shema_terms, show them to the user, and ask if they agree")
