"""Splits with a leakage guard.

The reason this module exists: a transcription score is only meaningful if the
priors that conditioned the transcriber were fitted on material the test set
cannot see. Shema's `learn_transcription` extracts performed scale, tessitura
and interval/duration vocabulary from a reference. Those priors are close to an
answer key. If the fit item and the test item come from the same performer, the
same piece, or the same synthesis config, a large F1 gain is guaranteed and
means nothing.

So this module refuses to build such a split. It raises rather than warns,
because a warning in a log is exactly how a bad number reaches a slide.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import unicodedata
from dataclasses import dataclass, field, asdict
from typing import Iterable, Sequence


class LeakageError(RuntimeError):
    """Raised when a fit/test split would let priors see the answer."""


def source_key(value: str | None) -> str | None:
    """Canonical form of a source id or synth config, used for every
    comparison in this module. "Wes Montgomery", "wes-montgomery" and
    " WES_MONTGOMERY " are one performer; comparing raw strings would let the
    same player sit on both sides of a split under two spellings."""
    if value is None:
        return None
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    return re.sub(r"[\W_]+", " ", text).strip()


@dataclass(frozen=True)
class Item:
    """One evaluable recording.

    `source_id` is the unit of independence — the thing that must not straddle
    the split. In GuitarSet that is the player; in MAESTRO the composition; in
    a personal catalogue the artist. Get this wrong and every number downstream
    is inflated.

    `synth_config` is set only for generated audio. Two items sharing a
    synth_config are the same experiment run twice, never train and test.
    """
    item_id: str
    audio_path: str
    ref_path: str
    source_id: str
    kind: str = "notes"            # "notes" | "chords"
    synth_config: str | None = None
    meta: dict = field(default_factory=dict)

    def fingerprint(self) -> str:
        return hashlib.sha1(
            f"{source_key(self.source_id)}|{source_key(self.synth_config)}".encode()
        ).hexdigest()[:12]


@dataclass
class Split:
    fit: list[Item]
    test: list[Item]

    def summary(self) -> dict:
        return {
            "n_fit": len(self.fit),
            "n_test": len(self.test),
            "fit_sources": sorted({i.source_id for i in self.fit}),
            "test_sources": sorted({i.source_id for i in self.test}),
            "disjoint_sources": not (
                {source_key(i.source_id) for i in self.fit}
                & {source_key(i.source_id) for i in self.test}),
        }


def assert_no_leakage(fit: Sequence[Item], test: Sequence[Item]) -> None:
    """Three checks, in the order they actually bite in practice."""
    fit_sources = {source_key(i.source_id) for i in fit}
    test_sources = {source_key(i.source_id) for i in test}
    shared = fit_sources & test_sources
    if shared:
        raise LeakageError(
            "fit and test share source(s): " + ", ".join(sorted(shared)) +
            ". Priors fitted on one recording by a source will transfer to "
            "another recording by the same source for reasons that have "
            "nothing to do with transcription quality."
        )

    fit_synth = {source_key(i.synth_config) for i in fit if i.synth_config}
    test_synth = {source_key(i.synth_config) for i in test if i.synth_config}
    shared_synth = fit_synth & test_synth
    if shared_synth:
        raise LeakageError(
            "fit and test were produced by the same generator config: " +
            ", ".join(sorted(shared_synth)) +
            ". A score on this pair measures the generator's consistency, not "
            "the transcriber. Evaluate on recorded audio instead."
        )

    fit_items = {i.item_id for i in fit}
    dupes = fit_items & {i.item_id for i in test}
    if dupes:
        raise LeakageError("item(s) in both fit and test: " + ", ".join(sorted(dupes)))


def source_disjoint_split(
    items: Iterable[Item],
    fit_fraction: float = 0.4,
    seed: int = 0,
) -> Split:
    """Split by source, never by item. Then verify, because the split logic
    itself is a thing that can be wrong."""
    items = list(items)
    if not items:
        raise ValueError("no items to split")
    sources = sorted({source_key(i.source_id) for i in items})
    if len(sources) < 2:
        raise LeakageError(
            f"only one source ({sources[0]}) — a source-disjoint split is "
            "impossible. Add material from another player/performer/artist "
            "before quoting a prior-conditioned number."
        )
    rng = random.Random(seed)
    rng.shuffle(sources)
    n_fit = max(1, min(len(sources) - 1, round(len(sources) * fit_fraction)))
    fit_src = set(sources[:n_fit])
    fit = [i for i in items if source_key(i.source_id) in fit_src]
    test = [i for i in items if source_key(i.source_id) not in fit_src]
    assert_no_leakage(fit, test)
    return Split(fit=fit, test=test)


def write_split(split: Split, path: str) -> None:
    """Persist the split so a reported number can be reproduced exactly."""
    with open(path, "w") as f:
        json.dump(
            {
                "summary": split.summary(),
                "fit": [asdict(i) for i in split.fit],
                "test": [asdict(i) for i in split.test],
            },
            f,
            indent=2,
        )
