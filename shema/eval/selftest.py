"""Self-test — runs with no dataset, in under a second.

Its job is not to score a transcriber. Its job is to prove three things about
the harness before you trust a number it prints:

  1. the metrics agree with mir_eval on cases whose answer is known by hand
  2. the leakage guard actually raises on the split that produced 0.84 -> 0.99
  3. a "learning" gain built from noise is reported as unsupported

Run:  python -m shema.eval.selftest
"""
from __future__ import annotations

import random

from .metrics import compare, score_chords, score_notes, score_tuning
from .splits import Item, LeakageError, assert_no_leakage, source_disjoint_split

OK, FAIL = "  ok  ", " FAIL "


def check(name, cond, detail=""):
    print(f"[{OK if cond else FAIL}] {name}" + (f"  — {detail}" if detail else ""))
    return bool(cond)


def main() -> int:
    passed = True
    print("\nshema.eval self-test\n" + "-" * 58)

    # 1 ── metrics behave on hand-checkable cases -------------------------
    ref = [(0.0, 0.5, 60), (0.5, 1.0, 62), (1.0, 1.5, 64), (1.5, 2.0, 65)]
    s = score_notes(ref, ref)
    passed &= check("perfect transcription scores 1.0", abs(s.onset_f1 - 1.0) < 1e-9)

    half = ref[:2] + [(1.0, 1.5, 71), (1.5, 2.0, 72)]   # two right, two wrong
    s = score_notes(ref, half)
    passed &= check("half-wrong transcription scores 0.5",
                    abs(s.onset_f1 - 0.5) < 1e-9, f"F1={s.onset_f1:.3f}")

    late = [(o + 0.12, f + 0.12, p) for o, f, p in ref]   # 120 ms late, tol 50 ms
    s = score_notes(ref, late)
    passed &= check("notes outside the onset tolerance score 0.0", s.onset_f1 == 0.0)

    right_notes_wrong_lengths = [(o, o + 0.05, p) for o, f, p in ref]
    s = score_notes(ref, right_notes_wrong_lengths)
    passed &= check("onset-only flatters a transcriber that gets durations wrong",
                    s.onset_f1 == 1.0 and s.offset_f1 < 0.3,
                    f"onset={s.onset_f1:.2f} onset+offset={s.offset_f1:.2f}")

    ri = [[0, 2], [2, 4]]
    c = score_chords(ri, ["C:maj", "A:min"], ri, ["C:maj7", "A:min7"])
    passed &= check("sevenths vocabulary is stricter than majmin",
                    c["majmin"] >= c["sevenths"],
                    f"majmin={c['majmin']} sevenths={c['sevenths']}")

    t = score_tuning([0, 150, 350, 500, 700, 850, 1000],
                     [3, 147, 358, 494, 706, 861, 992])
    passed &= check("tuning error is reported per degree",
                    t["n_degrees"] == 7 and t["max_cents"] < 15,
                    f"max {t['max_cents']}¢, {t['within_10_cents']}/7 within 10¢")

    try:
        score_tuning([0, 150, 350], [0, 150])
        passed &= check("mismatched degree counts must raise", False)
    except ValueError:
        passed &= check("mismatched degree counts raise instead of padding", True)

    # 2 ── the leakage guard catches the split that inflated the claim ----
    # the exact shape that produced the 0.84 -> 0.99 jump: two different
    # "sources" that are in fact the same generator run twice
    fit = [Item("gen_a", "a.wav", "a.mid", source_id="run-a", synth_config="dense-line-v1")]
    test = [Item("gen_b", "b.wav", "b.mid", source_id="run-b", synth_config="dense-line-v1")]
    try:
        assert_no_leakage(fit, test)
        passed &= check("same-generator fit/test must raise", False)
    except LeakageError as e:
        passed &= check("same-generator fit/test raises", True,
                        "measures the generator, not the transcriber")

    one_player = [Item(f"t{i}", "a.wav", "a.mid", source_id="player-00") for i in range(6)]
    try:
        source_disjoint_split(one_player)
        passed &= check("single-source suite must raise", False)
    except LeakageError:
        passed &= check("single-source suite raises", True,
                        "cannot hold out a source when there is only one")

    many = [Item(f"t{i}", "a.wav", "a.mid", source_id=f"player-{i//3:02d}") for i in range(18)]
    sp = source_disjoint_split(many, fit_fraction=0.4, seed=3)
    overlap = {i.source_id for i in sp.fit} & {i.source_id for i in sp.test}
    passed &= check("a valid split holds sources apart", not overlap,
                    f"{len(sp.fit)} fit / {len(sp.test)} test, sources disjoint")

    # 3 ── a gain built from noise is reported as unsupported -------------
    rng = random.Random(11)
    before = [rng.uniform(0.55, 0.85) for _ in range(12)]
    noise = [b + rng.uniform(-0.05, 0.05) for b in before]
    r = compare(before, noise, "note onset F1")
    passed &= check("noise-sized 'improvement' is reported as unsupported",
                    not r["supported"],
                    f"delta {r['delta_mean']:+.3f}, ci {r['delta_ci95']}")

    real = [min(1.0, b + 0.09 + rng.uniform(-0.01, 0.01)) for b in before]
    r = compare(before, real, "note onset F1")
    passed &= check("a consistent real gain is reported as supported",
                    r["supported"], f"delta {r['delta_mean']:+.3f}, ci {r['delta_ci95']}")

    print("-" * 58)
    print(("all checks passed" if passed else "SOME CHECKS FAILED") + "\n")
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
