"""shema.eval — held-out evaluation for Shema's transcription claims."""
from .splits import Item, Split, LeakageError, source_disjoint_split
from .metrics import score_notes, score_chords, score_tuning, aggregate, compare
from .harness import run_notes, run_chords, stamp_report, PUBLISHED_BASELINES, SUITES
from .wjd import (Solo, WJDError, connect as wjd_connect, list_solos,
                  solo_notes, solo_chords, solo_tuning_reference, wjd_items,
                  make_loader, write_audio_manifest, load_audio_manifest,
                  density_report, wjd_chord_to_mireval)

__all__ = ["Item","Split","LeakageError","source_disjoint_split","score_notes",
           "score_chords","score_tuning","aggregate","compare","run_notes",
           "run_chords","stamp_report","PUBLISHED_BASELINES","SUITES","Solo","WJDError",
           "wjd_connect","list_solos","solo_notes","solo_chords",
           "solo_tuning_reference","wjd_items","make_loader",
           "write_audio_manifest","load_audio_manifest","density_report",
           "wjd_chord_to_mireval"]
