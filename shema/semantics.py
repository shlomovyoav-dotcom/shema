"""Neural semantic hearing: CLAP zero-shot tagging (perception v2).

CLAP (Contrastive Language-Audio Pretraining) embeds audio and text in one
space, so Shema can score *any* description against what it hears — genre,
mood, instrumentation, production aesthetic, or a free-form prompt like
"late-night driving music". CPU-friendly (seconds per track window).

Checkpoint note: ``laion/clap-htsat-unfused``. The music-tuned
``larger_clap_music`` variant produces degenerate audio embeddings under
transformers 5 (verified: unrelated audio pairs at cosine 0.93, all text
similarities ~0.001), while htsat-unfused ranks correctly with sane
magnitudes (piano chords 0.32 top-1 on a piano-chord track).

This is the layer that turns DSP evidence into perception: the cue vector says
"bright, dense, quantized"; CLAP says "this scores 0.71 against UK garage".
Claude then reasons over both.
"""

from __future__ import annotations

import numpy as np

_MODEL_ID = "laion/clap-htsat-unfused"
_SR = 48000  # CLAP's expected sample rate
_model = None
_processor = None

VOCABULARIES: dict[str, list[str]] = {
    "genre": [
        "jazz", "bebop", "swing jazz", "fusion jazz", "blues", "soul", "funk",
        "hip hop", "boom bap hip hop", "trap", "r&b", "pop", "rock",
        "indie rock", "punk rock", "heavy metal", "folk", "country",
        "singer-songwriter", "classical orchestral music", "solo piano music",
        "electronic dance music", "house music", "techno", "drum and bass",
        "ambient electronic", "reggae", "afrobeat", "latin music", "flamenco",
        "middle eastern music", "north african gnawa music", "indian classical music",
        "klezmer", "gospel", "film score",
    ],
    "mood": [
        "happy and uplifting", "sad and melancholic", "calm and peaceful",
        "tense and anxious", "dark and ominous", "romantic and tender",
        "energetic and exciting", "dreamy and floating", "nostalgic",
        "aggressive and angry", "triumphant and heroic", "playful and quirky",
        "mysterious", "spiritual and meditative", "groovy and danceable",
        "epic and cinematic", "intimate and fragile", "bittersweet",
    ],
    "instrumentation": [
        "acoustic piano", "electric piano", "acoustic guitar", "electric guitar",
        "distorted electric guitar", "upright bass", "electric bass guitar",
        "synthesizer", "drum machine", "acoustic drum kit", "saxophone",
        "trumpet", "violin", "cello", "string section", "flute", "clarinet",
        "male singing voice", "female singing voice", "choir", "rapping voice",
        "hand percussion", "oud", "accordion", "organ", "harmonica",
    ],
    "production": [
        "lo-fi production with tape hiss", "polished modern studio production",
        "live concert recording", "vintage analog recording",
        "heavily compressed loud master", "spacious reverb-heavy mix",
        "dry intimate close-miked recording", "distorted saturated sound",
        "clean minimal arrangement", "dense wall of sound arrangement",
    ],
}


def _as_tensor(out):
    """transformers <5 returns a tensor; >=5 returns an output object."""
    return out if not hasattr(out, "pooler_output") else out.pooler_output


def clap_available() -> bool:
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401

        return True
    except ImportError:
        return False


def _load():
    global _model, _processor
    if _model is None:
        import contextlib
        import sys

        from transformers import ClapModel, ClapProcessor

        # HF may print progress to stdout — protect the MCP JSON-RPC channel.
        with contextlib.redirect_stdout(sys.stderr):
            _model = ClapModel.from_pretrained(_MODEL_ID)
            _model.eval()
            _processor = ClapProcessor.from_pretrained(_MODEL_ID)
    return _model, _processor


def _audio_embedding(y: np.ndarray, sr: int, window_sec: float = 10.0) -> np.ndarray:
    """Mean CLAP audio embedding over windows spread across the track."""
    import librosa
    import torch

    model, processor = _load()
    if sr != _SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=_SR)
    win = int(window_sec * _SR)
    if len(y) <= win:
        chunks = [y]
    else:
        # Up to 6 windows spread evenly — hears intro, middle and end.
        starts = np.linspace(0, len(y) - win, min(6, max(2, len(y) // win))).astype(int)
        chunks = [y[s : s + win] for s in starts]

    embeds = []
    with torch.no_grad():
        for chunk in chunks:
            inputs = processor(audio=chunk, sampling_rate=_SR, return_tensors="pt")
            emb = _as_tensor(model.get_audio_features(**inputs))
            embeds.append(emb[0])
    stacked = torch.stack(embeds).mean(dim=0)
    return (stacked / stacked.norm()).numpy()


_TEXT_CACHE: dict[tuple, np.ndarray] = {}


def _text_embeddings(labels: list[str], prompt: str = "this is a recording of {} music") -> np.ndarray:
    import torch

    key = (prompt, tuple(labels))
    cached = _TEXT_CACHE.get(key)
    if cached is not None:
        return cached

    model, processor = _load()
    texts = [prompt.format(lab) if "{}" in prompt else f"{prompt} {lab}" for lab in labels]
    with torch.no_grad():
        inputs = processor(text=texts, return_tensors="pt", padding=True)
        emb = _as_tensor(model.get_text_features(**inputs))
        emb = emb / emb.norm(dim=-1, keepdim=True)
    _TEXT_CACHE[key] = emb.numpy()
    return _TEXT_CACHE[key]


_PROMPTS = {
    "genre": "this is a {} track",
    "mood": "this music feels {}",
    "instrumentation": "this recording features {}",
    "production": "this recording has {}",
}


def hear(
    source: str,
    labels: list[str] | None = None,
    vocabularies: list[str] | None = None,
    start: float = 0.0,
    duration: float | None = 120.0,
    top_k: int = 5,
) -> dict:
    """Zero-shot semantic hearing. Returns ranked tags with scores per
    vocabulary, plus scores for any custom labels supplied."""
    from . import audio_io

    if not clap_available():
        raise RuntimeError(
            "CLAP is not installed. Install the deep tier (run install-deep.sh "
            "in Shema's plugin folder) to enable neural semantic hearing."
        )

    y, sr, meta = audio_io.load_audio(source, start=start, duration=duration)
    audio_emb = _audio_embedding(y, sr)

    result: dict = {"source": meta, "model": _MODEL_ID, "tags": {}}
    for vocab in vocabularies or list(VOCABULARIES):
        terms = VOCABULARIES.get(vocab)
        if not terms:
            continue
        text_emb = _text_embeddings(terms, _PROMPTS.get(vocab, "this is {}"))
        sims = text_emb @ audio_emb
        # Softmax within the vocabulary -> relative confidence.
        exp = np.exp((sims - sims.max()) * 12.0)
        probs = exp / exp.sum()
        order = np.argsort(-sims)[:top_k]
        result["tags"][vocab] = [
            {
                "label": terms[i],
                "similarity": round(float(sims[i]), 4),
                "confidence": round(float(probs[i]), 3),
            }
            for i in order
        ]

    if labels:
        text_emb = _text_embeddings(labels, "{}")
        sims = text_emb @ audio_emb
        result["custom"] = sorted(
            (
                {"label": lab, "similarity": round(float(s), 4)}
                for lab, s in zip(labels, sims)
            ),
            key=lambda d: -d["similarity"],
        )

    result["hint"] = (
        "Similarities are cosine scores in CLAP space; compare relatively, "
        "not absolutely. Cross-check against the DSP cues from listen() "
        "before asserting genre/mood."
    )
    return result


def top_tags(y: np.ndarray, sr: int, top_k: int = 3) -> dict | None:
    """Lightweight in-pipeline tagging for listen(); None if CLAP missing."""
    if not clap_available():
        return None
    try:
        audio_emb = _audio_embedding(y, sr)
    except Exception:  # noqa: BLE001 - semantic layer must never break listen()
        return None
    out = {}
    for vocab in ("genre", "mood", "instrumentation"):
        terms = VOCABULARIES[vocab]
        text_emb = _text_embeddings(terms, _PROMPTS[vocab])
        sims = text_emb @ audio_emb
        order = np.argsort(-sims)[:top_k]
        out[vocab] = [
            {"label": terms[i], "similarity": round(float(sims[i]), 4)} for i in order
        ]
    return out
