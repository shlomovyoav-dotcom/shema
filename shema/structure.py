"""Section segmentation: agglomerative clustering on beat-synced chroma+MFCC."""

from __future__ import annotations

import string

import numpy as np


def segment(
    chroma_sync: np.ndarray,
    mfcc_sync: np.ndarray,
    boundary_times: np.ndarray,
    duration: float,
) -> list[dict]:
    """Returns [{label, start, end}] sections. Labels group similar sections (A/B/C...).

    boundary_times: interval edges (n_intervals + 1 entries).
    """
    import librosa

    n = chroma_sync.shape[1]
    if n < 8 or len(boundary_times) < 8:
        return [{"label": "A", "start": 0.0, "end": round(duration, 2)}]

    feats = np.vstack([
        librosa.util.normalize(chroma_sync, axis=0),
        librosa.util.normalize(mfcc_sync, axis=0),
    ])

    # ~1 boundary per 8 seconds, capped, so short clips stay coarse.
    k = int(np.clip(duration // 8, 2, 10))
    bounds = librosa.segment.agglomerative(feats, min(k, n - 1))
    bound_times = [float(boundary_times[b]) for b in bounds if b < len(boundary_times)]
    if not bound_times or bound_times[0] > 0.5:
        bound_times = [0.0, *bound_times]
    bound_times.append(duration)

    # Merge segments shorter than 4s into the previous one.
    merged = [bound_times[0]]
    for t in bound_times[1:]:
        if t - merged[-1] >= 4.0 or t == bound_times[-1]:
            merged.append(t)
    if len(merged) < 2:
        merged = [0.0, duration]

    # Label sections by similarity of their mean feature vectors.
    seg_means = []
    for a, b in zip(merged[:-1], merged[1:]):
        ia = min(int(np.searchsorted(boundary_times, a)), n - 1)
        ib = max(ia + 1, int(np.searchsorted(boundary_times, b)))
        seg_means.append(feats[:, ia:min(ib, n)].mean(axis=1))
    labels = _cluster_labels(np.array(seg_means))

    return [
        {"label": labels[i], "start": round(a, 2), "end": round(b, 2)}
        for i, (a, b) in enumerate(zip(merged[:-1], merged[1:]))
    ]


def _cluster_labels(means: np.ndarray, threshold: float = 0.35) -> list[str]:
    import scipy.cluster.hierarchy as hierarchy
    from scipy.spatial.distance import pdist

    if len(means) == 1:
        return ["A"]
    dists = pdist(means, metric="cosine")
    linkage = hierarchy.linkage(dists, method="average")
    clusters = hierarchy.fcluster(linkage, t=threshold, criterion="distance")
    letter_of: dict[int, str] = {}
    labels = []
    for c in clusters:
        if c not in letter_of:
            letter_of[c] = string.ascii_uppercase[len(letter_of) % 26]
        labels.append(letter_of[c])
    return labels
