"""Numbers of one photo: wrong pixels at every colour strength, trusted and wrong shares at every threshold, and the photo's features."""
import numpy as np

from .common import area, noise_level

S = np.round(np.arange(0, 1.2001, 0.05), 2)
EDGE = np.geomspace(0.004, 0.97, 60)  # as in the main study


def err(a, ref):
    d = a - ref
    return np.linalg.norm(d - np.median(d, 0), axis=-1)


def strength(a, ref, taus, t):
    """a, ref: valid pixels x 2. -> wrong at each tolerance, wrong without tint matching, mean error, repaired and spoiled pixels (all x strengths)"""
    gray = err(np.zeros_like(ref), ref) > t; W, raw, mean, fix, bad = np.zeros((len(taus), len(S)), np.float32), *(np.zeros(len(S), np.float32) for _ in range(4))
    for j, s in enumerate(S):
        e = err(s * a, ref); W[:, j] = [(e > x).mean() for x in taus]; w = e > t
        raw[j], mean[j], fix[j], bad[j] = (np.linalg.norm(s * a - ref, axis=-1) > t).mean(), e.mean(), (gray & ~w).mean(), (~gray & w).mean()
    return dict(wrong=W, raw=raw, mean=mean, fixed=fix, spoiled=bad)


def curves(p, wrong):
    """-> trusted share and trusted-and-wrong share at each threshold"""
    b = np.searchsorted(EDGE, p, side="left"); n = len(p)
    return np.stack([np.cumsum(np.bincount(b, w, 61)[:60]) / n for w in (None, wrong.astype(float))])


def features(g8, ddc, cic, sig, ent, pr):
    """The eight numbers by which photos of two collections are compared (no recorded colour), as in the main study."""
    n = ddc.shape[0]; g = area(g8.astype(np.float32) / 255, n); ch = np.linalg.norm(ddc, axis=-1)
    return np.array([g.mean(), g.std(), noise_level(g8.astype(np.float32) / 255), ch.mean(), ch.std(), np.linalg.norm(ddc - (cic + sig) / 2, axis=-1).mean(), ent.mean(), pr.mean()], np.float64)
