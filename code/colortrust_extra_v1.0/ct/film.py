"""Old-film input conditions: film colour response and ageing.

Film response follows Luo et al. 2021 (doi 10.1145/3478513.3480485), Sec. 4, and
Maheshwari et al. 2026 (arXiv 2608.10798), Eqs. 1-2, on sRGB-coded values:
  panchromatic 0.299 R + 0.587 G + 0.114 B, orthochromatic (G + B)/2, blue-sensitive B.
Ageing levels are our own simulation settings, fixed here before any result was seen.
"""
import cv2
import numpy as np

from .common import seed_of

AGE = {  # contrast, black lift, grain sigma, blur sigma (px at 512), scratches, dust specks
    1: dict(contrast=0.85, lift=0.06, grain=0.03, blur=0.7, scratch=3, dust=15),
    2: dict(contrast=0.65, lift=0.15, grain=0.06, blur=1.3, scratch=8, dust=40),
    3: dict(contrast=0.45, lift=0.25, grain=0.10, blur=2.2, scratch=16, dust=90),
}
PARTS = ("blur", "fade", "grain", "scratch")
FILMS = ("pan", "ortho", "blue")
# name -> (film, ageing level, parts). Levels are those of the pilots; every part is now also tested alone at all three levels,
# because in both pilots the combined level 3 did less harm than level 2.
SPEC = {f: (f, 0, ()) for f in FILMS}
SPEC.update({f"{e}{l}": ("pan", l, (e,)) for e in PARTS for l in (1, 2, 3)})
SPEC.update({f"age{l}": ("pan", l, PARTS) for l in (1, 2, 3)})
SPEC["blue_age2"] = ("blue", 2, PARTS)
AGED = tuple(k for k in SPEC if k not in FILMS)


def film(rgb, kind):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    if kind == "pan":
        return 0.299 * r + 0.587 * g + 0.114 * b
    if kind == "ortho":
        return 0.5 * (g + b)
    if kind == "blue":
        return b.copy()
    raise ValueError(kind)


def age(gray, level, parts, seed):
    if not level or not parts:
        return gray
    a, rng, (h, w) = AGE[level], np.random.default_rng(seed), gray.shape
    x = gray.astype(np.float32)
    if "blur" in parts:
        x = cv2.GaussianBlur(x, (0, 0), a["blur"])
    if "fade" in parts:
        x = a["lift"] + a["contrast"] * x
    if "grain" in parts:
        n = cv2.GaussianBlur(rng.standard_normal((h, w)).astype(np.float32), (0, 0), 0.8)
        n /= n.std()
        x = x + a["grain"] * n * (0.4 + 1.2 * np.sqrt(np.clip(x * (1 - x), 0, None)))
    if "scratch" in parts:
        m = np.zeros((h, w), np.float32)
        for _ in range(a["scratch"]):
            x0, y0 = rng.uniform(0, w), rng.uniform(-0.2 * h, 0.8 * h)
            L, dx = rng.uniform(0.2, 1.0) * h, rng.normal(0, 0.06) * h
            t = np.linspace(0, 1, 12)
            pts = np.stack([x0 + dx * t + np.cumsum(rng.normal(0, 0.8, 12)), y0 + L * t], 1)
            cv2.polylines(m, [np.round(pts * 8).astype(np.int32)], False, float(rng.uniform(0.4, 1.0)) * rng.choice([1, 1, -1]),
                          int(rng.integers(1, 3)), cv2.LINE_AA, 3)
        for _ in range(a["dust"]):
            c = (int(rng.integers(0, w)), int(rng.integers(0, h)))
            cv2.circle(m, c, int(rng.integers(1, 4)), float(rng.choice([-1, 1]) * rng.uniform(0.4, 1.0)), -1, cv2.LINE_AA)
        x = np.where(m >= 0, x + m * (0.95 - x), x + m * (x - 0.03))
    return np.clip(x, 0, 1)


def make_input(rgb, cond, photo_id):
    kind, level, parts = SPEC[cond]
    # same seed for every film type, so film conditions share the same damage pattern
    return np.clip(age(film(rgb, kind), level, parts, seed_of("age", photo_id, level)), 0, 1).astype(np.float32)


def conds(r):
    """Input conditions of one photo."""
    return FILMS + AGED if r.get("aged") else FILMS
