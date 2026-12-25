"""Clean colour references from the Prokudin-Gorskii composites. No colorizer output is used here.

A composite is three separate exposures (R, G, B plates). We (1) register R and B to G again,
(2) cut the coloured margins, and (3) reject photos by limits fixed in config.json before any result.
"""
import cv2
import numpy as np


def _grad(x):
    x = cv2.GaussianBlur(x.astype(np.float32), (0, 0), 1.0)
    g = np.hypot(cv2.Sobel(x, cv2.CV_32F, 1, 0), cv2.Sobel(x, cv2.CV_32F, 0, 1))
    return g / (g.mean() + 1e-6)


def _tiles(ref, mov, grid, frac=0.10):
    """Local offsets (phase correlation of edge maps) on overlapping tiles -> centres, moved centres, quality."""
    h, w = ref.shape
    n = int(min(h, w) * (1 - 2 * frac) / (grid / 2 + 0.5)) // 2 * 2
    win = cv2.createHanningWindow((n, n), cv2.CV_32F)
    P, Q = [], []
    for y in np.linspace(frac * h, (1 - frac) * h - n, grid).astype(int):
        for x in np.linspace(frac * w, (1 - frac) * w - n, grid).astype(int):
            a, b = ref[y:y + n, x:x + n], mov[y:y + n, x:x + n]
            (dx, dy), q = cv2.phaseCorrelate(a, b, win)
            if q > 0.05 and np.hypot(dx, dy) < n / 4:
                c = (x + n / 2, y + n / 2)
                P.append(c); Q.append((c[0] + dx, c[1] + dy))
    return np.float32(P).reshape(-1, 2), np.float32(Q).reshape(-1, 2)


def _score(ref, mov):
    """Mean edge correlation of 4x4 tiles, margins left out: higher is better aligned. Judges every step."""
    h, w = ref.shape
    r = []
    for i in range(4):
        for j in range(4):
            z = np.s_[int(h * (.1 + .2 * i)):int(h * (.3 + .2 * i)), int(w * (.1 + .2 * j)):int(w * (.3 + .2 * j))]
            a, b = ref[z] - ref[z].mean(), mov[z] - mov[z].mean()
            r.append(float((a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-6)))
    return float(np.mean(r))


def register(rgb, max_shift=0.05):
    """Move R and B onto G. Starts from the scan as it is; a correction is kept only if the edges agree better after it.
    -> image, common area, worst corner shift in px (0 = left as it was)"""
    h, w = rgb.shape[:2]
    out, ok, worst = rgb.copy(), np.ones((h, w), np.uint8), 0.0
    G = _grad(rgb[..., 1])
    cor = np.array([[0, 0, 1], [w, 0, 1], [0, h, 1], [w, h, 1]], np.float32)
    f = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    for c in (0, 2):
        M, cur = np.eye(2, 3), rgb[..., c]
        best = _score(G, _grad(cur))
        for grid in (3, 5, 7, 7):
            P, Q = _tiles(G, _grad(cur), grid)
            if len(P) < 5:
                continue
            A, inl = cv2.estimateAffinePartial2D(P, Q, method=cv2.RANSAC, ransacReprojThreshold=2.0)
            if A is None or inl.sum() < max(4, 0.4 * len(P)):
                continue
            N = M @ np.vstack([A, [0, 0, 1]])  # output -> source
            if np.linalg.norm(cor @ N.T - cor[:, :2], axis=1).max() > max_shift * max(h, w):
                continue
            new = cv2.warpAffine(rgb[..., c], N, (w, h), flags=f)
            s = _score(G, _grad(new))
            if s > best + 0.002:
                M, cur, best = N, new, s
        d = float(np.linalg.norm(cor @ M.T - cor[:, :2], axis=1).max())
        if d > 0:
            worst = max(worst, d)
            out[..., c] = cur
            ok &= cv2.warpAffine(np.ones((h, w), np.uint8), M, (w, h), flags=cv2.INTER_NEAREST | cv2.WARP_INVERSE_MAP)
    return out, ok, worst


def margin(rgb, reach=0.16, jump=0.07, share=0.6):
    """Rows to cut at the top: the innermost straight colour edge that spans the width, within `reach` of the border."""
    h, w = rgb.shape[:2]
    n = 24
    x = cv2.resize(rgb, (n, h), interpolation=cv2.INTER_AREA)
    c = np.stack([x[..., 0] - x[..., 1], x[..., 2] - x[..., 1]], -1)
    k, cut = max(3, h // 150), 0
    S = np.concatenate([np.zeros((1, n, 2)), np.cumsum(c, 0)])
    for i in range(1, int(reach * h)):
        a, b = max(0, i - k), i + 1  # one row of slack for a soft edge
        d = np.linalg.norm((S[i] - S[a]) / (i - a) - (S[b + k] - S[b]) / k, axis=-1)
        if (d > jump).mean() >= share:
            cut = i + 2
    return cut


def trim(rgb, ok, base=0.05):
    h, w = rgb.shape[:2]
    a, b = int(base * h), int(base * w)
    rgb, ok = rgb[a:h - a, b:w - b], ok[a:h - a, b:w - b]
    t, bo = margin(rgb), margin(rgb[::-1])
    R = rgb.transpose(1, 0, 2)
    l, r = margin(R), margin(R[::-1])
    H, W = rgb.shape[:2]
    rgb, ok = rgb[t:H - bo, l:W - r], ok[t:H - bo, l:W - r]
    while ok.size and ok.min() == 0:  # drop the side with the largest share of missing pixels
        s = [ok[0].mean(), ok[-1].mean(), ok[:, 0].mean(), ok[:, -1].mean()]
        i = int(np.argmin(s))
        if s[i] == 1:
            break
        z = [np.s_[1:], np.s_[:-1], np.s_[:, 1:], np.s_[:, :-1]][i]
        rgb, ok = rgb[z], ok[z]
    return rgb, rgb.shape[0] * rgb.shape[1] / (h * w)


def misfit(sq):
    """Remaining channel offset in pixels of the 512 square: median over 3x3 tiles, worse of R-G and B-G."""
    n = sq.shape[0] // 3
    win = cv2.createHanningWindow((n, n), cv2.CV_32F)
    res = []
    for c in (0, 2):
        d = []
        for i in range(3):
            for j in range(3):
                z = np.s_[i * n:(i + 1) * n, j * n:(j + 1) * n]
                (dx, dy), q = cv2.phaseCorrelate(_grad(sq[..., 1][z]), _grad(sq[..., c][z]), win)
                if q > 0.05:
                    d.append(np.hypot(dx, dy))
        res.append(np.median(d) if len(d) >= 3 else np.nan)
    return float(np.nanmax(res)) if np.isfinite(res).any() else float("nan")
