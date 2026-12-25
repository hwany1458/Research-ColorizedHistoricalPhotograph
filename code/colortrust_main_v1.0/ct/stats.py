"""Confidence masks: calibration, risk and trusted area.

For photo i and threshold k:  T[i,k] = trusted share of the photo,  W[i,k] = share that is trusted but wrong.
Risk R(k) = E[W_k] / E[T_k]: among trusted pixels, the share whose colour error exceeds tau.
R(k) <= alpha  <=>  E[W_k - alpha T_k] <= 0, a mean of one bounded number per photo. Thresholds are tested from
strict to loose at level delta and testing stops at the first failure (fixed-sequence Learn-then-Test), with a
one-sided t bound. The promise "R <= alpha with probability about 1 - delta" needs calibration and test photos
drawn alike; the pilot asks what happens when they are not. The t bound is a large-sample approximation.
"""
import numpy as np
from scipy import stats as st


def curves(U, E, V, edges, tau):
    """U, E: N x P uncertainty and error; V: N x P valid mask; edges: K increasing thresholds. -> T, W (N x K)."""
    N, K = len(U), len(edges)
    T, W = np.zeros((N, K)), np.zeros((N, K))
    for i in range(N):
        v = V[i]
        b = np.searchsorted(edges, U[i][v], side="left")  # trusted at k when U <= edges[k]
        n = max(int(v.sum()), 1)
        T[i] = np.cumsum(np.bincount(b, minlength=K + 1)[:K]) / n
        W[i] = np.cumsum(np.bincount(b, weights=(E[i][v] > tau).astype(float), minlength=K + 1)[:K]) / n
    return T, W


def grid(U, V, K):
    """Thresholds from quantiles of the uncertainty values alone (no errors used)."""
    q = np.concatenate([u[v] for u, v in zip(U, V)])
    return np.quantile(q, np.linspace(0.02, 1.0, K))


def calibrate(T, W, alpha, delta, start_area=0.05, weights=None, ratio=None):
    """Index of the loosest accepted threshold, or -1 when none is accepted (trust nothing).

    weights: pooled calibration, each photo's share (heuristic). ratio: estimated density ratio target/calibration per photo;
    then R_target(k) <= alpha  <=>  E_cal[ratio (W - alpha T)] <= 0, tested in the same way (importance-weighted Learn-then-Test)."""
    n = len(T)
    w = np.full(n, 1 / n) if weights is None else weights / weights.sum()
    X = W - alpha * T
    if ratio is not None:
        T, X = T * ratio[:, None], X * ratio[:, None]
    m = w @ X
    neff = 1 / (w ** 2).sum()
    var = (w @ (X - m) ** 2) * neff / max(neff - 1, 1)
    up = m + st.t.ppf(1 - delta, max(neff - 1, 1)) * np.sqrt(var / neff)
    area_ = w @ T / (1.0 if ratio is None else ratio.mean())
    ks = np.flatnonzero(area_ >= start_area)
    best = -1
    for k in ks:
        if up[k] > 0:
            break
        best = k
    return best


def risk(T, W, k):
    if k < 0:
        return 0.0, 0.0
    t = T[:, k].mean()
    return (W[:, k].mean() / t if t > 0 else 0.0), t


def boot(T, W, k, groups, B, rng):
    """95% interval of risk and area, resampling whole groups of photos."""
    if k < 0:
        return (0.0, 0.0), (0.0, 0.0)
    g = np.unique(groups, return_inverse=True)[1]
    G = g.max() + 1
    c, t, w = np.bincount(g, minlength=G), np.bincount(g, T[:, k], G), np.bincount(g, W[:, k], G)
    M = rng.multinomial(G, np.full(G, 1 / G), size=B)
    tt, ww, cc = M @ t, M @ w, M @ c
    r = np.divide(ww, tt, out=np.zeros(B), where=tt > 0)
    return tuple(np.percentile(r, [2.5, 97.5])), tuple(np.percentile(tt / cc, [2.5, 97.5]))


def density_ratio(Fc, Ft, clip=10.0, ridge=1.0):
    """Ratio target/calibration from photo features alone (no colours): ridge logistic regression, clipped, mean 1."""
    from scipy.optimize import minimize
    m, s = np.r_[Fc, Ft].mean(0), np.r_[Fc, Ft].std(0) + 1e-9
    X = np.c_[np.ones(len(Fc) + len(Ft)), (np.r_[Fc, Ft] - m) / s]
    y = np.r_[np.zeros(len(Fc)), np.ones(len(Ft))]
    c = np.where(y == 1, len(y) / (2 * len(Ft)), len(y) / (2 * len(Fc)))  # equal class weight, so the odds are the ratio

    def f(b):
        z = X @ b
        q = 1 / (1 + np.exp(-np.clip(z, -30, 30)))
        return (c * (np.logaddexp(0, z) - y * z)).sum() + ridge * (b[1:] ** 2).sum() / 2, X.T @ (c * (q - y)) + ridge * np.r_[0, b[1:]]
    b = minimize(f, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B").x
    r = np.exp(np.clip(X[:len(Fc)] @ b, -30, np.log(clip)))
    return r / r.mean()


def auroc(score, bad):
    """Chance that a wrong pixel gets a higher uncertainty than a right one (0.5 = no information)."""
    from scipy.stats import rankdata
    n1 = int(bad.sum()); n0 = len(bad) - n1
    if min(n0, n1) < 20:
        return np.nan
    return float((rankdata(score)[bad].sum() - n1 * (n1 + 1) / 2) / (n0 * n1))


class Boot:
    """Resampling of whole groups of photos. ratio(num, den): sum(num) / sum(den) over photos, with a percentile interval."""

    def __init__(self, groups, B, seed):
        self.g = np.unique(np.asarray(groups), return_inverse=True)[1]
        self.G = int(self.g.max()) + 1
        self.M = np.random.default_rng(seed).multinomial(self.G, np.full(self.G, 1 / self.G), size=B).astype(np.float64)

    def ratio(self, num, den=None):
        num = np.asarray(num, float); den = np.ones(len(num)) if den is None else np.asarray(den, float)
        if den.sum() <= 0:
            return [float("nan")] * 3
        a, b = self.M @ np.bincount(self.g, num, self.G), self.M @ np.bincount(self.g, den, self.G)
        r = np.divide(a, b, out=np.full(len(a), np.nan), where=b > 0)
        return [float(num.sum() / den.sum()), *(float(x) for x in np.nanpercentile(r, [2.5, 97.5]))]
