"""Checks and analyses made after the results of the two runs had been seen.

Needs only NumPy, SciPy and the archived result files; no GPU, no photographs.

    python posthoc/posthoc_analysis.py --data DATA --out results/posthoc

DATA holds the unpacked archives:
    main_results/      colortrust_main_results.zip      (curves.npz, summary.json, ...)
    main_maps_prok/    colortrust_main_maps_prok.zip    (test/, cal/)
    extra_results/     colortrust_extra_results.zip     (extra_arrays.npz, ...)
    extra_maps/        colortrust_extra_maps.zip        (fsa_new/, prok_test/, prok_cal/, ...)

Parts
  1  H1-H3 and H5-H9 recomputed from 64 x 64 color maps, independently of the scripts of the runs (which used 128 x 128 maps)
  2  Table 5: correlation and strength of predicted color, and the factor given by Equation (3)
  3  Sensitivity of H5: distance from photographs of the main run; factor chosen on one collection
  4  H4 without the three calibration photographs whose place recurs in the test set
  5  Share of wrong pixels that modern photographs suggest for period photographs, with and without weights
"""
import argparse
import csv
import os
import sys

import numpy as np
from scipy import stats as st

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "code", "colortrust_extra_v1.0"))
from ct.stats import density_ratio  # noqa: E402

TAU = 20
EDGES = np.array([.01, .03, .08, .16, .30])                                   # pixel-wise strength, fixed before the follow-up run
STRENGTH = np.array([.743, .645, .594, .541, .481, .322], np.float32)
SAME_PLACE = ("prokc21260", "prokc21862", "prokc20909")
OUT = []


def say(part, name, value, lo="", hi="", unit="points"):
    OUT.append(dict(part=part, quantity=name, value=value, ci_low=lo, ci_high=hi, unit=unit))
    print(f"{part} | {name}: {value}" + (f" ({lo}, {hi})" if lo != "" else ""), unit)


def boot(num, group, den=None, n=4000, seed=3):
    """Mean (or ratio of means) in percent with a 95% percentile interval over whole groups of photographs."""
    num = np.asarray(num, float); den = np.ones_like(num) if den is None else np.asarray(den, float)
    u, i = np.unique(group, return_inverse=True); a, b = np.bincount(i, num), np.bincount(i, den)
    j = np.random.default_rng(seed).integers(0, len(u), (n, len(u))); q = a[j].sum(1) / b[j].sum(1)
    return [round(100 * float(x), 1) for x in (num.sum() / den.sum(), *np.percentile(q, [2.5, 97.5]))]


def valid(z):
    return np.unpackbits(z["valid"])[:4096].reshape(64, 64).astype(bool)


def center(a):
    return a - np.median(a, 0)


def error(a, r):
    return np.linalg.norm(center(a - r), axis=-1)


def chance(x):
    """The predicted chance of a wrong color is stored as round(-20 ln p)."""
    return np.exp(-x.astype(np.float32) / 20)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    d = lambda *q: os.path.join(a.data, *q)
    Z, A = np.load(d("main_results", "curves.npz")), np.load(d("extra_results", "extra_arrays.npz"))
    wrong = lambda x, r: (error(x, r) > TAU).mean()

    # ---- 1
    def period(role):
        rows = []
        for i in Z[f"ids|prok_{role}"]:
            z, e = np.load(d("main_maps_prok", role, i + ".npz")), np.load(d("extra_maps", f"prok_{role}", i + ".npz"))
            v = valid(z); r = z["ref"][v].astype(np.float32); o = dict(r=r, gray=wrong(0 * r, r))
            for c in ("pan", "blue"):
                m = {k: z[f"{c}_{k}"][v].astype(np.float32) for k in ("ddc", "cic", "sd", "flux") if f"{c}_{k}" in z.files}
                m.update({k: e[q][v].astype(np.float32) for k, q in (("sig", f"{c}|sig"), ("deo", f"deo|{c}"), ("flux", f"flux|{c}")) if q in e.files and k not in m})
                o[c] = m; o[c + "_p"] = chance(z[c + "_p"][v])
            rows.append(o)
        return rows
    T, K = period("test"), period("cal"); gt, gk = Z["group|prok_test"], Z["group|prok_cal"]
    w = lambda D, c, m, s=1: np.array([wrong(s * x[c][m], x["r"]) for x in D]); g0 = lambda D: np.array([x["gray"] for x in D])
    say(1, "H1 DDColor - gray, panchromatic", *boot(w(T, "pan", "ddc") - g0(T), gt))
    say(1, "H2 loss of benefit with blue-sensitive input", *boot(w(T, "blue", "ddc") - w(T, "pan", "ddc"), gt))
    rng = np.random.default_rng(1); cut = np.quantile(np.concatenate([rng.choice(x["blue_p"], 1000) for x in K]), 1 / 3)
    say(1, "H3 DDColor - gray in the most reliable third, blue-sensitive",
        *boot([((x["blue_p"] <= cut) * ((error(x["blue"]["ddc"], x["r"]) > TAU).astype(float) - (error(0 * x["r"], x["r"]) > TAU))).mean() for x in T], gt, [(x["blue_p"] <= cut).mean() for x in T]))
    N, gn = [], A["group|fsa_new"]
    for i in A["ids|fsa_new"]:
        z = np.load(d("extra_maps", "fsa_new", i + ".npz")); v = valid(z); f = lambda k: z[k][v].astype(np.float32)
        N.append(dict(r=f("ref"), gray=wrong(0 * f("ref"), f("ref")), pan_p=chance(z["p|pan|ddc"][v]),
                      **{c: dict(ddc=f(c + "|ddc"), cic=f(c + "|cic"), sig=f(c + "|sig"), deo=f("deo|" + c), flux=f("flux|" + c)) for c in ("pan", "blue")}))
    soft = w(N, "pan", "ddc", .55)
    say(1, "H5 softened DDColor - gray, new FSA/OWI", *boot(soft - g0(N), gn))
    say(1, "H6 softened DDColor - output", *boot(soft - w(N, "pan", "ddc"), gn))
    say(1, "H7 softened FLUX.2 - gray, new FSA/OWI", *boot(w(N, "pan", "flux", .35) - g0(N), gn))
    say(1, "H7 softened FLUX.2 - gray, Prokudin-Gorskii calibration", *boot(w(K, "pan", "flux", .35) - g0(K), gk))
    say(1, "H8 softened DDColor - gray, blue-sensitive, new FSA/OWI", *boot(w(N, "blue", "ddc", .55) - g0(N), gn))
    say(1, "H8 softened FLUX.2 - gray, blue-sensitive, new FSA/OWI", *boot(w(N, "blue", "flux", .35) - g0(N), gn))
    say(1, "H8 softened FLUX.2 - gray, blue-sensitive, Prokudin-Gorskii calibration", *boot(w(K, "blue", "flux", .35) - g0(K), gk))
    say(1, "H9 pixel-wise strength - one factor", *boot(np.array([wrong(STRENGTH[np.digitize(x["pan_p"], EDGES)][:, None] * x["pan"]["ddc"], x["r"]) for x in N]) - soft, gn))

    # ---- 2
    names = dict(ddc="DDColor", cic="Zhang et al. 2016", sig="Zhang et al. 2017", deo="DeOldify", flux="FLUX.2 [klein]", sd="SD 1.5 + ControlNet")
    for label, D, grp, c in (("Prokudin-Gorskii, panchromatic", T, gt, "pan"), ("Prokudin-Gorskii, blue-sensitive", T, gt, "blue"), ("New FSA/OWI, panchromatic", N, gn, "pan")):
        u, ii = np.unique(grp, return_inverse=True); J = np.random.default_rng(1).integers(0, len(u), (4000, len(u)))
        for m in names:
            if m not in D[0][c]:
                continue
            q = []
            for x in D:
                r, y = center(x["r"].astype(float)), center(x[c][m].astype(float))
                q.append([(r * r).sum(1).mean(), (y * y).sum(1).mean(), (r * y).sum(1).mean(), np.linalg.norm(r, axis=1).mean(), np.linalg.norm(y, axis=1).mean()])
            q = np.array(q); b = np.stack([np.bincount(ii, q[:, k]) for k in range(5)], 1)[J].sum(1); t = q.sum(0)
            rho = lambda s: s[..., 2] / np.sqrt(s[..., 0] * s[..., 1]); chroma = lambda s: s[..., 4] / s[..., 3]
            for n, f in (("correlation", rho), ("relative chroma", chroma)):
                say(2, f"{label}, {names[m]}: {n}", *(round(float(z), 2) for z in (f(t), *np.percentile(f(b), [2.5, 97.5]))), unit="")
            say(2, f"{label}, {names[m]}: factor from Equation (3)", round(float(t[2] / t[1]), 2), unit="")

    # ---- 3
    S = A["strengths"]; at = lambda s: int(abs(S - s).argmin()); W = lambda s, c, m: A[f"{s}|{c}|{m}|wrong"][:, 2].astype(float)
    num = lambda x: int("".join(k for k in x[5:] if k.isdigit())[-5:]); used = np.array(sorted(num(x) for x in A["ids|fsa_main"]))
    far = np.array([abs(used - num(x)).min() >= 2 for x in A["ids|fsa_new"]]); x = W("fsa_new", "pan", "ddc")
    say(3, f"H5 on the {far.sum()} photographs at least two numbers from the main run", *boot((x[:, at(.55)] - x[:, 0])[far], gn[far]))
    films = ("pan", "ortho", "blue"); s1 = float(S[np.mean([W("prok_test", c, "ddc").mean(0) for c in films], 0).argmin()])
    say(3, f"H5 with the factor chosen on Prokudin-Gorskii photographs alone ({s1:.2f})", *boot(x[:, at(s1)] - x[:, 0], gn))

    # ---- 4
    def threshold(q, alpha, delta=.1):
        best = -1
        for k in range(q.shape[2]):
            t, e = q[:, 0, k], q[:, 1, k]
            if t.mean() < .05:
                continue
            z = e - alpha * t
            if z.mean() + st.t.ppf(1 - delta, len(z) - 1) * z.std(ddof=1) / len(z) ** .5 > 0:
                break
            best = k
        return best
    keep = ~np.isin(Z["ids|prok_cal"], SAME_PLACE)
    for c, n in (("pan", "panchromatic"), ("ortho", "orthochromatic")):
        cal, te = (Z[f"cur|{s}|{c}|ddc|learned|20"].astype(float) for s in ("prok_cal", "prok_test"))
        for lab, q in (("all 305", cal), (f"{keep.sum()} calibration photographs", cal[keep])):
            k = threshold(q, .09); say(4, f"H4 {n}, {lab}: wrong pixels in the mask", *boot(te[:, 1, k], gt, te[:, 0, k], seed=7), unit="%")
            say(4, f"H4 {n}, {lab}: trusted area", *boot(te[:, 0, k], gt, seed=7), unit="%")

    # ---- 5
    cu = np.concatenate([A["coco_cal|pan|ddc|cur_full"], A["modern|pan|cur"]]); ft = np.concatenate([A["coco_cal|pan|ddc|ft"], A["modern|pan|ft"]]).astype(float)
    iw = density_ratio(ft, A["prok_cal|pan|ddc|ft"].astype(float), 10); t = A["prok_test|pan|ddc|cur_full"]
    for n, v in (("modern photographs", cu[:, 1, -1].mean() / cu[:, 0, -1].mean()), ("modern photographs, weighted", (iw @ cu[:, 1, -1]) / (iw @ cu[:, 0, -1])), ("period photographs (true)", t[:, 1, -1].mean() / t[:, 0, -1].mean())):
        say(5, f"All pixels wrong, panchromatic, {n}", round(100 * float(v), 1), unit="%")

    os.makedirs(a.out, exist_ok=True)
    with open(os.path.join(a.out, "posthoc.csv"), "w", newline="", encoding="utf-8") as f:
        c = csv.DictWriter(f, list(OUT[0])); c.writeheader(); c.writerows(OUT)


if __name__ == "__main__":
    main()
