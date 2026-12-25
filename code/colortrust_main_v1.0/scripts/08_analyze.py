"""The four fixed hypotheses first, then everything that describes the result. Reads finished maps only."""
import csv
import datetime
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ct.common import area, cfg, noise_level, p, photos, save_npz
from ct.film import AGED, FILMS
from ct.stats import Boot, auroc, calibrate, curves, density_ratio, risk

C = cfg(); TAUS, TAU, AL, AC, DE, SA = C["taus"], C["tau"], C["alpha"], C["alpha_cal"], C["delta"], C["min_start_area"]
ROWS = photos(); JT = TAUS.index(TAU)
MODELS = ("ddc", "cic", "sd", "flux"); SIG = ("learned", "chroma", "disagree", "entropy", "diffusion")
# thresholds: fixed lists, chosen without looking at any photo of this study
EDGE = dict(learned=np.geomspace(0.004, 0.97, 60), chroma=np.geomspace(0.5, 90, 60), disagree=np.geomspace(0.5, 90, 60), entropy=np.linspace(0.02, 1, 60), diffusion=np.geomspace(0.5, 90, 60))
runs = p("results", "analysis_runs.json")
hist = json.load(open(runs)) if os.path.exists(runs) else []
hist.append(datetime.datetime.now().astimezone().isoformat(timespec="seconds")); json.dump(hist, open(runs, "w"))

name = lambda r: f"{r['ds']}_{r['role']}"
SETS = {}
for r in ROWS:
    SETS.setdefault(name(r), []).append(r)
BASE, CUR, FT, AUC, GRP, THIRD, SCORE, STRUCT = {}, {}, {}, {}, {}, {}, {}, {}
med = lambda d, v: np.linalg.norm(d - np.median(d[v], 0), axis=-1)


def add(d, k, x):
    d.setdefault(k, []).append(x)


def cur(key, U, e, eg, v, n, edges, t):
    """T: trusted, W: trusted and wrong, G: trusted and wrong if left grey, all as shares of the photo's n valid pixels"""
    u = U[v]; b = np.searchsorted(edges, u, side="left"); K = len(edges)
    f = lambda w: np.cumsum(np.bincount(b, w, K + 1)[:K]) / n
    add(CUR, key, np.stack([f(None), f((e[v] > t).astype(float)), f((eg[v] > t).astype(float))]))


def photo(s, r, c, full):
    q, M, P = _load("prep", r), _load("maps", r), _load("pred", r)
    ref, v = q["ab"].astype(np.float32), q["valid"]; n = int(v.sum()); k = (s, c)
    ab = {m: M[f"{c}|{m}"].astype(np.float32) for m in ("ddc", "cic", "sig")}
    for m in ("sd", "flux"):
        X = _load(m, r)
        if X is not None and c in X:
            ab[m] = X[c].astype(np.float32)
    eg = med(ref, v); er = np.linalg.norm(ref, axis=-1)
    g = area(M[f"{c}|g"].astype(np.float32) / 255, C["size_map"]); br = v & (g >= C["bright"])
    B = {}
    for t in TAUS:
        B[f"grey_{t}"], B[f"grey_raw_{t}"] = (eg[v] > t).mean(), (er[v] > t).mean()
    B["grey_mean"], B["bright_area"], B["grey_dark"], B["grey_bright"] = eg[v].mean(), br.sum() / n, (eg[v & ~br] > TAU).sum() / n, (eg[br] > TAU).sum() / n
    col = v & (eg > TAU); B["coloured"] = col.sum() / n
    dr = ref - np.median(ref[v], 0)
    for m in MODELS:
        if m not in ab:
            continue
        A = ab[m]; e = med(A - ref, v); ew = np.linalg.norm(A - ref, axis=-1)
        for t in TAUS:
            B[f"{m}_{t}"], B[f"{m}_raw_{t}"] = (e[v] > t).mean(), (ew[v] > t).mean()
        da = A - np.median(A[v], 0); ca = np.linalg.norm(da, axis=-1)
        cs = (dr * da).sum(-1) / np.maximum(eg * ca, 1e-6)
        B.update({f"{m}_mean": e[v].mean(), f"{m}_dark": (e[v & ~br] > TAU).sum() / n, f"{m}_bright": (e[br] > TAU).sum() / n, f"{m}_chroma": ca[v].mean(),
                  f"{m}_hue45": (cs[col] > 0.7071).sum() / n, f"{m}_opposite": (cs[col] < 0).sum() / n, f"{m}_right_coloured": (e[col] <= TAU).sum() / n})
        if not full:
            continue
        pr = P[f"{c}|{m}"].astype(np.float32)
        if m == "ddc":
            for j, t in enumerate(TAUS):
                cur((s, c, m, "learned", t), pr[j], e, eg, v, n, EDGE["learned"], t)
            for part, w in (("bright", br), ("dark", v & ~br)):
                cur((s, c, m, "learned", part), pr[JT], e, eg, w, n, EDGE["learned"], TAU)
            U = dict(learned=pr[JT], chroma=np.linalg.norm(A, axis=-1), disagree=np.linalg.norm(A - (ab["cic"] + ab["sig"]) / 2, axis=-1), entropy=M[f"{c}|ent"].astype(np.float32))
            X = _load("sd", r)
            if X is not None and c + "|samples" in X:
                S = X[c + "|samples"].astype(np.float32); z = S - area(A, S.shape[1]); z -= np.median(z, (1, 2), keepdims=True)
                U["diffusion"] = cv2.resize(np.sqrt((z ** 2).sum(-1).mean(0)), A.shape[:2], interpolation=cv2.INTER_LINEAR)
            for q_, x in U.items():
                if q_ != "learned":
                    cur((s, c, m, q_, TAU), x, e, eg, v, n, EDGE[q_], TAU)
                add(AUC, (s, c, q_), auroc(x[v][::5], (e[v] > TAU)[::5]))
            add(FT, k, [g.mean(), g.std(), noise_level(M[f"{c}|g"].astype(np.float32) / 255), U["chroma"].mean(), U["chroma"].std(), U["disagree"].mean(), U["entropy"].mean(), float(pr[JT].mean())])
            if s == "prok_cal":
                add(SCORE, c, np.random.default_rng(len(SCORE.get(c, []))).choice(pr[JT][v], 1000))
            if c in THIRD:
                cur((s, c, m, "third", TAU), pr[JT], e, eg, v, n, [THIRD[c]], TAU)
                cur((s, c, m, "third", "dark"), pr[JT], e, eg, v & ~br, n, [THIRD[c]], TAU)
        else:
            cur((s, c, m, "learned", TAU), pr[JT], e, eg, v, n, EDGE["learned"], TAU)
    X = _load("flux", r)
    if X is not None and c + "|structure" in X:
        add(STRUCT, k, X[c + "|structure"])
    add(BASE, k, B)


_c = {}
def _load(kind, r):
    global _c
    if _c.get("id") != (r["ds"], r["id"]):
        _c = {"id": (r["ds"], r["id"])}
    if kind not in _c:
        f = p(kind, r["ds"], r["id"] + ".npz")
        if os.path.exists(f):
            with np.load(f) as z:
                _c[kind] = {k: z[k] for k in z.files}
        else:
            _c[kind] = None
    return _c[kind]


for s in ("prok_cal", "prok_test", "fsa_a", "fsa_b", "coco_cal", "coco_test"):
    R = SETS[s]
    for r in R:
        for c in FILMS:
            photo(s, r, c, True)
        for c in AGED if r.get("aged") else ():
            photo("aged", r, c, False)
        if r.get("aged"):
            photo("aged", r, "pan", False)
    if s == "prok_cal":  # the most reliable third: cut set from scores of the calibration photos, never from their colours
        THIRD.update({c: float(np.quantile(np.concatenate(SCORE[c]), C["third"])) for c in FILMS})
    GRP[s] = np.array([r["group"] for r in R]); print("read", s, len(R), flush=True)
GRP["aged"] = np.array([r["group"] for r in SETS["coco_test"] if r.get("aged")])
CUR = {k: np.stack(x).astype(np.float64) for k, x in CUR.items()}  # photos x (T, W, G) x thresholds
BASE = {k: {n: np.array([b.get(n, np.nan) for b in x], float) for n in x[0]} for k, x in BASE.items()}
FT = {k: np.array(x) for k, x in FT.items()}
BT = {s: Boot(g, C["bootstrap"], C["seed"]) for s, g in GRP.items()}
for k in [k for k in CUR if k[0] == "fsa_a"]:
    CUR[("fsa",) + k[1:]] = np.concatenate([CUR[k], CUR[("fsa_b",) + k[1:]]])
for k in [k for k in BASE if k[0] == "fsa_a"]:
    b = BASE["fsa_b", k[1]]; BASE["fsa", k[1]] = {n: np.concatenate([x, b.get(n, np.full(len(GRP["fsa_b"]), np.nan))]) for n, x in BASE[k].items()}
GRP["fsa"] = np.concatenate([GRP["fsa_a"], GRP["fsa_b"]]); BT["fsa"] = Boot(GRP["fsa"], C["bootstrap"], C["seed"])
TS = "prok_test"


# --- 1. the fixed hypotheses
def diff(s, c, m="ddc", t=TAU, raw=False):
    b, z = BASE[s, c], "raw_" if raw else ""
    return b[f"{m}_{z}{t}"] - b[f"grey_{z}{t}"]


def at(key, k):
    """share trusted, wrong colorized, wrong grey per photo at threshold index k"""
    x = CUR[key]
    return (x[:, 0, k], x[:, 1, k], x[:, 2, k]) if k >= 0 else (np.zeros(len(x)),) * 3


def judged(s, key, k):
    T, W, G = at(key, k); B = BT[s]
    return dict(area=B.ratio(T), wrong=B.ratio(W, T), grey=B.ratio(G, T), diff=B.ratio(W - G, T), threshold=int(k))


def limit(c, al, s="prok_cal", sig="learned", t=TAU, idx=None):
    x = CUR[s, c, "ddc", sig, t]; x = x if idx is None else x[idx]
    return calibrate(x[:, 0], x[:, 1], al, DE, SA)


H = {}
H["H1"] = dict(value=BT[TS].ratio(diff(TS, "pan"))); H["H1"]["passed"] = H["H1"]["value"][2] < 0
H["H2"] = dict(value=BT[TS].ratio(diff(TS, "blue") - diff(TS, "pan"))); H["H2"]["passed"] = H["H2"]["value"][1] > 0
j3 = judged(TS, (TS, "blue", "ddc", "third", TAU), 0); H["H3"] = dict(**j3, value=j3["diff"], passed=j3["diff"][2] < 0)
j4 = {c: judged(TS, (TS, c, "ddc", "learned", TAU), limit(c, AC)) for c in ("pan", "ortho")}
H["H4"] = dict(**j4, passed=all(x["area"][0] >= C["min_area"] and x["wrong"][2] <= AL for x in j4.values()))
ok = True
for h in ("H1", "H2", "H3", "H4"):
    H[h]["passed"] = bool(H[h]["passed"]); H[h]["confirmed"] = bool(ok and H[h]["passed"]); H[h]["status"] = ("confirmed" if H[h]["passed"] else "not confirmed") if ok else "exploratory only"
    ok = ok and H[h]["passed"]

# --- 2. description
T1 = []  # colorized against grey, whole photo
for s in (TS, "fsa", "coco_test"):
    for c in FILMS:
        for m in MODELS:
            if f"{m}_{TAU}" not in BASE[s, c]:
                continue
            i = np.isfinite(BASE[s, c][f"{m}_{TAU}"])  # generative models saw part of the modern photos
            B = BT[s] if i.all() else Boot(GRP[s][i], C["bootstrap"], C["seed"])
            b = {k: x[i] for k, x in BASE[s, c].items()}
            row = dict(set=s, film=c, model=m, n=int(i.sum()))
            for t in TAUS:
                for k, x in ((f"wrong_{t}", b[f"{m}_{t}"]), (f"grey_{t}", b[f"grey_{t}"]), (f"diff_{t}", b[f"{m}_{t}"] - b[f"grey_{t}"])):
                    row[k], row[k + "_lo"], row[k + "_hi"] = B.ratio(x)
            for k, x, d in ((f"diff_raw", b[f"{m}_raw_{TAU}"] - b[f"grey_raw_{TAU}"], None), ("mean_error_diff", b[f"{m}_mean"] - b["grey_mean"], None), ("diff_dark", b[f"{m}_dark"] - b["grey_dark"], 1 - b["bright_area"]),
                            ("diff_bright", b[f"{m}_bright"] - b["grey_bright"], b["bright_area"]), ("hue45", b[f"{m}_hue45"], b["coloured"]), ("opposite", b[f"{m}_opposite"], b["coloured"])):
                row[k], row[k + "_lo"], row[k + "_hi"] = B.ratio(x, d)
            row["predicted_chroma"] = float(b[f"{m}_chroma"].mean()); T1.append(row)
T2 = []  # the most reliable third
for s in (TS, "fsa", "coco_test"):
    for c in FILMS:
        for part in (TAU, "dark"):
            j = judged(s, (s, c, "ddc", "third", part), 0)
            T2.append(dict(set=s, film=c, part="all" if part == TAU else "without bright pixels", **{f"{k}{z}": j[k][q] for k in ("area", "wrong", "grey", "diff") for q, z in enumerate(("", "_lo", "_hi"))}))
T3 = []  # what the threshold is calibrated on
for c in FILMS:
    key = (TS, c, "ddc", "learned", TAU)
    X = {q: CUR[q, c if q != "clean" else "pan", "ddc", "learned", TAU] for q in ("prok_cal", "coco_cal")}; X["clean"] = CUR["coco_cal", "pan", "ddc", "learned", TAU]
    n1, n2, w = len(X["coco_cal"]), len(X["prok_cal"]), C["pool_weight"]
    for al in (AL, AC):
        K = {"modern, clean": calibrate(X["clean"][:, 0], X["clean"][:, 1], al, DE, SA), "modern, same film": calibrate(X["coco_cal"][:, 0], X["coco_cal"][:, 1], al, DE, SA),
             "modern, same film, weighted": calibrate(X["coco_cal"][:, 0], X["coco_cal"][:, 1], al, DE, SA, ratio=density_ratio(FT["coco_cal", c], FT["prok_cal", c], C["iw_clip"])),
             "period": calibrate(X["prok_cal"][:, 0], X["prok_cal"][:, 1], al, DE, SA),
             "modern + period": calibrate(*(np.concatenate([X["coco_cal"][:, q], X["prok_cal"][:, q]]) for q in (0, 1)), al, DE, SA, weights=np.r_[np.full(n1, (1 - w) / n1), np.full(n2, w / n2)]),
             "other collection (FSA/OWI)": limit(c, al, "fsa_a")}
        for q, k in K.items():
            j = judged(TS, key, k); T3.append(dict(test=TS, film=c, calibrated_on=q, target=al, **{f"{a}{z}": j[a][i] for a in ("area", "wrong", "grey") for i, z in enumerate(("", "_lo", "_hi"))}))
        for q, k, s in (("other collection (Prokudin-Gorskii)", limit(c, al), "fsa"), ("same collection", limit(c, al, "fsa_a"), "fsa_b")):
            j = judged(s, (s, c, "ddc", "learned", TAU), k); T3.append(dict(test=s, film=c, calibrated_on=q, target=al, **{f"{a}{z}": j[a][i] for a in ("area", "wrong", "grey") for i, z in enumerate(("", "_lo", "_hi"))}))
T4, rng = [], np.random.default_rng(C["seed"] + 3)  # how many period photos
by = [np.flatnonzero(GRP["prok_cal"] == g) for g in np.unique(GRP["prok_cal"])]
for c in FILMS:
    x = CUR[TS, c, "ddc", "learned", TAU].mean(0)
    for al in (AL, AC):
        for n in C["size_curve"]:
            if n > len(GRP["prok_cal"]):
                continue
            o = []
            for _ in range(C["size_repeats"]):  # blocks drawn with replacement until n photos
                idx = []
                while len(idx) < n:
                    idx.extend(by[rng.integers(len(by))])
                k = limit(c, al, idx=np.array(idx[:n])); o.append((x[1, k] / x[0, k], x[0, k]) if k >= 0 else (0.0, 0.0))
            o = np.array(o); T4.append(dict(film=c, target=al, photos=n, promise_broken=float((o[:, 0] > AL).mean()), wrong=float(o[:, 0].mean()), area=float(o[:, 1].mean()), empty=float((o[:, 1] == 0).mean())))
T5 = []  # film response and simulated ageing
for s in (TS, "fsa", "coco_test"):
    for c in ("ortho", "blue"):
        T5.append(dict(set=s, comparison=f"{c} - pan", **dict(zip(("diff", "lo", "hi"), BT[s].ratio(BASE[s, c][f"ddc_{TAU}"] - BASE[s, "pan"][f"ddc_{TAU}"])))))
for c in AGED:
    b, b0 = BASE["aged", c], BASE["aged", "pan"]
    T5.append(dict(set="coco_test, aged part", comparison=f"{c} - pan", **dict(zip(("diff", "lo", "hi"), BT["aged"].ratio(b[f"ddc_{TAU}"] - b0[f"ddc_{TAU}"]))), minus_grey=float((b[f"ddc_{TAU}"] - b[f"grey_{TAU}"]).mean()),
                   predicted_chroma=float(b["ddc_chroma"].mean()), predicted_chroma_unaged=float(b0["ddc_chroma"].mean())))
qc = {r["id"]: r for r in csv.DictReader(open(p("results", "quality_prok.csv"), encoding="utf-8"))}
T6 = []  # sensitivity of H1 to H3 on the test photos
ids = [r["id"] for r in SETS[TS]]; Q = {k: np.array([float(qc[i][k]) for i in ids]) for k in ("misfit_px", "cast", "damage")}
sub = {"all": np.ones(len(ids), bool), **{f"{k} below median": Q[k] <= np.median(Q[k]) for k in ("misfit_px", "cast")}, **{f"{k} above median": Q[k] > np.median(Q[k]) for k in ("misfit_px", "cast")}, "no damaged pixel": Q["damage"] == 0}
for n, i in sub.items():
    if i.sum() < 20:
        continue
    B = Boot(GRP[TS][i], C["bootstrap"], C["seed"]); x = CUR[TS, "blue", "ddc", "third", TAU][i, :, 0]
    T6.append(dict(photos=n, n=int(i.sum()), **{f"{h}{z}": v for h, u in (("H1", B.ratio(diff(TS, "pan")[i])), ("H2", B.ratio((diff(TS, "blue") - diff(TS, "pan"))[i])), ("H3", B.ratio(x[:, 1] - x[:, 2], x[:, 0]))) for z, v in zip(("", "_lo", "_hi"), u)}))
REF = None
f = p("results", "reference_error.csv")
if os.path.exists(f):
    R = list(csv.DictReader(open(f, encoding="utf-8")))
    if len(R) >= 20:
        B, g = Boot([r["group"] for r in R], C["bootstrap"], C["seed"]), lambda k: np.array([float(r[k]) for r in R])
        REF = dict(n=len(R), wrong=B.ratio(g("wrong")), mean=B.ratio(g("mean")), **{f"{m}_minus_grey_{q}": B.ratio(g(f"ddc_{m}_{q}") - g(f"grey_{q}")) for m in FILMS for q in ("loc", "own")})
auc = {f"{s}|{c}|{q}": float(np.nanmean(x)) for (s, c, q), x in AUC.items() if np.isfinite(x).any()}
stru = {f"{s}|{c}": [float(z) for z in np.median(np.array(x), 0)] for (s, c), x in STRUCT.items()}

for n, x in (("table1_colorized_vs_grey", T1), ("table2_most_reliable_third", T2), ("table3_calibration", T3), ("table4_number_of_photos", T4), ("table5_film_and_ageing", T5), ("table6_sensitivity", T6)):
    with open(p("results", n + ".csv"), "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, list(dict.fromkeys(k for r in x for k in r))); w.writeheader(); w.writerows(x)
json.dump(dict(hypotheses=H, counts={s: len(g) for s, g in GRP.items()}, groups={s: b.G for s, b in BT.items()}, reference=REF, auroc=auc, third=THIRD, flux_structure=stru, analysis_runs=len(hist), config=C),
          open(p("results", "summary.json"), "w"), indent=1)
save_npz(p("results", "curves.npz"), **{"cur|" + "|".join(map(str, k)): x.astype(np.float32) for k, x in CUR.items() if k[0] != "fsa"}, **{"base|" + "|".join((*k, n)): x.astype(np.float32) for k, b in BASE.items() if k[0] != "fsa" for n, x in b.items()},
         **{"group|" + k: g for k, g in GRP.items() if k != "fsa"}, **{"ids|" + s: np.array([r["id"] for r in R]) for s, R in SETS.items()}, **{"edge|" + k: x for k, x in EDGE.items()})

# --- 3. figures (working versions) and report
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "figure.constrained_layout.use": True})
NM = dict(ddc="DDColor", cic="Zhang 2016", sd="SD 1.5 + ControlNet", flux="FLUX.2 [klein]"); FN = dict(pan="panchromatic", ortho="orthochromatic", blue="blue-sensitive")
SN = {TS: "Prokudin-Gorskii", "fsa": "FSA/OWI", "coco_test": "modern (COCO)"}; COL = dict(ddc="#1F6F9F", cic="#B8862B", sd="#6B8E5A", flux="#C1553B"); MK = dict(ddc="o", cic="s", sd="^", flux="D")
fig, ax = plt.subplots(1, 3, figsize=(9.5, 3.3), sharey=True)
for a_, s in zip(ax, SN):
    for j, m in enumerate(MODELS):
        x = [r for r in T1 if r["set"] == s and r["model"] == m]
        if x:
            y = np.array([[100 * r[k] for k in ("diff_20", "diff_20_lo", "diff_20_hi")] for r in x])
            a_.errorbar(np.arange(len(x)) + 0.17 * (j - 1.5), y[:, 0], yerr=[y[:, 0] - y[:, 1], y[:, 2] - y[:, 0]], fmt=MK[m], ms=5, lw=1.3, color=COL[m], label=NM[m])
    a_.axhline(0, color="#444", lw=0.9); a_.set_xticks(range(3), ["pan", "ortho", "blue"]); a_.set_title(SN[s], loc="left", fontsize=10)
ax[0].set_ylabel("Wrong pixels: colorized minus grey (points)\nbelow zero = colour is closer"); fig.legend(*ax[0].get_legend_handles_labels(), loc="outside lower center", ncol=4, frameon=False)
fig.savefig(p("results", "fig1_colorized_vs_grey.png"), dpi=170); plt.close(fig)
show = [(TS, "pan"), (TS, "ortho"), (TS, "blue"), ("fsa", "pan")]
fig, ax = plt.subplots(1, 4, figsize=(10, 3.1), sharex=True, sharey=True)
for a_, (s, c) in zip(ax, show):
    x = CUR[s, c, "ddc", "learned", TAU]; q = np.flatnonzero(x[:, 0].mean(0) > 0.05)
    for j, cl, ls, lb in ((1, "#1F6F9F", "-", "Colorized (DDColor)"), (2, "#6B6B6B", "--", "Left grey")):
        z = np.array([BT[s].ratio(x[:, j, k], x[:, 0, k]) for k in q]) * 100; t = 100 * x[:, 0].mean(0)[q]
        a_.plot(t, z[:, 0], color=cl, ls=ls, lw=1.8, label=lb); a_.fill_between(t, z[:, 1], z[:, 2], color=cl, alpha=0.18, lw=0)
    a_.axhline(100 * AL, color="#444", lw=0.8, ls=":"); a_.set_title(f"{SN[s]}\n{FN[c]}", loc="left", fontsize=9.5)
ax[0].set_ylabel("Pixels with wrong colour (%)"); ax[0].set_ylim(0); fig.supxlabel("Share of photo kept, most reliable pixels first (%)", fontsize=9); fig.legend(*ax[0].get_legend_handles_labels(), loc="outside upper center", ncol=2, frameon=False)
fig.savefig(p("results", "fig2_reliability_order.png"), dpi=170); plt.close(fig)
fig, ax = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True, sharex=True)
for a_, c in zip(ax, FILMS):
    x = [r for r in T3 if r["film"] == c and r["target"] == AL and r["test"] == TS][::-1]
    for i, r in enumerate(x):
        if r["area"] > 0:
            a_.errorbar(100 * r["wrong"], i, xerr=[[100 * (r["wrong"] - r["wrong_lo"])], [100 * (r["wrong_hi"] - r["wrong"])]], fmt="o", ms=5, color="#1F6F9F")
        a_.text(1.0, i, f"area {100*r['area']:.0f}%" if r["area"] > 0 else "empty mask", transform=a_.get_yaxis_transform(), ha="right", va="bottom", fontsize=7.5, color="#555")
    a_.axvline(100 * AL, color="#444", ls="--", lw=1); a_.set_title(FN[c], loc="left", fontsize=10); a_.set_yticks(range(len(x)), [r["calibrated_on"] for r in x]); a_.set_xlim(0, 32)
fig.supxlabel("Wrong pixels inside the mask on test photos (%), promise 10%", fontsize=9); fig.savefig(p("results", "fig3_calibration.png"), dpi=170); plt.close(fig)


def example(s, c, k=6):
    R = SETS[s][:k]; fig, ax = plt.subplots(len(R), 6, figsize=(10, 1.72 * len(R)), squeeze=False)
    for i, r in enumerate(R):
        q, M, P, X = _load("prep", r), _load("maps", r), _load("pred", r), _load("flux", r)
        g = M[f"{c}|g"].astype(np.float32) / 255; L = cv2.cvtColor(np.repeat(g[..., None], 3, 2), cv2.COLOR_RGB2Lab)[..., :1]
        put = lambda A: np.clip(cv2.cvtColor(np.dstack([L, cv2.resize(A.astype(np.float32), g.shape)]), cv2.COLOR_Lab2RGB), 0, 1)
        ref, v, A = q["ab"].astype(np.float32), q["valid"], M[f"{c}|ddc"].astype(np.float32); e, eg = med(A - ref, v), med(ref, v)
        z = np.full(v.shape + (3,), 0.86); z[v & (e > TAU) & (eg <= TAU)] = (0.80, 0.25, 0.15); z[v & (e <= TAU) & (eg > TAU)] = (0.13, 0.44, 0.62); z[v & (e > TAU) & (eg > TAU)] = (0.45, 0.45, 0.45); z[~v] = 1
        t = v & (P[f"{c}|ddc"][JT] <= THIRD[c]); y = np.full(v.shape + (3,), 0.86); y[t] = (0.35, 0.62, 0.74); y[t & (e > TAU)] = (0.80, 0.25, 0.15)
        for a_, im in zip(ax[i], (g, q["rgb"], put(A), put(X[c]) if X is not None else np.ones((8, 8, 3)), z, y)):
            a_.imshow(im, cmap="gray", vmin=0, vmax=1); a_.axis("off")
    for a_, t in zip(ax[0], ("Input", "Recorded colour", "DDColor", "FLUX.2", "Against grey", "Most reliable third")):
        a_.set_title(t, fontsize=9)
    fig.supxlabel("Against grey: blue = only colorized is right, red = only grey is right, dark grey = both wrong.  Third: blue = right, red = wrong", fontsize=8)
    fig.savefig(p("results", f"examples_{s}_{c}.png"), dpi=110); plt.close(fig)


example(TS, "pan"); example(TS, "blue"); example("fsa_a", "pan")
pc = lambda x, s="": f"{100*x[0]:{s}.1f} ({100*x[1]:{s}.1f} ~ {100*x[2]:{s}.1f})"
g3 = lambda r, k: (r[k], r[k + "_lo"], r[k + "_hi"]); KF = dict(pan="전정색", ortho="정색성", blue="청감성"); KS = {TS: "Prokudin-Gorskii", "fsa": "FSA/OWI", "fsa_b": "FSA/OWI (b)", "coco_test": "요즘 사진"}
ST = {"confirmed": "**확인됨**", "not confirmed": "**확인되지 않음**", "exploratory only": "앞 가설이 실패해 참고로만"}
L = ["# 본 실험 결과 (자동 생성)", "", f"- 분석 실행 횟수: {len(hist)}", "- 사진 수: " + ", ".join(f"{k} {len(g)}" for k, g in GRP.items() if k != "fsa"), f"- 틀린 색: 전체 색조를 맞춘 뒤 색 오차가 Lab {TAU}을 넘는 화소. 괄호는 95% 구간, 단위 %와 %p", "",
     "## 1. 미리 정한 가설 (DDColor, 새 Prokudin-Gorskii 시험 사진)", "", "| 가설 | 값 | 판정 |", "|---|---|---|",
     f"| H1 전정색: 컬러화 − 흑백 < 0 | {pc(H['H1']['value'], '+')} | {ST[H['H1']['status']]} |", f"| H2 청감성의 이득이 전정색보다 작다 (차이 > 0) | {pc(H['H2']['value'], '+')} | {ST[H['H2']['status']]} |",
     f"| H3 청감성, 신뢰 상위 3분의 1: 컬러화 − 흑백 < 0 | {pc(H['H3']['value'], '+')}, 면적 {100*H['H3']['area'][0]:.0f} | {ST[H['H3']['status']]} |",
     "| H4 약속 10%, 면적 20% 이상 | " + "; ".join(f"{KF[c]} {pc(j4[c]['wrong'])}, 면적 {100*j4[c]['area'][0]:.0f}" for c in j4) + f" | {ST[H['H4']['status']]} |",
     "", "## 2. 컬러화와 흑백 (사진 전체)", "", "| 자료 | 필름 | 모델 | 사진 | 컬러화 | 흑백 | 차이 |", "|---|---|---|---|---|---|---|"]
L += [f"| {KS[r['set']]} | {KF[r['film']]} | {NM[r['model']]} | {r['n']} | {100*r['wrong_20']:.1f} | {100*r['grey_20']:.1f} | {pc(g3(r, 'diff_20'), '+')} |" for r in T1]
L += ["", "## 3. 신뢰 상위 3분의 1 (DDColor)", "", "| 자료 | 필름 | 화소 | 면적 | 컬러화 | 흑백 | 차이 |", "|---|---|---|---|---|---|---|"]
L += [f"| {KS[r['set']]} | {KF[r['film']]} | {'전체' if r['part'] == 'all' else '밝은 화소 제외'} | {100*r['area']:.0f} | {pc(g3(r, 'wrong'))} | {pc(g3(r, 'grey'))} | {pc(g3(r, 'diff'), '+')} |" for r in T2]
L += ["", "## 4. 무엇으로 맞춰야 약속이 지켜지는가", "", "| 시험 | 필름 | 맞춘 자료 | 목표 | 틀린 비율 | 면적 |", "|---|---|---|---|---|---|"]
L += [f"| {KS[r['test']]} | {KF[r['film']]} | {r['calibrated_on']} | {100*r['target']:.0f} | " + (f"{pc(g3(r, 'wrong'))} | {100*r['area']:.0f} |" if r["area"] > 0 else "빈 마스크 | 0 |") for r in T3]
L += ["", "## 5. 옛 사진 몇 장이 필요한가", "", "| 필름 | 목표 | 장수 | 약속이 깨진 비율 | 평균 면적 | 빈 마스크 |", "|---|---|---|---|---|---|"]
L += [f"| {KF[r['film']]} | {100*r['target']:.0f} | {r['photos']} | {100*r['promise_broken']:.0f} | {100*r['area']:.0f} | {100*r['empty']:.0f} |" for r in T4]
L += ["", "## 6. 신호의 힘 (AUROC, 새 Prokudin-Gorskii)", "", "| 필름 | " + " | ".join(SIG) + " |", "|---" * 6 + "|"]
L += [f"| {KF[c]} | " + " | ".join(f"{auc[f'{TS}|{c}|{q}']:.2f}" if f"{TS}|{c}|{q}" in auc else "-" for q in SIG) + " |" for c in FILMS]
L += ["", "## 7. 필름 반응과 모의 노화 (DDColor, 전정색 대비)", "", "| 자료 | 비교 | 차이 | 예측 채도 (노화 없음) |", "|---|---|---|---|"]
L += [f"| {r['set']} | {r['comparison']} | {pc((r['diff'], r['lo'], r['hi']), '+')} | " + (f"{r['predicted_chroma']:.1f} ({r['predicted_chroma_unaged']:.1f}) |" if "predicted_chroma" in r else "- |") for r in T5]
L += ["", "## 8. 기준 색 자체의 차이", ""]
L.append("원판 사진이 부족해 계산하지 못했다." if not REF else f"같은 원판 {REF['n']}장으로 우리가 다시 만든 색과 의회도서관 합성본: 색 오차 20을 넘는 화소 {pc(REF['wrong'])}, 평균 오차 {REF['mean'][0]:.1f}. 컬러화 − 흑백 차이(의회도서관 기준 / 다시 만든 기준): "
         + "; ".join(f"{KF[c]} {pc(REF[f'{c}_minus_grey_loc'], '+')} / {pc(REF[f'{c}_minus_grey_own'], '+')}" for c in FILMS))
L += ["", "## 9. 사진을 나눠 본 결과", "", "| 사진 | 수 | H1 | H2 | H3 |", "|---|---|---|---|---|"] + [f"| {r['photos']} | {r['n']} | {pc(g3(r, 'H1'), '+')} | {pc(g3(r, 'H2'), '+')} | {pc(g3(r, 'H3'), '+')} |" for r in T6]
if stru:
    L += ["", "FLUX.2가 원래 모양을 지킨 정도(윤곽 일치도, 밀림 화소): " + ", ".join(f"{k} {v[0]:.2f}, {v[1]:.2f}" for k, v in stru.items())]
open(p("results", "REPORT_KO.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L[:14]))
