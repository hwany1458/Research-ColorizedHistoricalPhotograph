"""Pick ONE method on the development photos, test it once on new photos, and measure what limits the trust.

Order fixed before any result:
 1. thresholds grid from tuning photos (uncertainty values only)
 2. candidates = input (raw, denoised) x signal x calibration; choice on the 130 Prokudin-Gorskii photos of pilot 1
 3. the chosen candidate is tested once on new Prokudin-Gorskii photos; everything else on new photos is description
"""
import csv
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ct.common import cfg, p
from ct.film import REAL, SIM, TEST, make_input, mixed_name
from ct.stats import auroc, boot, calibrate, curves, density_ratio, grid, risk

C = cfg()
rows = json.load(open(p("prep", "photos.json"), encoding="utf-8"))
MODELS, VARS, TAUS = ("ddc", "cic"), ("raw", "dn"), C["taus"]
TAU, AL, DE, SA, K, B = C["tau"], C["alpha"], C["delta"], C["min_start_area"], C["grid_points"], C["bootstrap"]
SIG = ["chroma", "disagree", "entropy", "learned", "diffusion"]
if not (any(r["role"] == "new" and r["ds"] == "prok" for r in rows) and any(r["role"] == "dev" for r in rows)):
    sys.exit("No usable Prokudin-Gorskii photos: send work/results/quality_prok.csv to Claude.")
PRIME = "new:blue"  # the confirmatory test: new Prokudin-Gorskii photos, blue-sensitive input
sel = lambda ds, role: [r for r in rows if r["ds"] == ds and r["role"] == role]
DONE = {(r["ds"], r["id"]) for r in rows if os.path.exists(p("diff", r["ds"], r["id"] + ".npz"))}


def load(r, cond, var, m):
    """-> signals {name: HxW, or 3xHxW for 'learned'}, errors, valid, reference-only error of a gray picture, features"""
    M, q = _npz("maps", r), _npz("prep", r)
    ref, v = q["ab"].astype(np.float32), q["valid"]
    k = f"{cond}|{var}"
    ab = {n: M[f"{k}|{n}"].astype(np.float32) for n in ("ddc", "cic", "sig")}
    A = ab[m]
    d = A - ref
    S = dict(chroma=np.linalg.norm(A, axis=-1), disagree=np.linalg.norm(A - np.mean([ab[j] for j in ab if j != m], 0), axis=-1),
             entropy=M[f"{k}|ent"].astype(np.float32), learned=_npz("pred", r)[f"{k}|{m}"].astype(np.float32))
    if (r["ds"], r["id"]) in DONE:
        D = _npz("diff", r)
        if cond in D:
            s = D[cond].astype(np.float32)
            a = cv2.resize(A, s.shape[1:3], interpolation=cv2.INTER_AREA)
            z = s - a
            z -= np.median(z, (1, 2), keepdims=True)
            S["diffusion"] = cv2.resize(np.sqrt((z ** 2).sum(-1).mean(0)), A.shape[:2], interpolation=cv2.INTER_LINEAR)
    E = dict(aligned=np.linalg.norm(d - np.median(d[v], 0), axis=-1), raw=np.linalg.norm(d, axis=-1))
    gray = np.linalg.norm(ref - np.median(ref[v], 0), axis=-1)
    g = M[f"{k}|g"].astype(np.float32) / 255
    ft = [g.mean(), g.std(), float(M[f"{k}|noise"]), S["chroma"].mean(), S["chroma"].std(), S["disagree"].mean(), S["entropy"].mean(),
          float(S["learned"][TAUS.index(TAU)].mean())]
    return S, E, v, gray, ft


_c = {}
def _npz(kind, r):
    key = (kind, r["ds"], r["id"])
    if key not in _c:
        for k in [k for k in _c if k[1:] != key[1:]]:
            del _c[k]
        with np.load(p(kind, r["ds"], r["id"] + ".npz")) as z:
            _c[key] = {k: z[k] for k in z.files}
    return _c[key]


at = lambda s, x, t: x[TAUS.index(t)] if s == "learned" else x

# --- 1. grids
edges = {}
tune = sel("coco", "tune")
acc = {}
for r in tune:
    for c in dict.fromkeys(["clean", mixed_name(r, C["seed"])]):
        for var in VARS:
            for m in MODELS:
                S, _, v, _, _ = load(r, c, var, m)
                for s, x in S.items():
                    for t in (TAUS if s == "learned" else [None]):
                        acc.setdefault((var, m, s, t), []).append((at(s, x, t).ravel()[::3], v.ravel()[::3]))
for k, x in acc.items():
    edges[k] = grid([u for u, _ in x], [v for _, v in x], K)
del acc

# --- 2. T and W curves for every set
CUR, GRP, FT, BASE, AUC = {}, {}, {}, {}, {}


def add(key, R, cond_of):
    if not R:
        return
    GRP[key] = np.array([r["group"] for r in R])
    a, b, f, u = {}, {}, {}, {}
    for r in R:
        for var in VARS:
            for m in MODELS:
                S, E, v, gray, ft = load(r, cond_of(r), var, m)
                f.setdefault((var, m), []).append(ft)
                for t in TAUS:
                    for e in E:
                        b.setdefault((var, m, e, t), []).append(float((E[e][v] > t).mean()))
                    b.setdefault(("gray", t), []).append(float((gray[v] > t).mean())) if var == "raw" and m == "ddc" else None
                    for s, x in S.items():
                        T, W = curves([at(s, x, t)], [E["aligned"]], [v], edges[var, m, s, t if s == "learned" else None], t)
                        a.setdefault((var, m, s, t), []).append((T[0], W[0]))
                        if t == TAU:
                            u.setdefault((var, m, s), []).append(auroc(at(s, x, t)[v][::5], (E["aligned"][v] > t)[::5]))
    for k, x in a.items():
        if len(x) == len(R):  # diffusion maps may be missing: use a signal only where every photo has it
            CUR[(key,) + k] = np.array([z for z, _ in x], np.float32), np.array([z for _, z in x], np.float32)
    BASE.update({(key,) + k: np.array(x) for k, x in b.items()})
    FT.update({(key,) + k: np.array(x) for k, x in f.items()})
    AUC.update({(key,) + k: float(np.nanmean(x)) for k, x in u.items() if len(x) == len(R) and np.isfinite(x).any()})
    print("curves", key, len(R), flush=True)


cal = sel("coco", "cal")
add("cal:clean", cal, lambda r: "clean")
add("cal:blue", cal, lambda r: "blue")
add("cal:mix", cal, lambda r: mixed_name(r, C["seed"]))
for c in TEST:
    add(f"coco:{c}", sel("coco", "test"), lambda r, c=c: c)
for name, ds, role in (("dev", "prok", "dev"), ("new", "prok", "new"), ("fsa", "fsa", "new")):
    for c in REAL:
        add(f"{name}:{c}", sel(ds, role), lambda r, c=c: c)
TESTS = [k for k in GRP if not k.startswith("cal")]
film = lambda te: "blue" if te.split(":")[1] in ("blue", "ortho", "blue_age2") else "clean"

# --- 3. calibrations
CALS = ("clean", "mix", "matched", "weighted", "real", "matched+real")
FEW = C["pool_weight"]


def threshold(calname, var, m, s, t, te, al, dev_idx=None):
    """Index of the accepted threshold for test set `te`; None when the inputs for it do not exist.
    'real' uses the colours of development photos (dev_idx: which ones), never those of the test photos."""
    g = lambda key: CUR.get((key, var, m, s, t))
    if calname in ("clean", "mix"):
        x = g(f"cal:{calname}")
        return None if x is None else calibrate(*x, al, DE, SA)
    src = f"cal:{film(te)}"
    x = g(src)
    if calname == "matched":
        return None if x is None else calibrate(*x, al, DE, SA)
    c = te.split(":")[1]
    if calname == "weighted":  # gray inputs of the target collection are used, their colours are not
        tgt = {"dev": f"dev:{c}", "new": f"dev:{c}"}.get(te.split(":")[0], te)
        if x is None or (tgt, var, m) not in FT:
            return None
        return calibrate(*x, al, DE, SA, ratio=density_ratio(FT[src, var, m], FT[tgt, var, m], C["iw_clip"]))
    if te.startswith("coco") or g(f"dev:{c}") is None:
        return None
    T, W = g(f"dev:{c}")
    if dev_idx is not None:
        T, W = T[dev_idx], W[dev_idx]
    if calname == "real":
        return calibrate(T, W, al, DE, SA)
    if x is None:
        return None
    n1, n2 = len(x[0]), len(T)
    return calibrate(np.r_[x[0], T], np.r_[x[1], W], al, DE, SA, weights=np.r_[np.full(n1, (1 - FEW) / n1), np.full(n2, FEW / n2)])


def on_dev(calname, var, m, s, t, al, te="dev:blue"):
    """Risk and area on the development photos; calibrations that use their colours are cross-fitted over plate groups."""
    if (te, var, m, s, t) not in CUR:
        return None
    T, W = CUR[te, var, m, s, t]
    if "real" not in calname:
        k = threshold(calname, var, m, s, t, te, al)
        return None if k is None else risk(T, W, k)
    g = np.unique(GRP[te], return_inverse=True)[1]
    fold = np.random.default_rng(7).permutation(g.max() + 1)[g] % 5
    a, b = np.zeros(len(T)), np.zeros(len(T))
    for f in range(5):
        k = threshold(calname, var, m, s, t, te, al, np.flatnonzero(fold != f))
        if k is None:
            return None
        if k >= 0:
            i = fold == f
            a[i], b[i] = T[i, k], W[i, k]
    return (float(b.sum() / a.sum()) if a.sum() > 0 else 0.0), float(a.mean())


# --- 4. choice on development photos (DDColor, the preset promise)
CAND = []
for var in VARS:
    for s in SIG:
        for cn in CALS[1:]:
            o = on_dev(cn, var, "ddc", s, TAU, AL)
            if o:
                CAND.append(dict(input=var, signal=s, calibration=cn, dev_risk=float(o[0]), dev_area=float(o[1])))
good = [c for c in CAND if c["dev_risk"] <= AL and c["dev_area"] >= SA]
best = max(good, key=lambda c: c["dev_area"]) if good else None

# --- 5. all combinations on all test sets
rng, table = np.random.default_rng(C["seed"]), []
for m in MODELS:
    for var in VARS:
        for s in SIG:
            for t in TAUS:
                for te in TESTS:
                    if (te, var, m, s, t) not in CUR:
                        continue
                    T, W = CUR[te, var, m, s, t]
                    w = W.mean(0) / np.maximum(T.mean(0), 1e-9)
                    ok = T.mean(0) >= C["gate_min_area"]
                    for cn in CALS:
                        if te.startswith("dev"):
                            o = on_dev(cn, var, m, s, t, AL, te); k = None
                        else:
                            k = threshold(cn, var, m, s, t, te, AL)
                            o = None if k is None else risk(T, W, k)
                        if o is None:
                            continue
                        ci = ((np.nan,) * 2,) * 2
                        if m == "ddc" and t == TAU and k is not None:
                            ci = boot(T, W, k, GRP[te], B, rng)
                        table.append(dict(model=m, input=var, signal=s, tau=t, calibration=cn, test=te, n=len(T), risk=float(o[0]), risk_lo=ci[0][0], risk_hi=ci[0][1],
                                          area=float(o[1]), area_lo=ci[1][0], area_hi=ci[1][1], wrong_without_mask=float(BASE[te, var, m, "aligned", t].mean()),
                                          wrong_raw_error=float(BASE[te, var, m, "raw", t].mean()), wrong_gray_picture=float(BASE[te, "gray", t].mean()),
                                          floor_area20=float(w[ok].min()) if ok.any() else np.nan, auroc=AUC.get((te, var, m, s), np.nan) if t == TAU else np.nan))
with open(p("results", "table.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, list(table[0])); w.writeheader(); w.writerows(table)
with open(p("results", "candidates_dev.csv"), "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, list(CAND[0])); w.writeheader(); w.writerows(sorted(CAND, key=lambda c: (c["dev_risk"] > AL, -c["dev_area"])))
row = lambda **q: next((r for r in table if all(r[k] == v for k, v in q.items())), None)


# --- 6. effects of film, ageing and denoising (no mask), paired on the same photos
def paired(a, b):
    (ta, va), (tb, vb) = a, b
    if (ta, va, "ddc", "aligned", TAU) not in BASE or (tb, vb, "ddc", "aligned", TAU) not in BASE:
        return None
    d = BASE[ta, va, "ddc", "aligned", TAU] - BASE[tb, vb, "ddc", "aligned", TAU]
    g = np.unique(GRP[ta], return_inverse=True)[1]; G = g.max() + 1
    M = np.random.default_rng(1).multinomial(G, np.full(G, 1 / G), size=B)
    x = (M @ np.bincount(g, d, G)) / np.maximum(M @ np.bincount(g, minlength=G), 1)
    return dict(diff=float(d.mean()), lo=float(np.percentile(x, 2.5)), hi=float(np.percentile(x, 97.5)), n=len(d))


eff = {}
for c in TEST[1:]:
    eff[f"coco {c} - clean"] = paired((f"coco:{c}", "raw"), ("coco:clean", "raw"))
for s in ("dev", "new", "fsa"):
    for c in ("ortho", "blue"):
        eff[f"{s} {c} - pan"] = paired((f"{s}:{c}", "raw"), (f"{s}:pan", "raw"))
for te in TESTS:
    eff[f"{te} denoised - raw input"] = paired((te, "dn"), (te, "raw"))
eff = {k: v for k, v in eff.items() if v}

# --- 7. verdict
gate = {}
r0 = row(model="ddc", input="raw", signal="chroma", tau=TAU, calibration="clean", test=PRIME)
# an empty mask says nothing about question 1 (passed = None); the verdict then rests on question 2
gate["1_problem_repeats"] = dict(passed=bool(r0["risk_lo"] > AL) if r0["area"] > 0 else None, **{k: r0[k] for k in ("risk", "risk_lo", "risk_hi", "area")}) if r0 else dict(passed=None)
conf = None
if best:
    q = dict(model="ddc", input=best["input"], signal=best["signal"], tau=TAU, calibration=best["calibration"])
    conf = {te: row(test=te, **q) for te in TESTS if te.split(":")[0] in ("new", "fsa")}
    r1 = conf.get(PRIME)
    gate["2_method_confirmed"] = dict(passed=bool(r1 and r1["risk"] <= AL and r1["area"] >= C["gate_min_area"]), choice=best,
                                      result={te: {k: r[k] for k in ("n", "risk", "risk_lo", "risk_hi", "area", "area_lo", "area_hi")} for te, r in conf.items() if r})
else:
    gate["2_method_confirmed"] = dict(passed=False, choice=None, note="no candidate kept the promise on the development photos")
g1, g2 = gate["1_problem_repeats"]["passed"], gate["2_method_confirmed"]["passed"]
gate["decision"] = ("INCOMPLETE" if not r0 else "CHECK: the problem did not repeat on new photos" if g1 is False
                    else "METHOD PAPER: one repair held on new photos" if g2 else "EVALUATION PAPER: no repair held on new photos")
gate["diffusion_used"] = any(k[3] == "diffusion" for k in CUR if k[0] == PRIME)
json.dump(dict(config=C, gate=gate, effects=eff, counts={k: len(v) for k, v in GRP.items()}), open(p("results", "summary.json"), "w"), indent=1)
np.savez_compressed(p("results", "curves.npz"), **{"|".join(map(str, k)) + "|" + n: a.astype(np.float16) for k, x in CUR.items() if k[2] == "ddc" and k[4] == TAU for n, a in zip("TW", x)},
                    **{"group|" + k: g for k, g in GRP.items()}, **{"base|" + "|".join(map(str, k)): x.astype(np.float16) for k, x in BASE.items()},
                    **{"features|" + "|".join(k): x.astype(np.float32) for k, x in FT.items()})

# --- 8. figures and report
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
COL = dict(chroma="#8A8A8A", disagree="#B8862B", entropy="#6B8E5A", learned="#2F6F8F", diffusion="#C1553B")
show = [te for te in ("coco:clean", "coco:blue", PRIME, "fsa:pan") if (te, "raw", "ddc", "chroma", TAU) in CUR]
fig, ax = plt.subplots(2, len(show), figsize=(3 * len(show), 5.6), sharex=True, sharey=True, constrained_layout=True, squeeze=False)
for j, te in enumerate(show):
    for i, var in enumerate(VARS):
        for s in SIG:
            if (te, var, "ddc", s, TAU) in CUR:
                T, W = CUR[te, var, "ddc", s, TAU]; t = T.mean(0); ok = t > 0.02
                ax[i, j].plot(100 * t[ok], 100 * W.mean(0)[ok] / t[ok], color=COL[s], lw=1.6, label=s)
        ax[i, j].axhline(100 * AL, color="#444", ls="--", lw=1)
        ax[i, j].set_title(f"{te}, {'raw' if var == 'raw' else 'denoised'} input", fontsize=9)
for a_ in ax[-1]:
    a_.set_xlabel("Trusted area (% of photo)")
for a_ in ax[:, 0]:
    a_.set_ylabel(f"Wrong colour inside mask (%)\nerror > {TAU} Lab units")
ax[0, 0].set_xlim(0, 100); ax[0, 0].set_ylim(0)
fig.legend(*max((a_.get_legend_handles_labels() for a_ in ax.ravel()), key=lambda z: len(z[0])), loc="outside lower center", ncol=5, frameon=False)
fig.savefig(p("results", "fig1_risk_vs_area.png"), dpi=150); plt.close(fig)

E_ = [(k, v) for k, v in eff.items() if "denoised" not in k]
fig, ax = plt.subplots(figsize=(6.4, 0.27 * len(E_) + 1), constrained_layout=True)
y = np.arange(len(E_))[::-1]
c_ = ["#2F6F8F" if k.startswith("coco") else "#C1553B" for k, _ in E_]
for yi, (k, v), c in zip(y, E_, c_):
    ax.errorbar(100 * v["diff"], yi, xerr=[[100 * (v["diff"] - v["lo"])], [100 * (v["hi"] - v["diff"])]], fmt="o", ms=4.5, lw=1.3, color=c)
ax.axvline(0, color="#444", lw=0.8); ax.set_yticks(y, [k for k, _ in E_]); ax.set_xlabel("Extra wrong colour, percentage points (95% interval)")
fig.savefig(p("results", "fig2_effects.png"), dpi=150); plt.close(fig)


def example(ds, role, cond, n=6):
    R = sel(ds, role)[:n]
    if not R:
        return
    q = best or dict(input="raw", signal="learned", calibration="matched")
    te = {"prok": "new", "fsa": "fsa", "coco": "coco"}[ds] + ":" + cond
    k = {"base": threshold("clean", "raw", "ddc", "chroma", TAU, te, AL), "best": threshold(q["calibration"], q["input"], "ddc", q["signal"], TAU, te, AL)}
    fig, ax = plt.subplots(len(R), 5, figsize=(8.6, 1.78 * len(R)), constrained_layout=True, squeeze=False)
    for i, r in enumerate(R):
        rgb = np.load(p("prep", ds, r["id"] + ".npz"))["rgb"].astype(np.float32) / 255
        im = [make_input(rgb, cond, r["id"], SIM if ds == "coco" else REAL), rgb]
        M = _npz("maps", r)
        L = cv2.cvtColor(np.repeat((cv2.resize(im[0], (256, 256), interpolation=cv2.INTER_AREA))[..., None], 3, 2).astype(np.float32), cv2.COLOR_RGB2Lab)[..., :1]
        im.append(np.clip(cv2.cvtColor(np.dstack([L, cv2.resize(M[f"{cond}|raw|ddc"].astype(np.float32), (256, 256))]), cv2.COLOR_Lab2RGB), 0, 1))
        for kk, var, s in ((k["base"], "raw", "chroma"), (k["best"], q["input"], q["signal"])):
            S, E, v, _, _ = load(r, cond, var, "ddc")
            if s not in S or kk is None or kk < 0:
                tr = np.zeros_like(v)
            else:
                tr = (at(s, S[s], TAU) <= edges[var, "ddc", s, TAU if s == "learned" else None][kk]) & v
            z = np.full(v.shape + (3,), 0.86); z[tr] = (0.35, 0.62, 0.74); z[tr & (E["aligned"] > TAU)] = (0.80, 0.25, 0.15); im.append(z)
        for a_, x in zip(ax[i], im):
            a_.imshow(x, cmap="gray", vmin=0, vmax=1); a_.axis("off")
    for a_, t in zip(ax[0], ("Input", "Period colour" if ds != "coco" else "True colour", "DDColor", "Pilot 1 mask", "Chosen on dev" if best else "Learned signal")):
        a_.set_title(t, fontsize=9)
    fig.supxlabel("blue = trusted and right, red = trusted but wrong, grey = not trusted", fontsize=8)
    fig.savefig(p("results", f"fig3_examples_{ds}_{cond}.png"), dpi=110); plt.close(fig)


example("prok", "new", "blue"); example("fsa", "new", "pan"); example("coco", "test", "blue")

pc = lambda v: "-" if v is None or not np.isfinite(v) else f"{100*v:.1f}%"
KO = {"raw": "원본", "dn": "입자 제거"}
L = ["# 2차 사전 시험 결과 (자동 생성)", "", f"- 판정: **{gate['decision']}**",
     f"- 약속: 신뢰 영역 안에서 색 오차가 {TAU}를 넘는 비율 {pc(AL)} 이하, 신뢰 면적 {pc(C['gate_min_area'])} 이상 (1차와 같음)",
     f"- 사진 수: " + ", ".join(f"{k} {len(v)}" for k, v in GRP.items() if k in ("coco:clean", "dev:blue", "new:blue", "fsa:blue")), "",
     "## 1. 문제가 새 사진에서도 되풀이되는가", ""]
if r0:
    L.append("1차 방식의 마스크가 비어 있어 이 질문에는 답할 수 없다." if r0["area"] == 0 else f"1차 방식(채도 신호, 깨끗한 사진 보정)의 마스크 안에서 틀린 비율 {pc(r0['risk'])} ({pc(r0['risk_lo'])}–{pc(r0['risk_hi'])}), 면적 {pc(r0['area'])}")
L += ["", "## 2. 개발용 사진에서 고른 방법 하나를 새 사진에서 확인", ""]
if best:
    L += [f"고른 방법: 입력 {KO[best['input']]}, 신호 {best['signal']}, 보정 {best['calibration']} (개발용: 틀린 비율 {pc(best['dev_risk'])}, 면적 {pc(best['dev_area'])})", "",
          "| 시험 | 사진 수 | 틀린 비율 (95% 구간) | 신뢰 면적 |", "|---|---|---|---|"]
    L += [f"| {te}{' (확인 시험)' if te == PRIME else ''} | {r['n']} | {pc(r['risk'])} ({pc(r['risk_lo'])}–{pc(r['risk_hi'])}) | {pc(r['area'])} |" for te, r in conf.items() if r]
else:
    L.append("개발용 사진에서 약속을 지킨 방법이 하나도 없었다.")
L += ["", "## 3. 신호의 힘 (틀린 화소를 가려내는 AUROC, 0.5는 정보 없음; DDColor)", "", "| 시험 | 입력 | " + " | ".join(SIG) + " |", "|---|---|" + "---|" * len(SIG)]
for te in TESTS:
    for var in VARS:
        L.append(f"| {te} | {KO[var]} | " + " | ".join(f"{AUC[te, var, 'ddc', s]:.2f}" if (te, var, "ddc", s) in AUC else "-" for s in SIG) + " |")
L += ["", "## 4. 원인별 영향 (마스크 없음, 같은 사진끼리 비교, %p)", "", "| 비교 | 차이 (95% 구간) | 사진 수 |", "|---|---|---|"]
L += [f"| {k} | {100*v['diff']:+.1f} ({100*v['lo']:+.1f} ~ {100*v['hi']:+.1f}) | {v['n']} |" for k, v in eff.items()]
open(p("results", "REPORT_KO.md"), "w", encoding="utf-8").write("\n".join(L) + "\n")
print("\n".join(L))
