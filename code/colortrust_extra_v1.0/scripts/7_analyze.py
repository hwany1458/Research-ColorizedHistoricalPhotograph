"""E1 to E5 first, then the tables that describe the result. Reads finished files only and may be run again."""
import csv
import datetime
import glob
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ct.ctx import C, JT, X, load, main_rows, new_rows
from ct.common import p, save_npz
from ct.film import FILMS, conds
from ct.measure import EDGE, S, curves, err, features, strength

TAU, TAUS = C["tau"], C["taus"]; ED, AD = np.array(X["adaptive_ddc"]["edges"]), np.array(X["adaptive_ddc"]["strength"], np.float32); FIX = X["strength"]
at_ = lambda s: int(np.argmin(np.abs(S - s)))


def one(r):
    """every number that the tables need, for one photo"""
    q, M, P, P2 = load("prep", r), load("maps", r), load("pred", r), load("pred2", r); v = q["valid"]; ref = q["ab"].astype(np.float32)[v]; o = {}
    G = {"flux": load("flux", r), "sd": load("sd", r), "deo": load("deo", r)}
    for c in sorted({k.split("|")[0] for k in M}):
        A = {m: M[f"{c}|{m}"] for m in ("ddc", "cic", "sig")}; A.update({m: Z[c] for m, Z in G.items() if c in Z})
        if c == "pan":
            A.update({"flux:" + k.split("|")[1]: z for k, z in G["flux"].items() if k.startswith("pan|") and k.count("|") == 1 and k != "pan|structure"})
        for m, a in A.items():
            a = a.astype(np.float32); f = strength(a[v], ref, TAUS, TAU); o.update({(c, m, k): x for k, x in f.items()})
            pr = P2.get(f"{c}|{m}", P.get(f"{c}|{m}"))
            if m in ("ddc", "flux") and pr is not None:
                pr = pr[JT].astype(np.float32); o[c, m, "cur_full"] = curves(pr[v], err(a[v], ref) > TAU); o[c, m, "cur_soft"] = curves(pr[v], err(FIX[m] * a[v], ref) > TAU)
                if m == "ddc":
                    e = err(AD[np.digitize(pr[v], ED)][:, None] * a[v], ref); o[c, m, "adaptive"] = np.array([(e > t).mean() for t in TAUS], np.float32); o[c, m, "adaptive_mean"] = np.float32(e.mean())
                    o[c, m, "cur_adaptive"] = curves(pr[v], e > TAU); o[c, m, "ft"] = features(M[f"{c}|g"], *(M[f"{c}|{z}"].astype(np.float32) for z in ("ddc", "cic", "sig", "ent")), pr)
    return o


def kmm_job(a):
    from ct.stats import kmm
    return kmm(*a)


if __name__ == "__main__":
    from ct.stats import Boot, calibrate, calibrate_iw, density_ratio, kmm
    runs = p("results", "analysis_runs.json"); hist = json.load(open(runs)) if os.path.exists(runs) else []
    hist.append(datetime.datetime.now().astimezone().isoformat(timespec="seconds")); json.dump(hist, open(runs, "w"))
    SETS = {}
    for r in main_rows() + new_rows():
        SETS.setdefault({"a": "fsa_main", "b": "fsa_main", "new": "fsa_new"}.get(r["role"], f"{r['ds']}_{r['role']}"), []).append(r)
    D, GRP, IDS = {}, {}, {}
    with ProcessPoolExecutor(max(1, min(8, (os.cpu_count() or 2) - 1))) as ex:
        for s, R in SETS.items():
            O = []
            for i, o in enumerate(ex.map(one, R, chunksize=4)):
                O.append(o)
                if (i + 1) % 50 == 0:
                    print(f"\r  read {s} {i+1}/{len(R)} ", end="", flush=True)
            print(f"\r  read {s} {len(R)}          ", flush=True); GRP[s], IDS[s] = np.array([r["group"] for r in R]), np.array([r["id"] for r in R])
            for k in {k for o in O for k in o}:
                i = np.array([k in o for o in O]); D[(s,) + k] = (i, np.stack([o[k] for o in O if k in o]))
    BT = {}

    def ratio(s, i, num, den=None):
        k = (s, i.tobytes())
        if k not in BT:
            BT[k] = Boot(GRP[s][i], X["bootstrap"], X["seed"])
        return BT[k].ratio(num, den)

    def wrong(s, c, m, x, t=TAU):
        """share of wrong pixels per photo at strength x, or with the adaptive strength"""
        return D[s, c, m, "adaptive"][1][:, TAUS.index(t)] if x == "adaptive" else D[s, c, m, "wrong"][1][:, TAUS.index(t), at_(x)]

    def diff(s, c, m, x, y, t=TAU):
        return ratio(s, D[s, c, m, "wrong"][0], wrong(s, c, m, x, t).astype(float) - wrong(s, c, m, y, t))

    # --- 1. the fixed hypotheses
    N, K = "fsa_new", "prok_cal"
    T = {"E1": [("DDColor 0.55 - gray, new FSA/OWI, pan", diff(N, "pan", "ddc", FIX["ddc"], 0))], "E2": [("DDColor 0.55 - as output, new FSA/OWI, pan", diff(N, "pan", "ddc", FIX["ddc"], 1))],
         "E3": [(f"FLUX.2 0.35 - gray, {s}, pan", diff(s, "pan", "flux", FIX["flux"], 0)) for s in (N, K)],
         "E4": [("DDColor 0.55 - gray, new FSA/OWI, blue", diff(N, "blue", "ddc", FIX["ddc"], 0))] + [(f"FLUX.2 0.35 - gray, {s}, blue", diff(s, "blue", "flux", FIX["flux"], 0)) for s in (N, K)],
         "E5": [("DDColor adaptive - 0.55, new FSA/OWI, pan", diff(N, "pan", "ddc", "adaptive", FIX["ddc"]))]}
    H, ok = {}, True
    for h, z in T.items():
        good = all(v[2] < 0 for _, v in z); H[h] = dict(parts=z, passed=bool(good), status=("confirmed" if good else "not confirmed") if ok else "exploratory only"); ok = ok and good

    # --- 2. strength of every model on every set. The strength of the models without a fixed one is chosen on the photos seen before.
    seen = lambda m, films=FILMS: np.mean([(D["prok_test", c, m, "wrong"][1][:, JT].mean(0) + D["fsa_main", c, m, "wrong"][1][:, JT].mean(0)) / 2 for c in films], 0)
    best = {m: FIX.get(m, float(S[int(seen(m)[:at_(1) + 1].argmin())])) for m in ("ddc", "cic", "sig", "deo", "sd", "flux")}
    T1 = []
    for (s, c, m, k), (i, w) in sorted(D.items(), key=lambda z: tuple(map(str, z[0]))):
        if k != "wrong":
            continue
        x = best[m.split(":")[0]]; row = dict(set=s, condition=c, model=m, n=int(i.sum()), strength=x, gray=float(w[:, JT, 0].mean()), full=float(w[:, JT, at_(1)].mean()), soft=float(w[:, JT, at_(x)].mean()), lowest_at=float(S[w[:, JT].mean(0).argmin()]))
        for nm, a, b in (("full_gray", 1, 0), ("soft_gray", x, 0), ("soft_full", x, 1)):
            for t in TAUS:
                z = "" if t == TAU else f"_tol{t}"; row[nm + z], row[nm + z + "_lo"], row[nm + z + "_hi"] = diff(s, c, m, a, b, t)
        for nm in ("mean", "raw", "fixed", "spoiled"):
            y = D[s, c, m, nm][1]; row.update({f"{nm}_gray": float(y[:, 0].mean()), f"{nm}_full": float(y[:, at_(1)].mean()), f"{nm}_soft": float(y[:, at_(x)].mean())})
        if (s, c, m, "adaptive") in D:
            row["adaptive"] = float(wrong(s, c, m, "adaptive").mean())
            for nm, b in (("adaptive_gray", 0), ("adaptive_soft", x)):
                row[nm], row[nm + "_lo"], row[nm + "_hi"] = diff(s, c, m, "adaptive", b)
        T1.append(row)

    # --- 3. weighted calibration with modern photos (Almeida et al. 2025) and with period photos
    big = [np.load(f) for f in sorted(glob.glob(p("modern", "[0-9]*.npz")))]; T2 = []
    for c in FILMS:
        src = [D["coco_cal", c, "ddc", k][1] for k in ("cur_full", "ft")]
        src = [np.concatenate([a] + [z[f"{c}|{q}"] for z in big]).astype(np.float64) for a, q in zip(src, ("cur", "ft"))]
        for tgt, tst, nm in (("prok_cal", "prok_test", "Prokudin-Gorskii"), ("fsa_main", "fsa_new", "FSA/OWI")):
            Y, i = D[tst, c, "ddc", "cur_full"][1].astype(np.float64), D[tst, c, "ddc", "cur_full"][0]; Ft = D[tgt, c, "ddc", "ft"][1]; per = D[tgt, c, "ddc", "cur_full"][1].astype(np.float64)

            def note(how, n, neff, k):
                a, w = (ratio(tst, i, Y[:, 0, k]), ratio(tst, i, Y[:, 1, k], Y[:, 0, k])) if k >= 0 else ((0.0,) * 3, (float("nan"),) * 3)
                T2.append(dict(test=nm, film=c, calibrated_on=how, n=n, effective_n=round(neff), area=a[0], wrong=w[0], wrong_lo=w[1], wrong_hi=w[2]))
            a = (C["alpha"], C["delta"], C["min_start_area"]); note("period photos, t bound", len(per), len(per), calibrate(per[:, 0], per[:, 1], *a)); note("period photos, betting bound", len(per), len(per), calibrate_iw(per[:, 0], per[:, 1], np.ones(len(per)), *a))
            for n in X["modern_sizes"]:
                n = min(n, len(src[0])); Tm, Wm, Fm = src[0][:n, 0], src[0][:n, 1], src[1][:n]
                for w_, w in (("no weights", np.ones(n)), ("logistic weights, clipped at 10", density_ratio(Fm, Ft, C["iw_clip"])), ("KMM weights", kmm(Fm, Ft))):
                    ne = float(w.sum() ** 2 / (w ** 2).sum()); note(f"modern photos, {w_}, t bound", n, ne, calibrate(Tm, Wm, *a, ratio=w)); note(f"modern photos, {w_}, betting bound", n, ne, calibrate_iw(Tm, Wm, w, *a))
            print(f"  calibration {nm} {c} done", flush=True)
    # --- 4. masks on softened colour: thresholds from the FSA/OWI photos of the main study, tested on the new ones
    T3 = []
    for c in FILMS:
        for how, k in (("as output", "cur_full"), ("strength 0.55", "cur_soft"), ("adaptive", "cur_adaptive")):
            for tgt, tst in (("fsa_main", N), (K, "prok_test")):
                a, (i, b) = D[tgt, c, "ddc", k][1].astype(np.float64), D[tst, c, "ddc", k]; j = calibrate(a[:, 0], a[:, 1], C["alpha"], C["delta"], C["min_start_area"]); b = b.astype(np.float64)
                w = ratio(tst, i, b[:, 1, j], b[:, 0, j]) if j >= 0 else [float("nan")] * 3; T3.append(dict(test=tst, film=c, colour=how, area=float(b[:, 0, j].mean()) if j >= 0 else 0.0, wrong=w[0], wrong_lo=w[1], wrong_hi=w[2]))
    stru = {}
    for s in (N, K):
        Z = [load("flux", r) for r in SETS[s]]
        for k in Z[0]:
            if k.endswith("|structure"):
                stru[f"{s}|{k[:-10]}"] = np.median([z[k] for z in Z], 0).tolist()
    for n, x in (("extra1_strength", T1), ("extra2_weighted_calibration", T2), ("extra3_masks_on_softened", T3)):
        with open(p("results", n + ".csv"), "w", newline="", encoding="utf-8") as h:
            w = csv.DictWriter(h, list(dict.fromkeys(k for r in x for k in r))); w.writeheader(); w.writerows(x)
    json.dump(dict(hypotheses=H, strengths=best, counts={s: len(g) for s, g in GRP.items()}, groups={s: len(set(g)) for s, g in GRP.items()}, modern=int(sum(len(z["ids"]) for z in big)), flux_structure=stru, analysis_runs=len(hist), config=X), open(p("results", "extra_summary.json"), "w"), indent=1)
    save_npz(p("results", "extra_arrays.npz"), strengths=S, edges=EDGE, **{"|".join(k): x.astype(np.float32) for k, (_, x) in D.items()}, **{"has|" + "|".join(k[:3]): i for k, (i, _) in D.items() if k[3] == "wrong"}, **{"group|" + s: g for s, g in GRP.items()}, **{"ids|" + s: g for s, g in IDS.items()},
             **{f"modern|{c}|{q}": np.concatenate([z[f"{c}|{q}"] for z in big]).astype(np.float32) for c in FILMS for q in ("cur", "ft", "strength") if big})
    # --- report
    pc = lambda x: f"{100*x[0]:+.1f} ({100*x[1]:+.1f} ~ {100*x[2]:+.1f})"; ST = {"confirmed": "확인됨", "not confirmed": "확인되지 않음", "exploratory only": "앞 가설이 실패해 참고로만"}
    L = ["# 추가 실험 결과 (자동 생성)", "", f"- 분석 실행 횟수: {len(hist)}", "- 사진 수: " + ", ".join(f"{s} {len(g)}" for s, g in GRP.items()) + f", 요즘 사진 추가 {sum(len(z['ids']) for z in big)}", "", "## 1. 미리 정한 가설 (%p, 95% 구간)", "", "| 가설 | 비교 | 값 | 판정 |", "|---|---|---|---|"]
    L += [f"| {h} | {n} | {pc(v)} | {ST[z['status']]} |" for h, z in H.items() for n, v in z["parts"]]
    L += ["", "## 2. 색의 진하기 (틀린 화소 %)", "", "| 자료 | 입력 | 모델 | 사진 | 흑백 | 그대로 | 배율 | 연하게 | 연하게 − 흑백 |", "|---|---|---|---|---|---|---|---|---|"]
    L += [f"| {r['set']} | {r['condition']} | {r['model']} | {r['n']} | {100*r['gray']:.1f} | {100*r['full']:.1f} | {r['strength']:.2f} | {100*r['soft']:.1f} | {pc((r['soft_gray'], r['soft_gray_lo'], r['soft_gray_hi']))} |" for r in T1]
    L += ["", "## 3. 신뢰 기준을 맞춘 자료 (약속 10%)", "", "| 시험 | 필름 | 맞춘 방법 | 장수 | 유효 장수 | 면적 % | 틀린 비율 % |", "|---|---|---|---|---|---|---|"]
    L += [f"| {r['test']} | {r['film']} | {r['calibrated_on']} | {r['n']} | {r['effective_n']} | {100*r['area']:.0f} | " + ("빈 마스크 |" if not r["area"] else f"{100*r['wrong']:.1f} ({100*r['wrong_lo']:.1f} ~ {100*r['wrong_hi']:.1f}) |") for r in T2]
    L += ["", "## 4. 연하게 한 색에 신뢰 표시를 맞추면", "", "| 시험 | 필름 | 색 | 면적 % | 틀린 비율 % |", "|---|---|---|---|---|"]
    L += [f"| {r['test']} | {r['film']} | {r['colour']} | {100*r['area']:.0f} | " + ("빈 마스크 |" if not r["area"] else f"{100*r['wrong']:.1f} ({100*r['wrong_lo']:.1f} ~ {100*r['wrong_hi']:.1f}) |") for r in T3]
    open(p("results", "REPORT_EXTRA_KO.md"), "w", encoding="utf-8").write("\n".join(L) + "\n"); print("\n".join(L[:20]))
