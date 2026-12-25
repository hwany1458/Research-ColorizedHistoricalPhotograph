"""Last step before the main run: choose the wording for FLUX.2 on photos of the pilots, then write down everything that decides
the result (settings, code, photo lists, thresholds rule, predictor) with checksums. The main run refuses to start if any of it changed."""
import argparse
import datetime
import hashlib
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ct.common import ROOT, ab_of, area, cfg, old_file, p, photos, seed_of
from ct.film import make_input
from ct.models import WEIGHTS, Flux, Mock, structure

FILE = os.path.join(ROOT, "FREEZE.json") if not os.environ.get("CT_TEST") else p("FREEZE.json")
SEEN = json.load(open(os.path.join(ROOT, "data", "seen.json"), encoding="utf-8"))


def sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as x:
        for b in iter(lambda: x.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def state():
    f = [os.environ.get("CT_CONFIG", os.path.join(ROOT, "config.json")), os.path.join(ROOT, "data", "seen.json"), p("prep", "photos.json")]
    for d in ("ct", "scripts"):
        f += [os.path.join(ROOT, d, x) for x in sorted(os.listdir(os.path.join(ROOT, d))) if x.endswith(".py")]
    f += [x for x in (os.path.join(WEIGHTS, "error_predictor.pt"), p("flux", "choice.json"), p("flux", "prompt.pt")) if os.path.exists(x)]
    return {os.path.basename(x): sha(x) for x in f}


def trial(a, C):
    """-> dict with the chosen wording. Rule: lowest share of wrong pixels over panchromatic and blue-sensitive input of pilot photos,
    among wordings that keep the picture (median structure score at least min_structure)."""
    import torch
    c = C["flux"]
    if not a.mock and not os.path.exists(os.path.join(WEIGHTS, "flux2klein_ok.json")):
        return dict(available=False, reason="FLUX.2 was not downloaded")
    dev = [f for f in (old_file(f"work/prep/prok/{i}.npz") for i in SEEN["prok_used"]) if f][:c["trial_photos"]]
    if a.mock:
        M = Mock(C["size_map"]); run = lambda g, j, s: M.flux(g, j); E = torch.zeros(len(c["prompts"]), 1, 1)
        dev = [p("prep", "prok", r["id"] + ".npz") for r in photos() if r["ds"] == "prok" and r["role"] == "cal"][:6]
    else:
        X = Flux(c, a.device); t = time.time(); E = X.encode(c["prompts"]); X.load(); run = lambda g, j, s: X(g, E[j:j + 1], s)
        print(f"  FLUX.2 loaded in {time.time()-t:.0f} s")
    if not dev:
        torch.save(E[:1].clone(), p("flux", "prompt.pt"))
        return dict(available=True, chosen=0, prompt=c["prompts"][0], reason="no pilot photos found; first wording taken")
    res, tiles, t0 = [], [], time.time()
    for j in range(len(c["prompts"])):
        W, S = [], []
        for i, f in enumerate(dev):
            q = np.load(f); rgb = q["rgb"].astype(np.float32) / 255; ref, v = q["ab"].astype(np.float32), q["valid"]
            for film in ("pan", "blue"):
                g = make_input(rgb, film, os.path.basename(f)[:-4])
                y = run(g, j, seed_of("trial", i, film) % 2 ** 31)
                e = area(ab_of(y), C["size_map"]) - ref
                W.append(float((np.linalg.norm(e - np.median(e[v], 0), axis=-1)[v] > C["tau"]).mean())); S.append(structure(g, y))
                if i < 8:
                    tiles.append((j, i, film, cv2.resize(y, (128, 128), interpolation=cv2.INTER_AREA)))
                    if j == 0:
                        tiles += [(-1, i, film, cv2.resize(rgb, (128, 128), interpolation=cv2.INTER_AREA))]
        res.append(dict(prompt=c["prompts"][j], wrong=float(np.mean(W)), wrong_pan=float(np.mean(W[::2])), wrong_blue=float(np.mean(W[1::2])),
                        structure=float(np.median([s[0] for s in S])), shift_px=float(np.median([s[1] for s in S]))))
        print(f"  wording {j+1}: wrong {100*res[-1]['wrong']:.1f}%, structure {res[-1]['structure']:.2f}, shift {res[-1]['shift_px']:.2f} px")
    sec = (time.time() - t0) / (2 * len(dev) * len(c["prompts"]))
    ok = [j for j, r in enumerate(res) if r["structure"] >= c["min_structure"]] or range(len(res))
    k = min(ok, key=lambda j: res[j]["wrong"])
    T = np.ones((4 * 130, 16 * 130, 3), np.float32)
    for j, i, film, im in tiles:
        x = 2 * i + (film == "blue"); T[(j + 1) * 130:(j + 1) * 130 + 128, x * 130:x * 130 + 128] = im
    cv2.imencode(".jpg", np.round(255 * T[..., ::-1]).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(p("results", "flux_trial.jpg"))
    torch.save(E[k:k + 1].clone(), p("flux", "prompt.pt"))
    return dict(available=True, chosen=k, prompt=c["prompts"][k], seconds_per_photo=round(sec, 2), photos=len(dev), trial=res)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda"); ap.add_argument("--mock", action="store_true"); ap.add_argument("--check", action="store_true")
    a = ap.parse_args(); C = cfg()
    if a.check:
        if not os.path.exists(FILE):
            sys.exit("FREEZE.json is missing: run 2_prepare_windows.bat first.")
        F, now = json.load(open(FILE, encoding="utf-8"))["sha256"], state()
        diff = sorted(k for k in set(F) | set(now) if F.get(k) != now.get(k))
        if diff:
            sys.exit(f"Files changed after the design was fixed: {diff}. Do not go on; send this message to Claude.")
        print("design unchanged since", json.load(open(FILE, encoding="utf-8"))["fixed_at"]); sys.exit()
    if os.path.exists(FILE):
        print("design already fixed:", FILE); sys.exit()
    if not os.path.exists(p("flux", "choice.json")):
        try:
            ch = trial(a, C)
        except Exception as e:
            import traceback; traceback.print_exc()
            ch = dict(available=False, reason=f"{type(e).__name__}: {e}"[:400])
        if not ch["available"]:
            print("FLUX.2 cannot be used:", ch["reason"]); sys.exit("Send this screen to Claude. Nothing else is lost.")
        json.dump(ch, open(p("flux", "choice.json"), "w"), indent=1)
    R = photos()
    json.dump(dict(version=C["version"], fixed_at=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), config=C, flux=json.load(open(p("flux", "choice.json"))),
                   hypotheses={"H1": "panchromatic: colorized has a smaller share of wrong pixels than grey (upper 95% limit of the difference < 0)",
                               "H2": "blue-sensitive: that gain is smaller than for panchromatic input (lower 95% limit of the difference of differences > 0)",
                               "H3": "blue-sensitive, most reliable third (cut set on calibration photos without their colours): colorized is less often wrong than grey (upper 95% limit < 0)",
                               "H4": f"panchromatic AND orthochromatic: mask calibrated at {C['alpha_cal']} on period photos has an upper 95% limit of wrong pixels <= {C['alpha']} and an area >= {C['min_area']}",
                               "order": "H1, H2, H3, H4; after the first failure the rest is exploratory. Model DDColor, tolerance 20 Lab, test photos of the Prokudin-Gorskii collection, one run."},
                   photos={f"{d}_{r}": [x["id"] for x in R if (x["ds"], x["role"]) == (d, r)] for d, r in sorted({(x["ds"], x["role"]) for x in R})}, sha256=state()),
              open(FILE, "w", encoding="utf-8"), indent=1)
    print("design fixed:", FILE)
