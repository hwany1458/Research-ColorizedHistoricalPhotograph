"""Three colorizers on every photo and input condition, each on the raw and on the denoised input. Resumable, one shard per GPU."""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ct.common import area, cfg, noise_level, p
from ct.film import make_input, table_for

ap = argparse.ArgumentParser()
ap.add_argument("--shard", default="0/1")
ap.add_argument("--device", default="cuda")
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--mock", action="store_true")
ap.add_argument("--random-weights", action="store_true")
ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()
C = cfg()
i, m = map(int, a.shard.split("/"))
rows = json.load(open(p("prep", "photos.json"), encoding="utf-8"))[i::m]
rows = rows[:a.limit] if a.limit else rows
if a.mock:
    from ct.models import Mock
    M, D = Mock(C["size_map"]), lambda G: [cv2.GaussianBlur(g, (0, 0), 1.5) for g in G]
else:
    from ct.models import Colorizers, Denoiser
    M = Colorizers(a.device, C["size_map"], a.random_weights, C["size_net"], a.batch)
    D = Denoiser(a.device, **C["denoise"], random_weights=a.random_weights, batch=a.batch)

t0, done = time.time(), 0
for r in rows:
    f = p("maps", r["ds"], r["id"] + ".npz")
    if os.path.exists(f):
        continue
    d = np.load(p("prep", r["ds"], r["id"] + ".npz"))
    rgb = d["rgb"].astype(np.float32) / 255
    tab = table_for(r, C["seed"])
    G = [make_input(rgb, c, r["id"], tab) for c in tab]
    X = G + D(G)
    keys = [f"{c}|{v}" for v in ("raw", "dn") for c in tab]
    ddc, (cic, ent), sig = M.ddcolor(X), M.zhang16(X), M.zhang17(X)
    out = {}
    for j, k in enumerate(keys):
        for nm, A in (("ddc", ddc), ("cic", cic), ("sig", sig)):
            out[f"{k}|{nm}"] = A[j].astype(np.float16)
        out[f"{k}|ent"] = ent[j][..., 0].astype(np.float16)
        out[f"{k}|g"] = np.round(area(X[j], 2 * C["size_map"]) * 255).astype(np.uint8)
        out[f"{k}|noise"] = np.float32(noise_level(X[j]))
    np.savez(f[:-4] + ".tmp.npz", **out)
    os.replace(f[:-4] + ".tmp.npz", f)
    done += 1
    if done in (3, 10) or done % 50 == 0:
        left = sum(not os.path.exists(p("maps", q["ds"], q["id"] + ".npz")) for q in rows)
        print(f"[shard {a.shard}] {done} photos, {time.time()-t0:.0f} s, {left} left, about {(time.time()-t0)/done*left/60:.0f} min or more", flush=True)
print(f"[shard {a.shard}] finished")
