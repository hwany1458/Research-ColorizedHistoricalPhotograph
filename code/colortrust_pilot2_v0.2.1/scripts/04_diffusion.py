"""Optional signal: several diffusion colourings of the denoised input. Only the conditions that the main question needs."""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ct.common import cfg, p, seed_of
from ct.film import make_input, mixed_name, table_for

ap = argparse.ArgumentParser()
ap.add_argument("--shard", default="0/1")
ap.add_argument("--mock", action="store_true")
a = ap.parse_args()
C = cfg()
i, m = map(int, a.shard.split("/"))
rows = json.load(open(p("prep", "photos.json"), encoding="utf-8"))
order = {("prok", "new"): 0, ("prok", "dev"): 1, ("coco", "tune"): 2, ("coco", "cal"): 3, ("coco", "test"): 4, ("fsa", "new"): 5}
rows = sorted((r for r in rows if (r["ds"], r["role"]) in order), key=lambda r: order[r["ds"], r["role"]])[i::m]


def wanted(r):
    if r["ds"] != "coco":
        return ["blue"] if r["role"] == "dev" else ["blue", "pan"]
    return {"tune": ["clean", mixed_name(r, C["seed"])], "cal": ["blue", mixed_name(r, C["seed"])], "test": ["clean", "blue"]}[r["role"]]


if a.mock:
    from ct.models import Mock
    K = Mock(C["size_map"]); S = lambda g, s: K.samples(g, C["diffusion"]["samples"], C["diffusion"]["map"])
    D = lambda G: G
else:
    from ct.models import Denoiser, Diffusion
    S, D = Diffusion(C["diffusion"]), Denoiser("cuda", **C["denoise"], batch=2)
t0, done = time.time(), 0
for r in rows:
    f = p("diff", r["ds"], r["id"] + ".npz")
    if os.path.exists(f):
        continue
    rgb = np.load(p("prep", r["ds"], r["id"] + ".npz"))["rgb"].astype(np.float32) / 255
    tab, w = table_for(r, C["seed"]), list(dict.fromkeys(wanted(r)))
    G = D([make_input(rgb, c, r["id"], tab) for c in w])
    out = {c: S(g, seed_of("diff", r["id"], c) % (2 ** 31)).astype(np.float16) for c, g in zip(w, G)}
    if not all(np.isfinite(x).all() for x in out.values()):
        sys.exit("The diffusion model gave invalid colours.")
    np.savez(f[:-4] + ".tmp.npz", **out)
    os.replace(f[:-4] + ".tmp.npz", f)
    done += 1
    if done in (3, 10) or done % 50 == 0:
        left = sum(not os.path.exists(p("diff", q["ds"], q["id"] + ".npz")) for q in rows)
        print(f"[diffusion {a.shard}] {done} photos, about {(time.time()-t0)/done*left/60:.0f} min left", flush=True)
open(p("diff", f"finished_{i}_{m}"), "w").close()
print(f"[diffusion {a.shard}] finished")
