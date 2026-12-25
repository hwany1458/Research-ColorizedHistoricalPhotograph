"""The two generative models, on test photos only:  --model sd  (Stable Diffusion 1.5 + brightness ControlNet; four samples on period
photos, whose spread is also an uncertainty signal; the first sample is its answer) or  --model flux  (FLUX.2 [klein] 4B, one answer)."""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ct.common import Clock, ab_of, area, cfg, p, photos, save_npz, seed_of
from ct.film import FILMS, make_input

ap = argparse.ArgumentParser()
ap.add_argument("--model", choices=("sd", "flux"), required=True)
ap.add_argument("--shard", default="0/1"); ap.add_argument("--device", default="cuda"); ap.add_argument("--mock", action="store_true")
a = ap.parse_args(); C = cfg(); n = C["size_map"]
i, m = map(int, a.shard.split("/"))
R = [r for r in photos() if (r["ds"], r["role"]) == ("prok", "test") or r["ds"] == "fsa" or r.get("aged")]
R.sort(key=lambda r: ("prok", "fsa", "coco").index(r["ds"]))  # the main question first
todo = [r for r in R[i::m] if not os.path.exists(p(a.model, r["ds"], r["id"] + ".npz"))]
if a.mock:
    from ct.models import Mock
    M = Mock(n)
if a.model == "sd":
    if not a.mock:
        from ct.models import Diffusion
        M = Diffusion(C["sd"], a.device)
else:
    import torch
    E = torch.load(p("flux", "prompt.pt"), weights_only=True)
    from ct.models import Flux, structure
    if not a.mock:
        M = Flux(C["flux"], a.device).load()
T = Clock(f"{a.model} {a.shard}", len(todo))
for r in todo:
    rgb = np.load(p("prep", r["ds"], r["id"] + ".npz"))["rgb"].astype(np.float32) / 255
    out = {}
    for c in FILMS:
        g, s = make_input(rgb, c, r["id"]), seed_of(a.model, r["id"], c) % 2 ** 31
        if a.model == "sd":
            k = C["sd"]["samples"] if r["ds"] != "coco" else 1
            S = M.samples(g, k, n) if a.mock else M(g, s, k, n)
            out[c] = S[0].astype(np.float16)
            if k > 1:
                out[c + "|samples"] = np.stack([area(x, C["sd"]["map"]) for x in S]).astype(np.float16)
        else:
            y = M.flux(g, 0) if a.mock else M(g, E, s)
            out[c] = area(ab_of(y), n).astype(np.float16)
            out[c + "|structure"] = np.float32(structure(g, y))
    if not all(np.isfinite(x).all() for x in out.values()):
        sys.exit(f"{a.model} gave invalid colours for {r['id']}. Send this screen to Claude.")
    save_npz(p(a.model, r["ds"], r["id"] + ".npz"), **out)
    T.tick()
print(f"[{a.model} {a.shard}] finished")
