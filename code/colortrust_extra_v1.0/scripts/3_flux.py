"""FLUX.2 on the new FSA/OWI photos and on the Prokudin-Gorskii calibration photos. The main wording is the one fixed in the main study.
On panchromatic input also: a second random seed, and three other wordings (one of them asks for muted colours)."""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ct.ctx import C, X, main_rows, mw, new_rows, rgb
from ct.common import Clock, ab_of, area, p, save_npz, seed_of
from ct.film import FILMS, make_input

ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cuda"); ap.add_argument("--mock", action="store_true"); a = ap.parse_args()
R = new_rows() + [r for r in main_rows() if (r["ds"], r["role"]) == ("prok", "cal")]
todo = [r for r in R if not os.path.exists(p("flux", r["ds"], r["id"] + ".npz"))]
if not todo:
    print("[flux] finished"); sys.exit()
import torch
from ct.models import Flux, Mock, structure
F = p("flux", "prompts.pt")
if a.mock:
    M = Mock(C["size_map"]); run = lambda g, e, s: M.flux(g, s % 3); E = {k: None for k in ("main", *X["flux_extra"])}
else:
    M = Flux(C["flux"], a.device)
    if not os.path.exists(F):
        Z = M.encode(list(X["flux_extra"].values())); torch.save({k: Z[i:i + 1].clone() for i, k in enumerate(X["flux_extra"])}, F + ".part"); os.replace(F + ".part", F)
    E = torch.load(F, weights_only=True); E["main"] = torch.load(mw("flux", "prompt.pt"), weights_only=True); M.load(); run = M
T = Clock("flux", len(todo))
for r in todo:
    im = rgb(r); out = {}
    J = [(c, c, "main", "flux") for c in FILMS] + [("pan|seed2", "pan", "main", "flux2")] + [(f"pan|{k}", "pan", k, "flux") for k in X["flux_extra"]] + ([("age2", "age2", "main", "flux")] if r["ds"] == "fsa" else [])
    for key, c, e, s in J:
        g = make_input(im, c, r["id"]); y = run(g, E[e], seed_of(s, r["id"], c) % 2 ** 31); m = area(ab_of(y), C["size_map"])
        if not np.isfinite(m).all():
            sys.exit(f"FLUX.2 gave invalid colours for {r['id']}. Send this screen to Claude.")
        out[key], out[key + "|structure"] = m.astype(np.float16), np.float32(structure(g, y))
    save_npz(p("flux", r["ds"], r["id"] + ".npz"), **out); T.tick()
print("[flux] finished")
