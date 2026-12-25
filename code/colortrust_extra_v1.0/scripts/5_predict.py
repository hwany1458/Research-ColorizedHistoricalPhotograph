"""Chance of a wrong colour for the new photos (DDColor) and for FLUX.2 on photos it was now run on."""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ct.ctx import C, load, main_rows, new_rows
from ct.common import Clock, p, save_npz
from ct.predict import Predictor

ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cuda"); ap.add_argument("--small", action="store_true"); a = ap.parse_args()
R = [(r, "new") for r in new_rows()] + [(r, "cal") for r in main_rows() if (r["ds"], r["role"]) == ("prok", "cal")]
todo = [(r, k) for r, k in R if not os.path.exists(p("pred2", r["ds"], r["id"] + ".npz"))]
if todo:
    N = Predictor(len(C["taus"]), a.device, a.small)
T = Clock("predict", len(todo))
for r, k in todo:
    M, F = load("maps", r), load("flux", r); K, Z = [], []
    for c in sorted({x.split("|")[0] for x in M}):
        o = (M[c + "|cic"], M[c + "|sig"], M[c + "|ent"])
        if k == "new":
            K.append(c + "|ddc"); Z.append((M[c + "|g"], M[c + "|ddc"], *o))
        if c in F:
            K.append(c + "|flux"); Z.append((M[c + "|g"], F[c], M[c + "|ddc"], M[c + "|cic"], M[c + "|ent"]))
    save_npz(p("pred2", r["ds"], r["id"] + ".npz"), **dict(zip(K, N(Z).astype(np.float16)))); T.tick()
print("[predict] finished")
