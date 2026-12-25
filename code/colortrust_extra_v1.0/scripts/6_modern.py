"""10,000 more modern photos for the weighted calibration of Almeida et al. (2025), which was made for thousands of photos.
Only the numbers of each photo are kept, not its maps. Stored in parts of 100 photos, so it can be stopped at any time."""
import argparse
import json
import os
import sys
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ct.ctx import C, JT, X
from ct.common import Clock, ab_of, area, decode, p, save_npz, square
from ct.film import FILMS, make_input
from ct.measure import S, curves, err, features
from ct.refs import damage

ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cuda"); ap.add_argument("--batch", type=int, default=8); ap.add_argument("--mock", action="store_true"); ap.add_argument("--small", action="store_true"); a = ap.parse_args()
names, N, n, s = json.load(open(p("prep", "modern.json"))), X["n_modern"], C["size_map"], C["size_net"]; PART = 100 if N >= 1000 else 10
need = -(-N // PART); have = [k for k in range(need) if os.path.exists(p("modern", f"{k:03d}.npz"))]
todo = [k for k in range(need) if k not in have]
if not todo:
    print("[modern] finished"); sys.exit()
from ct.models import Colorizers, Mock
from ct.predict import Predictor
M = Mock(n) if a.mock else Colorizers(a.device, n, False, s, a.batch); P = Predictor(len(C["taus"]), "cpu" if a.mock else a.device, a.small)
z = zipfile.ZipFile(p("raw", "val2014.zip")); T = Clock("modern photos, parts of %d" % PART, len(todo)); width = len(names) // need


def one(nm):
    im = decode(z.read(nm))
    if im is None:
        return
    if np.linalg.norm(ab_of(area(im, 64)), axis=-1).mean() < C["min_chroma"]:
        return
    sq = square(im, s); ref = area(ab_of(sq), n); v = area(((sq.max(2) > 0.03) & (sq.min(2) < 0.985)).astype(np.float32), n) > 0.5
    return None if v.mean() < 0.5 else (sq, ref, v)  # the rules for modern photos of the main study


for k in todo:
    out, ids = {c: dict(cur=[], ft=[], strength=[]) for c in FILMS}, []
    for nm in names[k * width:(k + 1) * width]:  # every part has its own list of names, so a stopped run gives the same photos
        q = one(nm)
        if q is None:
            continue
        sq, ref, v = q; G = [make_input(sq, c, nm[-16:-4]) for c in FILMS]; ddc, (cic, ent), sig = M.ddcolor(G), M.zhang16(G), M.zhang17(G)
        g8 = [np.round(area(g, 2 * n) * 255).astype(np.uint8) for g in G]; f = lambda x: x.astype(np.float16).astype(np.float32)
        ddc, cic, sig, ent = f(ddc), f(cic), f(sig), f(ent)[..., 0]; pr = f(P([(g8[j], ddc[j], cic[j], sig[j], ent[j]) for j in range(3)]))[:, JT]
        for j, c in enumerate(FILMS):
            e = err(ddc[j][v], f(ref)[v]) > C["tau"]; out[c]["cur"].append(curves(pr[j][v], e)); out[c]["ft"].append(features(g8[j], ddc[j], cic[j], sig[j], ent[j], pr[j]))
            out[c]["strength"].append([(err(x * ddc[j][v], f(ref)[v]) > C["tau"]).mean() for x in S[::2]])
        ids.append(nm[-16:-4])
        if len(ids) == PART:
            break
    save_npz(p("modern", f"{k:03d}.npz"), ids=np.array(ids), **{f"{c}|{q}": np.array(x, np.float64 if q == "ft" else np.float32) for c in FILMS for q, x in out[c].items()}); T.tick()
print("[modern] finished")
