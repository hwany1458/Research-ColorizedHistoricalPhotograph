"""DDColor, Zhang 2016 and Zhang 2017 on every photo and input condition. Can be stopped and started again; one shard per GPU."""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ct.common import Clock, area, cfg, p, photos, save_npz
from ct.film import conds, make_input

ap = argparse.ArgumentParser()
ap.add_argument("--shard", default="0/1"); ap.add_argument("--device", default="cuda"); ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--mock", action="store_true"); ap.add_argument("--random-weights", action="store_true"); ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args(); C = cfg()
i, m = map(int, a.shard.split("/"))
todo = [r for r in photos()[i::m] if not os.path.exists(p("maps", r["ds"], r["id"] + ".npz"))]
todo = todo[:a.limit] if a.limit else todo
if a.mock:
    from ct.models import Mock
    M = Mock(C["size_map"])
else:
    from ct.models import Colorizers
    M = Colorizers(a.device, C["size_map"], a.random_weights, C["size_net"], a.batch)
T = Clock(f"colorize {a.shard}", len(todo))
for r in todo:
    rgb = np.load(p("prep", r["ds"], r["id"] + ".npz"))["rgb"].astype(np.float32) / 255
    K = conds(r); X = [make_input(rgb, c, r["id"]) for c in K]
    ddc, (cic, ent), sig = M.ddcolor(X), M.zhang16(X), M.zhang17(X)
    out = {}
    for j, c in enumerate(K):
        for n, A in (("ddc", ddc), ("cic", cic), ("sig", sig)):
            if not np.isfinite(A[j]).all():
                sys.exit(f"{n} gave invalid colours for {r['id']}")
            out[f"{c}|{n}"] = A[j].astype(np.float16)
        out[f"{c}|ent"] = ent[j][..., 0].astype(np.float16)
        out[f"{c}|g"] = np.round(area(X[j], 2 * C["size_map"]) * 255).astype(np.uint8)
    save_npz(p("maps", r["ds"], r["id"] + ".npz"), **out)
    T.tick()
print(f"[colorize {a.shard}] finished")
