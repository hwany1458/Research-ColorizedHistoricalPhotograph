"""DDColor, Zhang 2016 and Zhang 2017 on the new FSA/OWI photos, also with simulated ageing."""
import argparse
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ct.ctx import C, new_rows, rgb
from ct.common import Clock, area, p, save_npz
from ct.film import FILMS, make_input

ap = argparse.ArgumentParser(); ap.add_argument("--device", default="cuda"); ap.add_argument("--batch", type=int, default=8); ap.add_argument("--mock", action="store_true"); a = ap.parse_args()
CONDS = FILMS + ("age1", "age2", "age3", "blue_age2")
todo = [r for r in new_rows() if not os.path.exists(p("maps", r["ds"], r["id"] + ".npz"))]
if todo:
    from ct.models import Colorizers, Mock
    M = Mock(C["size_map"]) if a.mock else Colorizers(a.device, C["size_map"], False, C["size_net"], a.batch)
T = Clock("colorize", len(todo))
for r in todo:
    im = rgb(r); G = [make_input(im, c, r["id"]) for c in CONDS]; ddc, (cic, ent), sig = M.ddcolor(G), M.zhang16(G), M.zhang17(G); out = {}
    for j, c in enumerate(CONDS):
        for n, A in (("ddc", ddc), ("cic", cic), ("sig", sig)):
            if not np.isfinite(A[j]).all():
                sys.exit(f"{n} gave invalid colours for {r['id']}")
            out[f"{c}|{n}"] = A[j].astype(np.float16)
        out[f"{c}|ent"] = ent[j][..., 0].astype(np.float16); out[f"{c}|g"] = np.round(area(G[j], 2 * C["size_map"]) * 255).astype(np.uint8)
    save_npz(p("maps", r["ds"], r["id"] + ".npz"), **out); T.tick()
print("[colorize] finished")
