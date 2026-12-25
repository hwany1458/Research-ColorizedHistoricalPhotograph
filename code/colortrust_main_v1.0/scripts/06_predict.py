"""Error predictor of pilot 2 (trained on modern photos, not trained again): chance that the colour error exceeds each tolerance."""
import argparse
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ct.common import Clock, cfg, p, photos, save_npz
from ct.models import WEIGHTS
from ct.net import Net, join, pack

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cuda"); ap.add_argument("--small", action="store_true")
a = ap.parse_args(); C = cfg(); cuda = a.device.startswith("cuda")
net = Net(len(C["taus"]), pretrained=False, small=a.small).to(a.device)
net.load_state_dict(torch.load(os.path.join(WEIGHTS, "error_predictor.pt"), map_location=a.device, weights_only=True)); net.eval()
OTH = {"ddc": ("cic", "sig"), "cic": ("ddc", "sig"), "sd": ("ddc", "cic"), "flux": ("ddc", "cic")}
todo = [r for r in photos() if not os.path.exists(p("pred", r["ds"], r["id"] + ".npz"))]
T = Clock("predict", len(todo))
for r in todo:
    M = dict(np.load(p("maps", r["ds"], r["id"] + ".npz")))
    for q in ("sd", "flux"):
        f = p(q, r["ds"], r["id"] + ".npz")
        if os.path.exists(f):
            M.update({f"{c}|{q}": x for c, x in np.load(f).items() if "|" not in c})
    K, G, X = [], [], []
    for k in M:
        c, n = k.split("|")
        if n in OTH:
            g, x = pack(M[f"{c}|g"], *(M[f"{c}|{z}"].astype(np.float32) for z in (n, *OTH[n])), M[f"{c}|ent"].astype(np.float32))
            K.append(k); G.append(g); X.append(x)
    with torch.inference_mode(), torch.autocast("cuda", enabled=cuda):
        o = [net(join(torch.from_numpy(np.stack(G[i:i + 32])).float().to(a.device), torch.from_numpy(np.stack(X[i:i + 32])).float().to(a.device))).float().sigmoid().cpu().numpy()
             for i in range(0, len(G), 32)]
    save_npz(p("pred", r["ds"], r["id"] + ".npz"), **dict(zip(K, np.concatenate(o).astype(np.float16))))
    T.tick()
print("[predict] finished")
