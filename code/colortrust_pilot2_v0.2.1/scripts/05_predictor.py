"""Train the error predictor on COCO training photos only, then write its maps for every other photo."""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ct.common import cfg, p, seed_of
from ct.film import table_for
from ct.net import IN, Net, join, pack
from ct.stats import auroc

ap = argparse.ArgumentParser()
ap.add_argument("--device", default="cuda")
ap.add_argument("--small", action="store_true")
a = ap.parse_args()
C = cfg(); H = C["predictor"]; TAUS = C["taus"]; dev = a.device; cuda = dev.startswith("cuda")
rows = json.load(open(p("prep", "photos.json"), encoding="utf-8"))
OTH = {"ddc": ("cic", "sig"), "cic": ("ddc", "sig")}


def samples(r):
    m, q = np.load(p("maps", r["ds"], r["id"] + ".npz")), np.load(p("prep", r["ds"], r["id"] + ".npz"))
    ref, v = q["ab"].astype(np.float32), q["valid"]
    for c in table_for(r, C["seed"]):
        for var in ("raw", "dn"):
            k = f"{c}|{var}"
            A = {n: m[f"{k}|{n}"].astype(np.float32) for n in ("ddc", "cic", "sig")}
            for t in ("ddc", "cic"):
                g, x = pack(m[f"{k}|g"], A[t], A[OTH[t][0]], A[OTH[t][1]], m[f"{k}|ent"].astype(np.float32))
                e = A[t] - ref
                yield f"{k}|{t}", g, x, np.linalg.norm(e - np.median(e[v], 0), axis=-1), v


def load(role):
    G, X, E, V = [], [], [], []
    for r in rows:
        if r["ds"] == "coco" and r["role"] == role:
            for _, g, x, e, v in samples(r):
                G.append(g.astype(np.float16)); X.append(x.astype(np.float16)); E.append(e.astype(np.float16)); V.append(v)
    return [torch.from_numpy(np.stack(z)) for z in (G, X, E, V)]


def infer(net, G, X, bs=64):
    o = []
    with torch.inference_mode():
        for i in range(0, len(G), bs):
            with torch.autocast("cuda", enabled=cuda):
                o.append(net(join(G[i:i + bs].float().to(dev), X[i:i + bs].float().to(dev))).sigmoid().float().cpu())
    return torch.cat(o)


ck = p("predictor.pt")
torch.manual_seed(C["seed"] % 2 ** 31)
net = Net(len(TAUS), pretrained=not a.small, small=a.small).to(dev)
if os.path.exists(ck):
    net.load_state_dict(torch.load(ck, map_location=dev, weights_only=True)); print("predictor already trained")
else:
    G, X, E, V = load("train"); print("training samples:", len(G), flush=True)
    gen = torch.Generator().manual_seed(1)
    opt = torch.optim.AdamW(net.parameters(), H["lr"], weight_decay=0.01)
    n = max(len(G) // H["batch"], 1); sch = torch.optim.lr_scheduler.OneCycleLR(opt, H["lr"], total_steps=n * H["epochs"], pct_start=0.15)
    sc = torch.amp.GradScaler("cuda", enabled=cuda)
    log = []
    for ep in range(H["epochs"]):
        net.train(); t0, tot = time.time(), 0.0
        for idx in torch.randperm(len(G), generator=gen)[:n * H["batch"]].split(H["batch"]):
            g, x, e, v = (z[idx].to(dev).float() for z in (G, X, E, V))
            if torch.rand(1, generator=gen) < 0.5:
                g, x, e, v = (z.flip(-1) for z in (g, x, e, v))
            y = torch.stack([(e > t).float() for t in TAUS], 1)
            with torch.autocast("cuda", enabled=cuda):
                o = net(join(g, x))
            l = (F.binary_cross_entropy_with_logits(o.float(), y, reduction="none") * v[:, None]).sum() / (v.sum() * len(TAUS)).clamp_min(1)
            opt.zero_grad(set_to_none=True); sc.scale(l).backward(); sc.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0); sc.step(opt); sc.update(); sch.step()
            tot += float(l.detach())
        log.append(tot / n); print(f"  epoch {ep+1}/{H['epochs']}  loss {tot/n:.4f}  {time.time()-t0:.0f} s", flush=True)
        if not np.isfinite(tot):
            sys.exit("Training became unstable. Send this message to Claude.")
    net.eval()
    g, x, e, v = load("tune"); P = infer(net, g, x).numpy(); e, v = e.numpy(), v.numpy()
    au = {str(t): float(np.nanmean([auroc(P[i, j][v[i]], (e[i] > t)[v[i]]) for i in range(len(P))])) for j, t in enumerate(TAUS)}
    json.dump(dict(loss=log, tune_auroc=au, samples=len(G)), open(p("results", "predictor_log.json"), "w"), indent=1)
    print("AUROC on tuning photos:", au)
    torch.save(net.state_dict(), ck)
net.eval()
t0, todo = time.time(), [r for r in rows if r.get("role") != "train" and not os.path.exists(p("pred", r["ds"], r["id"] + ".npz"))]
for i, r in enumerate(todo):
    k, g, x, _, _ = zip(*samples(r))
    P = infer(net, torch.from_numpy(np.stack(g)), torch.from_numpy(np.stack(x))).numpy().astype(np.float16)
    f = p("pred", r["ds"], r["id"])
    np.savez(f + ".tmp.npz", **dict(zip(k, P))); os.replace(f + ".tmp.npz", f + ".npz")
    if i == 20:
        print(f"  writing maps, about {(time.time()-t0)/21*len(todo)/60:.0f} min", flush=True)
print("predictor finished")
