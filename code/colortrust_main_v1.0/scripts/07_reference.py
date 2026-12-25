"""How far apart are two pictures made from the same glass negative? Our own composite of the three frames against the Library of
Congress composite that serves as colour reference. The colorizers are scored against both."""
import csv
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import cv2
from ct.common import ab_of, area, cfg, p, photos
from ct.refs import compose, place

C = cfg(); n = C["size_map"]; TAU = C["tau"]
man = p("raw", "plates", "manifest.csv")
if not os.path.exists(man):
    print("no glass negatives were downloaded: this check is left out"); sys.exit()
have = {r["id"] for r in csv.DictReader(open(man, encoding="utf-8"))}
err = lambda A, B, v: np.linalg.norm((A - B) - np.median((A - B)[v], 0), axis=-1)[v]
rows, tiles, why = [], [], {"no scan": 0, "not three frames": 0, "no match": 0}
R = [r for r in photos() if r.get("plate")]
for k, r in enumerate(R):
    pid = f"prok{int(''.join(c for c in r['id'] if c.isdigit())[-5:]) % 10000:05d}"
    if pid not in have:
        why["no scan"] += 1; continue
    neg = cv2.imdecode(np.fromfile(p("raw", "plates", pid + ".jpg"), np.uint8), cv2.IMREAD_GRAYSCALE)
    o = compose(neg.astype(np.float32) / 255) if neg is not None else None
    if o is None:
        why["not three frames"] += 1; continue
    q = np.load(p("prep", "prok", r["id"] + ".npz")); sq = q["rgb"].astype(np.float32) / 255
    y = place(*o, sq)
    if y is None:
        why["no match"] += 1; continue
    own, ok = y
    sat = (own.max(2) < 0.985) & (own.max(2) > 0.03)
    v = q["valid"] & (area((ok & sat).astype(np.float32), n) > 0.95)
    if v.mean() < 0.4:
        why["no match"] += 1; continue
    A, B, M = area(ab_of(own), n), q["ab"].astype(np.float32), np.load(p("maps", "prok", r["id"] + ".npz"))
    e = err(A, B, v)
    z = dict(id=r["id"], group=r["group"], area=float(v.mean()), wrong=float((e > TAU).mean()), mean=float(e.mean()))
    for ref, X in (("loc", B), ("own", A)):
        z["grey_" + ref] = float((err(np.zeros_like(X), X, v) > TAU).mean())
        for f in ("pan", "ortho", "blue"):
            z[f"ddc_{f}_{ref}"] = float((err(M[f"{f}|ddc"].astype(np.float32), X, v) > TAU).mean())
    rows.append(z)
    if len(tiles) < 24:
        t = np.concatenate([sq, own * ok[..., None]], 1); tiles.append(cv2.resize(np.clip(t, 0, 1), (300, 150), interpolation=cv2.INTER_AREA))
    if (k + 1) % 20 == 0:
        print(f"\r  reference {k+1}/{len(R)}, compared {len(rows)} ", end="", flush=True)
print(f"\ncompared {len(rows)}; left out {why}")
if rows:
    with open(p("results", "reference_error.csv"), "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, list(rows[0])); w.writeheader(); w.writerows(rows)
    tiles += [np.ones_like(tiles[0])] * (-len(tiles) % 4)
    S = np.concatenate([np.concatenate(tiles[i:i + 4], 1) for i in range(0, len(tiles), 4)], 0)
    cv2.imencode(".jpg", np.round(255 * S[..., ::-1]).astype(np.uint8))[1].tofile(p("results", "reference_pairs.jpg"))
