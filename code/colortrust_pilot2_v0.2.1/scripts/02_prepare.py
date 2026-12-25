"""Photo selection, clean references, 512x512 colour squares, 128x128 reference ab maps. No colorizer is involved."""
import csv
import json
import os
import sys
import zipfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ct.common import area, cfg, decode, p, rgb2lab, square
from ct.refs import misfit, register, trim

C = cfg()


def chroma(rgb):
    ab = rgb2lab(area(rgb, 64))[..., 1:]
    return float(np.hypot(ab[..., 0], ab[..., 1]).mean())


def put(ds, pid, rgb, rows, **k):
    s, n = C["size_net"], C["size_map"]
    im = square(rgb, s)
    lab = rgb2lab(im)
    ok = (im.max(2) > 0.03) & (im.min(2) < 0.985)  # blown out or black: the scan holds no colour
    valid = area(ok.astype(np.float32), n) > 0.5
    if valid.mean() < 0.5:
        return False
    np.savez_compressed(p("prep", ds, pid + ".npz"), rgb=np.round(im * 255).astype(np.uint8), ab=area(lab[..., 1:], n).astype(np.float16), valid=valid)
    rows.append(dict(ds=ds, id=pid, **k))
    return True


def coco(rows, log):
    """The order is that of pilot 1, whose 1,000 photos all fall into the training part; tune, cal and test photos are new."""
    z = zipfile.ZipFile(p("raw", "val2017.zip"))
    names = sorted(x for x in z.namelist() if x.endswith(".jpg"))
    names = [names[i] for i in np.random.default_rng(C["seed"]).permutation(len(names))]
    roles = [r for r in ("train", "tune", "cal", "test") for _ in range(C["n_" + r])]
    k = gray = 0
    for nm in names:
        if k == len(roles):
            break
        im = decode(z.read(nm))
        if im is None or chroma(im) < C["min_chroma"]:
            gray += 1; continue
        pid = os.path.splitext(os.path.basename(nm))[0]
        k += put("coco", pid, im, rows, role=roles[k], group=pid)
        if k % 200 == 0:
            sys.stdout.write(f"\r  coco {k}/{len(roles)} "); sys.stdout.flush()
    print()
    log["coco"] = dict(used=k, skipped_low_colour=gray)
    if k < len(roles):
        sys.exit("not enough COCO photos")


def real(ds, use, rows, log):
    man = p("raw", ds, "manifest.csv")
    if not os.path.exists(man):
        log[ds] = "not downloaded"; return
    Q, n, qc = C["qc"], {"dev": 0, "new": 0}, []
    todo = list(csv.DictReader(open(man, encoding="utf-8")))
    for r in todo:
        role = r["role"]
        if role == "new" and n["new"] >= use:
            break
        im = decode(open(p("raw", ds, r["id"] + ".jpg"), "rb").read())
        q = dict(id=r["id"], role=role, shift_px="", misfit_px="", area_left="", cast="", verdict="")
        if ds == "prok":
            h, w = im.shape[:2]
            im, ok, sh = register(im)
            im, left = trim(im, ok)
            q.update(shift_px=round(sh, 2), area_left=round(left, 3))
            sq = square(im, C["size_net"]) if left > 0.2 else None
            mf = misfit(sq) if sq is not None else float("nan")
            q["misfit_px"] = round(mf, 2)
        else:  # slides: cut the mount
            h, w = im.shape[:2]
            im = im[int(.04 * h):h - int(.04 * h), int(.04 * w):w - int(.04 * w)]
            left, mf, sq = 1.0, 0.0, None
        if left <= 0.2:
            q["verdict"] = "area"; qc.append(q); continue
        ab = rgb2lab(area(im, 64))[..., 1:].reshape(-1, 2)
        cast = float(np.linalg.norm(np.median(ab, 0)))
        q["cast"] = round(cast, 1)
        bad = ("registration" if ds == "prok" and not mf <= Q["max_misfit_px"] else "area" if left < Q["min_area_left"]
               else "cast" if cast > Q["max_cast"] else "low colour" if chroma(im) < C["min_chroma"] else "")
        if not bad and not put(ds, r["id"], im, rows, role=role, group=r["group"]):
            bad = "no colour in scan"
        q["verdict"] = bad or "used"
        n[role] += not bad
        qc.append(q)
        if len(qc) % 20 == 0:
            sys.stdout.write(f"\r  {ds} checked {len(qc)}, used {n['dev']+n['new']} "); sys.stdout.flush()
    print()
    with open(p("results", f"quality_{ds}.csv"), "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, list(qc[0])); w.writeheader(); w.writerows(qc)
    v = [q["verdict"] for q in qc]
    log[ds] = dict(used=dict(n), verdicts={k: v.count(k) for k in sorted(set(v))})


def sheet(ds, role, rows):
    R = [r for r in rows if r["ds"] == ds and r["role"] == role]
    if not R:
        return
    t, c = 112, 16
    S = np.full(((len(R) + c - 1) // c * (t + 14), c * t, 3), 255, np.uint8)
    for i, r in enumerate(R):
        y, x = i // c * (t + 14), i % c * t
        S[y:y + t, x:x + t] = cv2.resize(np.load(p("prep", ds, r["id"] + ".npz"))["rgb"], (t, t), interpolation=cv2.INTER_AREA)
        cv2.putText(S, r["id"][-7:], (x + 2, y + t + 11), 0, 0.36, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imencode(".jpg", S[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tofile(p("results", f"contact_{ds}_{role}.jpg"))


if __name__ == "__main__":
    if os.path.exists(p("prep", "photos.json")):
        print("photos already prepared"); sys.exit()
    rows, log = [], {}
    coco(rows, log)
    real("prok", C["n_prok_new_use"], rows, log)
    real("fsa", C["n_fsa_use"], rows, log)
    for ds, role in (("prok", "dev"), ("prok", "new"), ("fsa", "new")):
        sheet(ds, role, rows)
    json.dump(log, open(p("results", "selection_log.json"), "w"), indent=1)
    if sum(r["ds"] == "prok" and r["role"] == "new" for r in rows) < 60 and not os.environ.get("CT_TEST"):
        sys.exit("Fewer than 60 new Prokudin-Gorskii photos passed the quality check. Send work/results/quality_prok.csv to Claude.")
    json.dump(rows, open(p("prep", "photos.json"), "w", encoding="utf-8"))
    print(json.dumps(log, indent=1))
