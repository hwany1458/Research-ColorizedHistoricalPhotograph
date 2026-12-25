"""Choice of photos, clean references, roles. No colorizer output is used here.

prok: new photos only -> 'cal' (sets the thresholds) and 'test' (used once). Blocks of neighbouring plate numbers and photos of one
scene stay together. fsa: 'a' and 'b' halves. coco: 'cal' and 'test', none seen in the pilots."""
import csv
import json
import os
import sys
import zipfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ct import scenes
from ct.common import ROOT, ab_of, area, cfg, decode, old_file, p, reuse, square
from ct.refs import damage, misfit, register, trim, trim_frame

C = cfg(); Q = C["qc"]
SEEN = json.load(open(os.path.join(ROOT, "data", "seen.json"), encoding="utf-8"))
RNG = np.random.default_rng(C["seed"] + 7)


def chroma(rgb):
    return float(np.linalg.norm(ab_of(area(rgb, 64)), axis=-1).mean())


def put(ds, pid, rgb):
    """-> '' when the photo is stored, else the reason why not"""
    s, n = C["size_net"], C["size_map"]
    im = square(rgb, s)
    ok = (im.max(2) > 0.03) & (im.min(2) < 0.985)  # blown out or black: the scan holds no colour
    ab = area(ab_of(im), n)
    valid = area(ok.astype(np.float32), n) > 0.5
    bad, share = damage(ab, Q["damage_chroma"])
    if ds != "coco":
        if share > Q["max_damage"]:
            return "damage"
        valid &= ~bad
    if valid.mean() < 0.5:
        return "no colour in scan"
    np.savez_compressed(p("prep", ds, pid + ".npz"), rgb=np.round(im * 255).astype(np.uint8), ab=ab.astype(np.float16), valid=valid)
    return ""


def coco(log):
    z = zipfile.ZipFile(p("raw", "val2017.zip"))
    names = sorted(x for x in z.namelist() if x.endswith(".jpg"))
    names = [names[i] for i in np.random.default_rng(C["coco_order_seed"]).permutation(len(names))][SEEN["coco_skip"] if not os.environ.get("CT_TEST") else 0:]
    roles, rows = ["cal"] * C["n_coco_cal"] + ["test"] * C["n_coco_test"], []
    for nm in names:
        if len(rows) == len(roles):
            break
        im, pid = decode(z.read(nm)), os.path.splitext(os.path.basename(nm))[0]
        if im is None or chroma(im) < C["min_chroma"] or put("coco", pid, im):
            continue
        k = len(rows)
        rows.append(dict(ds="coco", id=pid, role=roles[k], group=pid, aged=C["n_coco_cal"] <= k < C["n_coco_cal"] + C["n_coco_aged"]))
        if (k + 1) % 200 == 0:
            print(f"\r  coco {k+1}/{len(roles)} ", end="", flush=True)
    print()
    log["coco"] = len(rows)
    if len(rows) < len(roles):
        sys.exit("not enough COCO photos")
    return rows


def check(ds, log):
    """Quality rules fixed in config.json; the result of every photo is written to quality_<ds>.csv and kept if the run is stopped."""
    todo = [r["id"] for r in csv.DictReader(open(p("raw", ds, "manifest.csv"), encoding="utf-8"))]
    f, qc = p("results", f"quality_{ds}.csv"), []
    cache = p("prep", f"check_{ds}.jsonl")
    if os.path.exists(cache):
        qc = [json.loads(x) for x in open(cache, encoding="utf-8") if x.strip().endswith("}")]
    have = {q["id"] for q in qc}
    with open(cache, "a", encoding="utf-8") as h:
        for k, pid in enumerate(todo):
            if pid in have:
                continue
            im = decode(open(p("raw", ds, pid + ".jpg"), "rb").read())
            q = dict(id=pid, shift_px="", misfit_px="", area_left="", cast="", damage="", verdict="")
            left = 1.0
            if ds == "prok":
                im, ok, sh = register(im)
                im, left = trim(im, ok)
                mf = misfit(square(im, C["size_net"])) if left > 0.2 else float("nan")
                q.update(shift_px=round(sh, 2), misfit_px=round(mf, 2), area_left=round(left, 3))
            else:  # slides: cut the mount
                a, b = im.shape[:2]
                im = trim_frame(im[int(.04 * a):a - int(.04 * a), int(.04 * b):b - int(.04 * b)])
                q["area_left"] = round(im.shape[0] * im.shape[1] / (a * b), 3)
            if left <= 0.2:
                bad = "area"
            else:
                ab = ab_of(area(im, 64)).reshape(-1, 2)
                cast = float(np.linalg.norm(np.median(ab, 0)))
                q.update(cast=round(cast, 1), damage=round(damage(ab_of(area(im, C["size_map"])), Q["damage_chroma"])[1], 4))
                bad = ("registration" if ds == "prok" and not mf <= Q["max_misfit_px"] else "area" if left < Q["min_area_left"]
                       else "cast" if cast > Q["max_cast"] else "low colour" if chroma(im) < C["min_chroma"] else "") or put(ds, pid, im)
            q["verdict"] = bad or "used"
            qc.append(q); h.write(json.dumps(q) + "\n"); h.flush()
            if (k + 1) % 20 == 0:
                print(f"\r  {ds} checked {k+1}/{len(todo)}, passed {sum(x['verdict'] == 'used' for x in qc)} ", end="", flush=True)
    print()
    order = {pid: i for i, pid in enumerate(todo)}
    qc = sorted((q for q in qc if q["id"] in order), key=lambda q: order[q["id"]])
    with open(f, "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, list(qc[0])); w.writeheader(); w.writerows(qc)
    v = [q["verdict"] for q in qc]
    log[ds] = {k: v.count(k) for k in sorted(set(v))}
    return [q["id"] for q in qc if q["verdict"] == "used"]


def rgb_of(ds, pid):
    return np.load(p("prep", ds, pid + ".npz"))["rgb"]


def prok(ids, log):
    dev = []
    for pid in SEEN["prok_used"]:  # photos of the pilots, only to drop new photos of the same scenes
        f = old_file(f"work/prep/prok/{pid}.npz")
        if f:
            dev.append((pid, np.load(f)["rgb"]))
    num = lambda x: int(x[-5:]) - 20000 if x[-5:].isdigit() else int("".join(c for c in x if c.isdigit()))
    names = [d[0] for d in dev] + ids
    D = [scenes.describe(x) for _, x in dev] + [scenes.describe(rgb_of("prok", i)) for i in ids]
    L = scenes.pairs([num(x) for x in names], D)
    n0 = len(dev)
    lost = {j for i, j in L if i < n0 <= j}
    keep = [k for k in range(n0, len(names)) if k not in lost]
    pos = {k: i for i, k in enumerate(keep)}
    ids = [names[k] for k in keep]
    links = [(pos[i], pos[j]) for i, j in L if i in pos and j in pos]
    grp = scenes.union([num(i) // C["block"] for i in ids], links)
    log["scenes"] = dict(pilot_photos_compared=n0, same_scene_as_pilot=len(lost), same_scene_pairs=len(links), pairs=[[ids[i], ids[j]] for i, j in links], blocks=len(set(grp)))
    order = RNG.permutation(sorted(set(grp)))
    role, n = {}, 0
    for g in order:  # whole blocks: first the calibration part, then the test part
        role[g] = "cal" if n < C["n_prok_cal"] else "test"
        n += grp.count(g) if role[g] == "cal" else 0
    rows = [dict(ds="prok", id=i, role=role[g], group=f"p{g}") for i, g in zip(ids, grp)]
    test = [r for r in rows if r["role"] == "test"]
    for k in RNG.permutation(len(test))[C["n_prok_test_max"]:]:
        test[k]["role"] = "spare"
    rows = [r for r in rows if r["role"] != "spare"]
    test = [r for r in rows if r["role"] == "test"]
    for k in RNG.permutation(len(test))[:C["n_plates"]]:
        test[k]["plate"] = True
    log["prok_roles"] = dict(cal=sum(r["role"] == "cal" for r in rows), test=len(test))
    if log["prok_roles"]["cal"] < C["n_prok_cal_min"] or len(test) < C["n_prok_test_min"]:
        json.dump(log, open(p("results", "selection_log.json"), "w"), indent=1)
        sys.exit(f"Too few Prokudin-Gorskii photos passed: {log['prok_roles']}. Send work/results/quality_prok.csv to Claude.")
    return rows


def fsa(ids, log):
    ids = ids[:C["n_fsa"]]
    g = [int("".join(c for c in i[3:] if c.isdigit())[-5:]) // C["block"] for i in ids]
    half = {b: "ab"[k % 2] for k, b in enumerate(RNG.permutation(sorted(set(g))))}
    log["fsa_roles"] = {h: sum(half[b] == h for b in g) for h in "ab"}
    return [dict(ds="fsa", id=i, role=half[b], group=f"f{b}") for i, b in zip(ids, g)]


def sheet(name, R):
    t, c = 100, 18
    S = np.full(((len(R) + c - 1) // c * (t + 13), c * t, 3), 255, np.uint8)
    for i, r in enumerate(R):
        y, x = i // c * (t + 13), i % c * t
        q = np.load(p("prep", r["ds"], r["id"] + ".npz"))
        im = cv2.resize(q["rgb"], (t, t), interpolation=cv2.INTER_AREA)
        im[cv2.resize(q["valid"].astype(np.uint8), (t, t), interpolation=cv2.INTER_NEAREST) == 0] = 128
        S[y:y + t, x:x + t] = im
        cv2.putText(S, r["id"][-6:], (x + 2, y + t + 10), 0, 0.34, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imencode(".jpg", S[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tofile(p("results", f"contact_{name}.jpg"))


if __name__ == "__main__":
    if os.path.exists(p("prep", "photos.json")):
        print("photos already prepared"); sys.exit()
    log = {}
    R = prok(check("prok", log), log)
    F = fsa(check("fsa", log), log)
    K = coco(log)
    for n, x in (("prok_cal", [r for r in R if r["role"] == "cal"]), ("prok_test", [r for r in R if r["role"] == "test"]), ("fsa", F)):
        sheet(n, x)
    json.dump(log, open(p("results", "selection_log.json"), "w"), indent=1)
    json.dump(R + F + K, open(p("prep", "photos.json"), "w", encoding="utf-8"))
    log["scenes"].pop("pairs")
    print(json.dumps(log, indent=1))
