"""Downloads, the FSA/OWI photos that no earlier run has used, and the fixed design. No colorizer output of a new photo is used here."""
import csv
import datetime
import hashlib
import json
import os
import shutil
import sys
import time
import zipfile

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ct import scenes
from ct.common import ab_of, area, decode, fetch, fetch_file, p, square
from ct.ctx import C, MAIN, MW, R, SEEN, X, main_rows, mw
from ct.refs import damage, trim_frame

Q, TEST = C["qc"], bool(os.environ.get("CT_TEST"))
FILE = p("FREEZE_EXTRA.json") if TEST else os.path.join(R, "FREEZE_EXTRA.json")


def sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as x:
        for b in iter(lambda: x.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def state():
    f = [os.environ.get("CT_XCONFIG", os.path.join(R, "config.json")), p("prep", "photos.json"), p("prep", "modern.json")]
    for d in ("ct", "scripts"):
        f += [os.path.join(R, d, x) for x in sorted(os.listdir(os.path.join(R, d))) if x.endswith(".py")]
    return {os.path.basename(x): sha(x) for x in f}


def download():
    if TEST:
        return
    free = shutil.disk_usage(R).free / 1e9
    if free < 20 and not os.path.exists(p("raw", "val2014.zip")):
        sys.exit(f"디스크 여유 공간이 {free:.0f} GB입니다. 20 GB 이상 비운 뒤 다시 실행하세요.")
    fetch_file(["https://github.com/facefusion/facefusion-assets/releases/download/models-3.0.0/deoldify_stable.onnx"], p("weights", "deoldify_stable.onnx"),
               "b1623cecd1bace5966d0364b86920e9a1421a7fd0f55d63604e359e9ab9c4824")
    fetch_file(["http://images.cocodataset.org/zips/val2014.zip"], p("raw", "val2014.zip"), min_bytes=6_000_000_000)
    man = p("raw", "fsa", "manifest.csv")
    if os.path.exists(man):
        return
    seen = np.array(SEEN["fsa_checked"]); old = mw("raw", "fsa")
    tried = {int("".join(c for c in x.split(".")[0][5:] if c.isdigit())[-5:]) for x in os.listdir(old) if x.endswith((".jpg", ".none"))}
    nums = [k for k in range(33849, 35480) if np.abs(seen - k).min() >= 2 and k not in tried]
    print(f"  FSA/OWI numbers not tried before: {len(nums)}"); rows = []
    for i, k in enumerate(nums):
        pid = f"fsac1a{k}"; f, gone = p("raw", "fsa", pid + ".jpg"), p("raw", "fsa", pid + ".none")
        url = f"https://tile.loc.gov/storage-services/service/pnp/fsac/1a{k//1000*1000:05d}/1a{k//100*100:05d}/1a{k:05d}v.jpg"
        if os.path.exists(gone):
            continue
        if not os.path.exists(f):
            b = fetch(url); time.sleep(1.2)  # be polite to loc.gov
            if b is None or decode(b) is None:
                open(gone, "w").close(); continue
            with open(f + ".part", "wb") as h:
                h.write(b)
            os.replace(f + ".part", f)
        rows.append(dict(id=pid, url=url)); print(f"\r  fsa: {len(rows)} photos, {i+1}/{len(nums)} numbers ", end="", flush=True)
    print()
    with open(man, "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, ["id", "url"]); w.writeheader(); w.writerows(rows)


def photo(pid):
    """Same rules as in the main study."""
    im = decode(open(p("raw", "fsa", pid + ".jpg"), "rb").read()); a, b = im.shape[:2]
    im = trim_frame(im[int(.04 * a):a - int(.04 * a), int(.04 * b):b - int(.04 * b)]); left = im.shape[0] * im.shape[1] / (a * b)
    ab = ab_of(area(im, 64)).reshape(-1, 2); cast = float(np.linalg.norm(np.median(ab, 0))); chroma = float(np.linalg.norm(ab, axis=-1).mean())
    q = dict(id=pid, area_left=round(left, 3), cast=round(cast, 1), chroma=round(chroma, 1))
    if left < Q["min_area_left"] or cast > Q["max_cast"] or chroma < C["min_chroma"]:
        return dict(q, verdict="area" if left < Q["min_area_left"] else "cast" if cast > Q["max_cast"] else "low colour")
    s, n = C["size_net"], C["size_map"]; sq = square(im, s); m = area(ab_of(sq), n)
    valid = area(((sq.max(2) > 0.03) & (sq.min(2) < 0.985)).astype(np.float32), n) > 0.5; bad, share = damage(m, Q["damage_chroma"]); valid &= ~bad
    if share > Q["max_damage"] or valid.mean() < 0.5:
        return dict(q, verdict="damage" if share > Q["max_damage"] else "no colour in scan")
    np.savez_compressed(p("prep", "fsa", pid + ".npz"), rgb=np.round(sq * 255).astype(np.uint8), ab=m.astype(np.float16), valid=valid)
    return dict(q, verdict="used")


def prepare():
    qc = []
    for r in csv.DictReader(open(p("raw", "fsa", "manifest.csv"), encoding="utf-8")):
        qc.append(photo(r["id"])); print(f"\r  checked {len(qc)}, passed {sum(q['verdict'] == 'used' for q in qc)} ", end="", flush=True)
    print()
    num = lambda i: int("".join(c for c in i[5:] if c.isdigit())[-5:])
    old = [r["id"] for r in main_rows() if r["ds"] == "fsa"]; new = [q["id"] for q in qc if q["verdict"] == "used"]
    D = [scenes.describe(np.load(mw("prep", "fsa", i + ".npz"))["rgb"]) for i in old] + [scenes.describe(np.load(p("prep", "fsa", i + ".npz"))["rgb"]) for i in new]
    L = scenes.pairs([num(i) for i in old + new], D); n0 = len(old)
    lost = {j for i, j in L if i < n0 <= j}; keep = [k for k in range(len(new)) if k + n0 not in lost]; pos = {k + n0: i for i, k in enumerate(keep)}
    ids = [new[k] for k in keep]; grp = scenes.union([num(i) // C["block"] for i in ids], [(pos[i], pos[j]) for i, j in L if i in pos and j in pos])
    for q in qc:
        if q["verdict"] == "used" and q["id"] not in ids:
            q["verdict"] = "same scene as a photo of the main study"
    with open(p("results", "quality_fsa_new.csv"), "w", newline="", encoding="utf-8") as h:
        w = csv.DictWriter(h, list(qc[0])); w.writeheader(); w.writerows(qc)
    v = [q["verdict"] for q in qc]; print("  ", {k: v.count(k) for k in sorted(set(v))}, "groups", len(set(grp)))
    if len(ids) < X["n_fsa_min"]:
        sys.exit(f"새 FSA/OWI 사진이 {len(ids)}장뿐입니다. 이 화면을 Claude에게 보내 주세요.")
    t, c = 100, 18; S = np.full(((len(ids) + c - 1) // c * (t + 13), c * t, 3), 255, np.uint8)
    for i, pid in enumerate(ids):
        y, x = i // c * (t + 13), i % c * t
        S[y:y + t, x:x + t] = cv2.resize(np.load(p("prep", "fsa", pid + ".npz"))["rgb"], (t, t), interpolation=cv2.INTER_AREA)
        cv2.putText(S, pid[-6:], (x + 2, y + t + 10), 0, 0.34, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imencode(".jpg", S[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 80])[1].tofile(p("results", "contact_fsa_new.jpg"))
    # modern photos: COCO val2014 without any picture of val2017, which the pilots and the main study drew from
    z17 = {x[-16:-4] for x in zipfile.ZipFile(mw("raw", "val2017.zip")).namelist() if x.endswith(".jpg")}
    z = sorted(x for x in zipfile.ZipFile(p("raw", "val2014.zip")).namelist() if x.endswith(".jpg") and x[-16:-4] not in z17)
    z = [z[i] for i in np.random.default_rng(X["seed"]).permutation(len(z))]; print(f"  modern photos to draw from: {len(z)}")
    json.dump(z, open(p("prep", "modern.json"), "w"))
    json.dump([dict(ds="fsa", id=i, role="new", group=f"n{g}") for i, g in zip(ids, grp)], open(p("prep", "photos.json"), "w"))


HYP = {"order": "E1 to E5 in this order; after the first failure the rest is exploratory. Wrong pixel: Lab colour error above 20 after the tint of the photo is matched. 95% bootstrap interval over groups of photos.",
       "E1": "new FSA/OWI photos, panchromatic: DDColor at strength 0.55 has fewer wrong pixels than gray",
       "E2": "new FSA/OWI photos, panchromatic: DDColor at strength 0.55 has fewer wrong pixels than DDColor as it comes",
       "E3": "panchromatic: FLUX.2 at strength 0.35 has fewer wrong pixels than gray on the new FSA/OWI photos AND on the Prokudin-Gorskii calibration photos, which FLUX.2 has never been run on",
       "E4": "blue-sensitive: DDColor at 0.55 (new FSA/OWI) and FLUX.2 at 0.35 (new FSA/OWI and Prokudin-Gorskii calibration photos) all have fewer wrong pixels than gray",
       "E5": "new FSA/OWI photos, panchromatic: strength that falls with the predicted chance of error has fewer wrong pixels than one strength for all pixels (DDColor)"}

if __name__ == "__main__":
    if os.path.exists(FILE):
        F, now = json.load(open(FILE, encoding="utf-8")), state(); diff = sorted(k for k in set(F["sha256"]) | set(now) if F["sha256"].get(k) != now.get(k))
        sys.exit(f"설계를 고정한 뒤 바뀐 파일이 있습니다: {diff}. 이 화면을 Claude에게 보내 주세요." if diff else print("설계 고정 상태 그대로:", F["fixed_at"]))
    if not TEST:
        G = json.load(open(os.path.join(MAIN, "FREEZE.json"), encoding="utf-8"))["sha256"]
        if G["photos.json"] != sha(mw("prep", "photos.json")):
            sys.exit("본 실험의 사진 목록이 바뀌었습니다. 이 화면을 Claude에게 보내 주세요.")
    print("main study:", MAIN); download(); prepare()
    json.dump(dict(version=X["version"], fixed_at=datetime.datetime.now().astimezone().isoformat(timespec="seconds"), config=X, hypotheses=HYP, sha256=state()), open(FILE, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("design fixed:", FILE)
