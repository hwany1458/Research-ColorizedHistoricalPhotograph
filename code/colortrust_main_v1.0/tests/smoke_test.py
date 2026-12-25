"""Runs every step on made-up photos with stand-in models (CPU, some minutes):  python tests/smoke_test.py [--keep]"""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile

import cv2
import numpy as np

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, R)
from ct.models import Mock
from ct.stats import Boot, calibrate, risk


def scene(rng, h, w):
    """Smooth made-up scene whose colour mostly follows the rule that the stand-in models know."""
    g = np.full((h, w), rng.uniform(0.2, 0.5), np.float32)
    for _ in range(25):
        x, y, a, b = rng.integers(0, w), rng.integers(0, h), rng.integers(8, w // 3), rng.integers(8, h // 3)
        g[y:y + b, x:x + a] = rng.uniform(0.05, 0.95)
    g = cv2.GaussianBlur(g, (0, 0), 1.2) + rng.normal(0, 0.01, (h, w)).astype(np.float32)
    ab = Mock.truth(np.clip(g, 0, 1)) + cv2.resize(rng.normal(0, 12, (5, 5, 2)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC) + rng.normal(0, 4, 2)
    lab = np.dstack([np.clip(g, 0, 1) * 90 + 5, ab]).astype(np.float32)
    return np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB), 0, 1)


def write(f, im):
    os.makedirs(os.path.dirname(f), exist_ok=True)
    cv2.imencode(".jpg", np.round(255 * (im[..., ::-1] if im.ndim == 3 else im)).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].tofile(f)


def negative(im, rng):
    """Three frames, blue on top, each shifted a little inside a dark border"""
    h, w = im.shape[:2]; out = []
    for c in (2, 1, 0):
        z = np.full((h + 40, w + 40), 0.02, np.float32); y, x = 20 + rng.integers(-6, 7, 2); z[y:y + h, x:x + w] = im[..., c]; out.append(z)
    return np.concatenate(out)


def stat_check():
    rng = np.random.default_rng(0); bad = 0
    for _ in range(300):
        e = np.clip(rng.beta(1, 7, 300)[:, None] * np.linspace(0.3, 1.6, 40), 0, 1); T = np.tile(np.linspace(0.05, 1, 40), (300, 1)); k = calibrate(T, T * e, 0.1, 0.1)
        bad += k >= 0 and np.linspace(0.3, 1.6, 40)[k] / 8 > 0.1
    print(f"  promise broken in {bad/3:.1f}% of trials (allowed about 10%)"); assert bad / 300 < 0.15
    hit = 0
    for i in range(300):
        g = np.repeat(np.arange(50), 8); x = 0.5 + rng.normal(0, 0.3, 50)[g] + rng.normal(0, 0.5, 400); lo, hi = Boot(g, 1000, i).ratio(x)[1:]; hit += lo < 0.5 < hi
    print(f"  95% interval holds the true value in {hit/3:.0f}% of trials"); assert 0.89 < hit / 300 < 0.985


def pipeline():
    tmp = tempfile.mkdtemp(); c = json.load(open(os.path.join(R, "config.json")))
    c.update(size_net=256, size_map=64, n_prok_cal=60, n_prok_cal_min=40, n_prok_test_max=60, n_prok_test_min=30, n_fsa=40, n_coco_cal=60, n_coco_test=40, n_coco_aged=20, n_plates=12, bootstrap=500, size_curve=[30, 50], size_repeats=20)
    c["qc"].update(max_misfit_px=99, min_area_left=0.4, max_cast=999); c["sd"].update(samples=3, map=32)
    json.dump(c, open(os.path.join(tmp, "c.json"), "w"))
    W = os.path.join(tmp, "weights"); os.makedirs(W)
    env = {**os.environ, "CT_WORK": tmp, "CT_CONFIG": os.path.join(tmp, "c.json"), "CT_TEST": "1", "CT_OLD": os.path.join(tmp, "none"), "CT_WEIGHTS": W}
    rng = np.random.default_rng(0)
    import torch
    from ct.net import Net
    torch.manual_seed(0); torch.save(Net(3, pretrained=False, small=True).state_dict(), os.path.join(W, "error_predictor.pt"))
    os.makedirs(os.path.join(tmp, "raw"))
    with zipfile.ZipFile(os.path.join(tmp, "raw", "val2017.zip"), "w") as z:
        for i in range(120):
            z.writestr(f"val2017/{i:012d}.jpg", cv2.imencode(".jpg", (255 * scene(rng, 200, 260)[..., ::-1]).astype(np.uint8))[1].tobytes())
    nums = [n for n in range(100, 1900) if n % 20 < 3][:150]; P = []
    for k, n in enumerate(nums):
        im = scene(rng, 300, 300) if k % 25 != 1 else np.clip(P[-1] * 0.97 + 0.01, 0, 1)  # some repeated exposures
        P.append(im); write(os.path.join(tmp, "raw", "prok", f"prokc{20000+n}.jpg"), im); write(os.path.join(tmp, "raw", "plates", f"prok{n:05d}.jpg"), negative(im, rng))
    for i in range(45):
        im = np.zeros((280, 400, 3), np.float32); im[14:-14, 18:-18] = scene(rng, 252, 364); write(os.path.join(tmp, "raw", "fsa", f"fsac1a{34000+7*i}.jpg"), im)
    for d in ("prok", "plates", "fsa"):
        with open(os.path.join(tmp, "raw", d, "manifest.csv"), "w") as f:
            f.write("id,url\n" + "".join(f"{x[:-4]},x\n" for x in sorted(os.listdir(os.path.join(tmp, "raw", d))) if x.endswith(".jpg")))
    for s in (["02_prepare.py"], ["03_freeze.py", "--mock"], ["03_freeze.py", "--check"], ["04_colorize.py", "--mock", "--shard", "0/2"], ["04_colorize.py", "--mock", "--shard", "1/2"], ["05_generate.py", "--model", "sd", "--mock"],
              ["05_generate.py", "--model", "flux", "--mock"], ["06_predict.py", "--device", "cpu", "--small"], ["07_reference.py"], ["08_analyze.py"]):
        r = subprocess.run([sys.executable, os.path.join(R, "scripts", s[0]), *s[1:]], env=env, capture_output=True, text=True, encoding="utf-8")
        assert r.returncode == 0, s[0] + "\n" + r.stdout[-1500:] + r.stderr[-3000:]
        print("   ", " ".join(s), "ok;", (r.stdout.strip().splitlines() or ["-"])[-1][:110], flush=True)
    d = json.load(open(os.path.join(tmp, "results", "summary.json")))
    print("  hypotheses on made-up photos:", {k: v["status"] for k, v in d["hypotheses"].items()}, "| reference:", d["reference"] and round(d["reference"]["mean"][0], 1))
    log = json.load(open(os.path.join(tmp, "results", "selection_log.json"))); assert log["scenes"]["same_scene_pairs"] >= 3, log["scenes"]
    rows = {r["id"]: r for r in json.load(open(os.path.join(tmp, "prep", "photos.json")))}
    assert all(rows[a]["role"] == rows[b]["role"] for a, b in log["scenes"]["pairs"] if a in rows and b in rows)
    c["alpha"] = 0.2; json.dump(c, open(os.path.join(tmp, "c.json"), "w"))
    r = subprocess.run([sys.executable, os.path.join(R, "scripts", "03_freeze.py"), "--check"], env=env, capture_output=True, text=True, encoding="utf-8"); assert r.returncode != 0; print("  a changed setting is noticed:", r.stderr.strip()[:90])
    print("  kept in " + tmp if "--keep" in sys.argv else shutil.rmtree(tmp) or "  files removed")


if __name__ == "__main__":
    os.environ["PYTHONIOENCODING"] = "utf-8"; os.environ["PYTHONUTF8"] = "1"
    print("1) statistics"); stat_check()
    print("2) all steps on made-up photos"); pipeline()
    print("ALL TESTS PASSED")
