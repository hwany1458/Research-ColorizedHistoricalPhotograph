"""Checks without GPU, downloads or weights: statistics, reference clean-up, and every step on made-up photos."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import zipfile

import cv2
import numpy as np

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, R)
PASS = []


def stat_check():
    from ct.stats import calibrate, density_ratio, risk
    rng = np.random.default_rng(0)
    gr, al, de = np.linspace(0.02, 1, 50), 0.10, 0.10

    def photos(n, mean=0.0):  # a visible feature f drives the error level; the target has more difficult photos
        f = rng.normal(mean, 1, n)
        a = rng.gamma(4, 0.25, n) * np.exp(0.45 * f)
        T = np.clip(gr + rng.normal(0, 0.08, (n, 1)), 0, 1)
        return T, T * np.clip((0.02 + 0.45 * gr ** 2) * a[:, None], 0, 1), np.c_[f, rng.normal(size=n)]
    Tb, Wb, _ = photos(200000)
    for n in (400, 130):
        T_ = [photos(n) for _ in range(800)]
        o = np.mean([risk(Tb, Wb, calibrate(T, W, al, de))[0] > al for T, W, _ in T_])
        print(f"  same population, n={n}: promise broken in {100*o:.1f}% of trials (allowed about 10%)"); assert o < 0.14
    Tt, Wt, _ = photos(200000, 0.8)
    plain, wtd = [], []
    for _ in range(300):
        T, W, F = photos(400); Ft = photos(130, 0.8)[2]
        plain.append(risk(Tt, Wt, calibrate(T, W, al, de))[0] > al)
        wtd.append(risk(Tt, Wt, calibrate(T, W, al, de, ratio=density_ratio(F, Ft)))[0] > al)
    print(f"  shifted population: broken in {100*np.mean(plain):.0f}% without and {100*np.mean(wtd):.0f}% with estimated weights")
    assert np.mean(wtd) < 0.5 * np.mean(plain)


def scene(rng, h, w):
    from ct.models import Mock
    g = np.full((h, w), rng.uniform(0.2, 0.5), np.float32)
    odd = np.zeros((h, w, 2), np.float32)
    for _ in range(14):
        c, r, v = (int(rng.integers(w)), int(rng.integers(h))), int(rng.integers(15, 70)), float(rng.uniform(0.15, 0.85))
        cv2.circle(g, c, r, v, -1)
        cv2.circle(odd, c, r, tuple(map(float, rng.normal(0, 45, 2) * (v > 0.5))), -1)
    g = cv2.GaussianBlur(g, (0, 0), 1)
    lab = np.dstack([100 * np.clip(g + 0.05, 0, 1), Mock.truth(g) + cv2.GaussianBlur(odd, (0, 0), 2)]).astype(np.float32)
    return np.round(255 * np.clip(cv2.cvtColor(lab, cv2.COLOR_Lab2BGR), 0, 1)).astype(np.uint8)


def plates(im, rng, shift=6):
    """Break a photo the way a composite is broken: moved R and B plates, coloured bands at the borders."""
    h, w = im.shape[:2]
    out = im.copy()
    for c in (0, 2):
        M = np.float32([[1 + rng.uniform(-.003, .003), rng.uniform(-.003, .003), rng.uniform(-shift, shift)],
                        [rng.uniform(-.003, .003), 1 + rng.uniform(-.003, .003), rng.uniform(-shift, shift)]])
        out[..., c] = cv2.warpAffine(im[..., c], M, (w, h), borderMode=cv2.BORDER_REFLECT)
        b = int(rng.integers(int(.06 * h), int(.13 * h)))
        out[-b:, :, c] = int(rng.integers(0, 40))
    return out


def refs_check():
    from ct.refs import misfit, register, trim
    from ct.common import square
    rng = np.random.default_rng(3)
    a, b, left = [], [], []
    for _ in range(8):
        x = plates(scene(rng, 620, 640), rng)[..., ::-1].astype(np.float32) / 255
        y, ok, sh = register(x); z, l = trim(y, ok)
        a.append(misfit(square(x[60:-90, 40:-40], 512))); b.append(misfit(square(z, 512))); left.append(l)
        assert z[-4:].mean((0, 1)).min() > 0.05, "a coloured band is left"
    print(f"  plate offset {np.median(a):.1f} -> {np.median(b):.1f} px, area kept {100*np.mean(left):.0f}%"); assert np.median(b) < np.median(a) / 3


def pipeline():
    tmp = tempfile.mkdtemp()
    c = json.load(open(os.path.join(R, "config.json")))
    c.update(n_train=60, n_tune=16, n_cal=120, n_test=30, n_prok_dev=45, n_prok_new_use=60, n_fsa_use=20, qc=dict(max_misfit_px=99, min_area_left=0.4, max_cast=999), bootstrap=200, size_net=128, size_map=64,
             predictor=dict(epochs=4, batch=16, lr=0.001), diffusion=dict(samples=3, steps=2, guidance=1.0, map=32))
    json.dump(c, open(os.path.join(tmp, "c.json"), "w"))
    env = {**os.environ, "CT_WORK": tmp, "CT_CONFIG": os.path.join(tmp, "c.json"), "CT_TEST": "1"}
    rng = np.random.default_rng(0)
    os.makedirs(os.path.join(tmp, "raw"))
    with zipfile.ZipFile(os.path.join(tmp, "raw", "val2017.zip"), "w") as z:
        for i in range(240):
            z.writestr(f"val2017/{i:012d}.jpg", cv2.imencode(".jpg", scene(rng, 200, 260))[1].tobytes())
    for ds, n in (("prok", 115), ("fsa", 24)):
        os.makedirs(os.path.join(tmp, "raw", ds))
        with open(os.path.join(tmp, "raw", ds, "manifest.csv"), "w", encoding="utf-8") as f:
            f.write("id,group,url,role\n")
            for i in range(n):
                f.write(f"{ds}{i},g{i//3},http://x,{'dev' if ds == 'prok' and i < 45 else 'new'}\n")
                im = plates(scene(rng, 420, 430), rng, 4) if ds == "prok" else scene(rng, 260, 380)
                cv2.imencode(".jpg", im)[1].tofile(os.path.join(tmp, "raw", ds, f"{ds}{i}.jpg"))
    for s in (["02_prepare.py"], ["03_colorize.py", "--mock", "--shard", "0/2"], ["03_colorize.py", "--mock", "--shard", "1/2"], ["04_diffusion.py", "--mock"],
              ["05_predictor.py", "--device", "cpu", "--small"], ["06_analyze.py"]):
        r = subprocess.run([sys.executable, os.path.join(R, "scripts", s[0]), *s[1:]], env=env, capture_output=True, text=True, encoding="utf-8")
        assert r.returncode == 0, s[0] + "\n" + r.stdout[-1500:] + r.stderr[-3000:]
        if "--keep" in sys.argv:
            print("   ", s[0], "ok;", r.stdout.strip().splitlines()[-1][:100])
    d = json.load(open(os.path.join(tmp, "results", "summary.json")))
    print("  made-up photos give:", d["gate"]["decision"]); assert d["gate"]["diffusion_used"] and d["counts"]["new:blue"] >= 40, d["counts"]
    print("  kept in " + tmp if "--keep" in sys.argv else shutil.rmtree(tmp) or "  files removed")


if __name__ == "__main__":
    os.environ["PYTHONIOENCODING"] = "utf-8"; os.environ["PYTHONUTF8"] = "1"
    print("1) statistics"); stat_check()
    print("2) reference clean-up"); refs_check()
    print("3) all steps on made-up photos"); pipeline()
    print("ALL TESTS PASSED")
