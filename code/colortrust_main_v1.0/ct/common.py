"""Shared helpers: paths, config, image and Lab conversion."""
import hashlib
import json
import os
import sys
import time
import urllib.request

import cv2
import numpy as np

cv2.setNumThreads(1)
for _s in (sys.stdout, sys.stderr):  # a Korean Windows log file (cp949) cannot hold every character we print
    if hasattr(_s, "reconfigure"):
        _s.reconfigure(errors="replace")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WORK = os.environ.get("CT_WORK", os.path.join(ROOT, "work"))
UA = {"User-Agent": "colortrust-main/1.0 (academic research; python-urllib)"}


def cfg():
    with open(os.environ.get("CT_CONFIG", os.path.join(ROOT, "config.json")), encoding="utf-8") as f:
        return json.load(f)


def p(*a):
    path = os.path.join(WORK, *a)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return path


def old_packages():
    """Folders of the two pilots beside this one: their downloads and the trained error predictor are used again."""
    if os.environ.get("CT_OLD"):
        return [os.environ["CT_OLD"]]
    up, out = os.path.dirname(ROOT), []
    for base in (up, os.path.dirname(up)):
        for d in ("colortrust_pilot2_v0.2", "colortrust_pilot2_v0.2.1", "colortrust_pilot_v0.1.1", "colortrust_pilot_v0.1"):
            for q in (os.path.join(base, d), os.path.join(base, d, d)):
                if os.path.isdir(os.path.join(q, "weights")) or os.path.isdir(os.path.join(q, "work")):
                    out.append(q)
    return list(dict.fromkeys(out))


def old_file(rel):
    return next((os.path.join(o, rel) for o in old_packages() if os.path.exists(os.path.join(o, rel))), None)


def reuse(rel, dst, min_bytes=1):
    """Take a finished file or folder from a pilot. The old one is never changed (hard link or copy)."""
    import shutil
    src = old_file(rel)
    if not src or os.path.exists(dst):
        return
    if os.path.isdir(src):
        for a, _, fs in os.walk(src):
            for f in fs:
                q = os.path.join(a, f)
                reuse(os.path.join(rel, os.path.relpath(q, src)), os.path.join(dst, os.path.relpath(q, src)))
        return
    if os.path.getsize(src) < min_bytes:
        return
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copyfile(src, dst)


def noise_level(x):
    """Robust noise estimate from the finest diagonal detail."""
    n = x.shape[0] // 2 * 2
    x = x[:n, :n]
    d = (x[::2, ::2] - x[::2, 1::2] - x[1::2, ::2] + x[1::2, 1::2]) / 2
    return float(np.median(np.abs(d)) / 0.6745)


def seed_of(*parts):
    """Stable integer seed from text (independent of platform and run order)."""
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def rgb2lab(rgb):
    """float sRGB in [0,1], HxWx3 -> CIELAB (D65), float32."""
    return cv2.cvtColor(np.clip(rgb, 0, 1).astype(np.float32), cv2.COLOR_RGB2Lab)


def gray2L(g):
    """sRGB-coded gray in [0,1] -> L*, the lightness the colorizers receive."""
    return rgb2lab(np.repeat(g[..., None], 3, 2))[..., 0]


def area(x, n):
    return cv2.resize(x, (n, n), interpolation=cv2.INTER_AREA)


def square(rgb, n):
    h, w = rgb.shape[:2]
    interp = cv2.INTER_AREA if min(h, w) >= n else cv2.INTER_CUBIC
    return np.clip(cv2.resize(rgb, (n, n), interpolation=interp), 0, 1)


def decode(buf):
    im = cv2.imdecode(np.frombuffer(buf, np.uint8), cv2.IMREAD_COLOR)
    return None if im is None else im[..., ::-1].astype(np.float32) / 255.0


def fetch(url, tries=4, wait=3.0, timeout=60):
    """bytes, or None for 404. Backs off on 429/5xx."""
    for k in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            if e.code == 429:
                time.sleep(60)
            err = e
        except Exception as e:  # network hiccup
            err = e
        time.sleep(wait * (k + 1))
    raise RuntimeError(f"download failed: {url} ({err})")


def fetch_file(urls, path, sha_prefix=None, min_bytes=0):
    """Resumable download, trying the URLs in order."""
    def ok():
        if not os.path.exists(path) or os.path.getsize(path) < min_bytes:
            return False
        if not sha_prefix:
            return True
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        return h.hexdigest().startswith(sha_prefix)
    if ok():
        print("already there:", os.path.basename(path)); return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    last = None
    for u in urls:
        for _ in range(5):
            try:
                part = path + ".part"
                have = os.path.getsize(part) if os.path.exists(part) else 0
                h = dict(UA)
                if have:
                    h["Range"] = f"bytes={have}-"
                with urllib.request.urlopen(urllib.request.Request(u, headers=h), timeout=60) as r:
                    if have and r.status != 206:
                        have = 0
                    total = have + int(r.headers.get("Content-Length") or 0)
                    with open(part, "ab" if have else "wb") as f:
                        done, t = have, 0
                        for b in iter(lambda: r.read(1 << 20), b""):
                            f.write(b); done += len(b)
                            if time.time() - t > 2:
                                t = time.time()
                                sys.stdout.write(f"\r  {os.path.basename(path)} {done/1e6:.0f}/{total/1e6:.0f} MB "); sys.stdout.flush()
                print()
                if total and os.path.getsize(part) < total:
                    raise IOError("connection closed early")
                os.replace(part, path)
                if ok():
                    return
                os.remove(path); raise IOError("file check failed")
            except urllib.error.HTTPError as e:
                last = e
                if e.code == 416 and os.path.exists(path + ".part"):
                    os.remove(path + ".part"); continue
                break
            except Exception as e:
                last = e; time.sleep(3)
    raise RuntimeError(f"download failed: {os.path.basename(path)} ({last})")


def ab_of(rgb):
    return rgb2lab(rgb)[..., 1:]


def save_npz(path, **d):
    """Written under another name first, so that a stopped run never leaves half a file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez(path[:-4] + ".tmp.npz", **d)
    os.replace(path[:-4] + ".tmp.npz", path)


def photos():
    with open(p("prep", "photos.json"), encoding="utf-8") as f:
        return json.load(f)


class Clock:
    def __init__(self, name, left):
        self.name, self.left, self.t, self.n = name, left, time.time(), 0

    def tick(self):
        self.n += 1
        if self.n in (3, 10) or self.n % 50 == 0:
            d = time.time() - self.t
            print(f"  [{self.name}] {self.n} done, {self.left-self.n} left, about {d/self.n*(self.left-self.n)/60:.0f} min", flush=True)
