"""Where things are. The finished main study is only read; everything new is written into this folder's own work folder."""
import json
import os
import sys

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def find_main():
    if os.environ.get("CT_MAIN"):
        return os.environ["CT_MAIN"]
    up = os.path.dirname(R)
    for b in (up, os.path.dirname(up)):
        for q in ("colortrust_main_v1.0", os.path.join("colortrust_main_v1.0", "colortrust_main_v1.0")):
            if os.path.exists(os.path.join(b, q, "FREEZE.json")) and os.path.isdir(os.path.join(b, q, "work", "maps")):
                return os.path.join(b, q)
    sys.exit("본 실험 폴더(colortrust_main_v1.0)를 찾지 못했습니다. 이 폴더를 본 실험 폴더 바로 옆에 두고 다시 실행하세요.")


MAIN = find_main()
MW = os.environ.get("CT_MAIN_WORK", os.path.join(MAIN, "work"))
os.environ.setdefault("CT_EXT", os.path.join(MAIN, "external")); os.environ.setdefault("CT_WEIGHTS", os.path.join(MAIN, "weights"))
from .common import p  # noqa: E402

X = json.load(open(os.environ.get("CT_XCONFIG", os.path.join(R, "config.json")), encoding="utf-8"))
C = json.load(open(os.environ.get("CT_MAIN_CONFIG", os.path.join(MAIN, "config.json")), encoding="utf-8"))
SEEN = json.load(open(os.path.join(MAIN, "data", "seen.json"), encoding="utf-8")) if os.path.exists(os.path.join(MAIN, "data", "seen.json")) else {}
mw = lambda *a: os.path.join(MW, *a)
JT = C["taus"].index(C["tau"])


def main_rows():
    return json.load(open(mw("prep", "photos.json"), encoding="utf-8"))


def new_rows():
    return json.load(open(p("prep", "photos.json"), encoding="utf-8"))


def path(kind, r):
    """A finished file: ours first, then that of the main study; None when there is none."""
    for f in (p(kind, r["ds"], r["id"] + ".npz"), mw(kind, r["ds"], r["id"] + ".npz")):
        if os.path.exists(f):
            return f


def load(kind, r):
    import numpy as np
    f = path(kind, r)
    if not f:
        return {}
    with np.load(f) as z:
        return {k: z[k] for k in z.files}


def rgb(r):
    import numpy as np
    with np.load(path("prep", r)) as z:
        return z["rgb"].astype(np.float32) / 255
