"""DeOldify (stable), the colorizer most used on old photos, on every period photo. Its colour is laid over the gray input as in the original program."""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ct.ctx import C, R, main_rows, new_rows, rgb
from ct.common import Clock, ab_of, area, p, save_npz
from ct.film import FILMS, make_input

ap = argparse.ArgumentParser(); ap.add_argument("--mock", action="store_true"); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
S = [r for r in new_rows() + main_rows() if r["ds"] in ("prok", "fsa")]
todo = [r for r in S if not os.path.exists(p("deo", r["ds"], r["id"] + ".npz"))]; todo = todo[:a.limit] if a.limit else todo
if not todo:
    print("[deoldify] finished"); sys.exit()


def colour(y, g8):
    """network output (RGB, 0 to 255) and the 8-bit gray input -> coloured RGB in 0..1"""
    u = cv2.cvtColor(np.clip(np.round(y.transpose(1, 2, 0)), 0, 255).astype(np.uint8), cv2.COLOR_RGB2YUV); u[..., 0] = g8
    return cv2.cvtColor(u, cv2.COLOR_YUV2RGB).astype(np.float32) / 255


if a.mock:
    from ct.models import Mock
    k = Mock(C["size_map"]); run = lambda g8: k.flux(g8.astype(np.float32) / 255, 1)
else:
    sys.path.insert(0, os.path.join(R, "ortlib"))
    import onnxruntime as ort
    W = p("weights", "deoldify_stable.onnx"); x8 = lambda g8: {"input": np.repeat(g8[None], 3, 0)[None].astype(np.float32)}
    probe = np.round(make_input(rgb(todo[0]), "pan", todo[0]["id"]) * 255).astype(np.uint8); cpu = ort.InferenceSession(W, providers=["CPUExecutionProvider"])
    base = cpu.run(None, x8(probe))[0][0]; use, how = cpu, "CPU"
    if "DmlExecutionProvider" in ort.get_available_providers():
        try:
            o = ort.SessionOptions(); o.enable_mem_pattern = False; o.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            d = ort.InferenceSession(W, o, providers=["DmlExecutionProvider", "CPUExecutionProvider"]); gap = float(np.abs(d.run(None, x8(probe))[0][0] - base).mean())
            print(f"  GPU against CPU: mean difference {gap:.2f} of 255")
            if gap < 1.0:
                use, how = d, "GPU"
        except Exception as e:
            print("  GPU cannot be used:", type(e).__name__, str(e)[:200])
    print("  DeOldify runs on the", how); run = lambda g8: colour(use.run(None, x8(g8))[0][0], g8)
T = Clock("deoldify", len(todo))
for r in todo:
    im = rgb(r); out = {}
    for c in FILMS:
        m = area(ab_of(run(np.round(make_input(im, c, r["id"]) * 255).astype(np.uint8))), C["size_map"])
        if not np.isfinite(m).all():
            sys.exit(f"DeOldify gave invalid colours for {r['id']}. Send this screen to Claude.")
        out[c] = m.astype(np.float16)
    save_npz(p("deo", r["ds"], r["id"] + ".npz"), **out); T.tick()
print("[deoldify] finished")
