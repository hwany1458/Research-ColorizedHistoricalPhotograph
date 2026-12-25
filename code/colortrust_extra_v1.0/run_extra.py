"""python run_extra.py [--batch 8] [--from prepare|colorize|flux|deoldify|predict|modern|analyze]   Can be stopped and started again."""
import argparse
import io
import json
import os
import subprocess
import sys
import zipfile

R = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, R)
STEPS = [("prepare", "1_prepare.py", "내려받기, 새 사진 고르기, 설계 고정"), ("colorize", "2_colorize.py", "컬러화 (DDColor, Zhang)"), ("flux", "3_flux.py", "FLUX.2"), ("deoldify", "4_deoldify.py", "DeOldify"),
         ("predict", "5_predict.py", "오차 예측"), ("modern", "6_modern.py", "요즘 사진 10,000장"), ("analyze", "7_analyze.py", "분석")]
ap = argparse.ArgumentParser(); ap.add_argument("--batch", type=int, default=8); ap.add_argument("--from", dest="start", default="prepare", choices=[s[0] for s in STEPS]); ap.add_argument("--mock", action="store_true"); a = ap.parse_args()
from ct.ctx import MAIN, main_rows, new_rows
from ct.common import WORK, p
STOP = "위 화면을 Claude에게 보내 주세요. 같은 파일을 다시 실행하면 이어서 진행합니다."
print("본 실험 폴더:", MAIN)
if not a.mock:
    import torch
    if not torch.cuda.is_available():
        sys.exit("GPU를 찾지 못했습니다. 이 화면을 Claude에게 보내 주세요.")
go = [s[0] for s in STEPS].index(a.start)
for k, (n, f, name) in enumerate(STEPS):
    if 0 < k < go:  # the design is checked on every start
        continue
    print(f"\n===== {k+1}/{len(STEPS)}단계: {name} =====", flush=True)
    x = ["--batch", str(a.batch)] if n in ("colorize", "modern") else []
    x += {"prepare": [], "analyze": [], "predict": ["--device", "cpu", "--small"], "modern": ["--mock", "--small"]}.get(n, ["--mock"]) if a.mock else []
    if subprocess.call([sys.executable, os.path.join(R, "scripts", f), *x]):
        sys.exit(f"\n멈춤: {name} 단계에서 멈췄습니다. 메모리 부족이면 다른 프로그램을 닫고 다시 실행하세요. {STOP}")
print("\n결과를 묶는 중입니다.", flush=True)


def pack(out, files):
    out = os.path.join(WORK if a.mock else R, out)
    with zipfile.ZipFile(out + ".part", "w", zipfile.ZIP_DEFLATED) as z:
        for f, n in files:
            z.writestr(n, f) if isinstance(f, bytes) else z.write(f, n)
    os.replace(out + ".part", out); return f"{os.path.basename(out)}  ({os.path.getsize(out)/1e6:.0f} MB)"


def maps():
    """half-size colour maps, for later questions without another run"""
    import numpy as np
    from ct.ctx import load
    i8 = lambda x: np.clip(np.round(x[::2, ::2].astype(np.float32)), -127, 127).astype(np.int8)
    for r in new_rows() + [r for r in main_rows() if r["ds"] in ("prok", "fsa")]:
        new, d = r["role"] == "new", {}; M, F, Q, P = load("maps", r), load("flux", r), load("prep", r), load("pred2", r)
        if new:
            d.update(ref=i8(Q["ab"]), valid=np.packbits(Q["valid"][::2, ::2]))
        for k, x in M.items():
            if k.endswith("|sig") or (new and k.split("|")[1] in ("ddc", "cic")):
                d[k] = i8(x) if "age" not in k or new else None
            elif new and k.endswith("|g"):
                d[k] = x[::4, ::4]
        if new or r["role"] == "cal":
            d.update({"flux|" + k: i8(x) for k, x in F.items() if not k.endswith("structure")})
        d.update({"deo|" + k: i8(x) for k, x in load("deo", r).items()}); d.update({"p|" + k: np.round(-20 * np.log(np.clip(x[2, ::2, ::2].astype(np.float32), 3e-6, 1))).astype(np.uint8) for k, x in P.items()})
        b = io.BytesIO(); np.savez_compressed(b, **{k: x for k, x in d.items() if x is not None}); yield b.getvalue(), f"{r['ds']}_{r['role']}/{r['id']}.npz"
    yield json.dumps(new_rows()).encode(), "photos.json"


res = [(p("results", f), f) for f in sorted(os.listdir(os.path.join(WORK, "results")))] + [(os.path.join(WORK if a.mock else R, "FREEZE_EXTRA.json"), "FREEZE_EXTRA.json")]
print("\n완료. 이 두 파일을 Claude에게 올려 주세요:\n  " + "\n  ".join([pack("colortrust_extra_results.zip", res), pack("colortrust_extra_maps.zip", maps())]))
