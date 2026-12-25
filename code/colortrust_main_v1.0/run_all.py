"""python run_all.py prepare   downloads, photo checks, wording trial, fixes the design -> colortrust_main_check.zip
python run_all.py main      the main run -> colortrust_main_results.zip and colortrust_main_maps_*.zip
Options for main: --gpus 0,1   --batch 8   --from colorize|sd|flux|predict|reference|analyze"""
import argparse
import io
import json
import os
import subprocess
import sys
import zipfile

R = os.path.dirname(os.path.abspath(__file__))
STEPS = ["colorize", "sd", "flux", "predict", "reference", "analyze"]
ap = argparse.ArgumentParser()
ap.add_argument("part", choices=("prepare", "main")); ap.add_argument("--gpus", default=None); ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--from", dest="start", default="colorize", choices=STEPS)
a = ap.parse_args()
sys.path.insert(0, R)
from ct.common import WORK
s = lambda n: os.path.join(R, "scripts", n)
STOP = "위 화면을 Claude에게 보내 주세요. 같은 파일을 다시 실행하면 이어서 진행합니다."


def head(k, n, name):
    print(f"\n===== {k}/{n}단계: {name} =====", flush=True)


def call(*c):
    if subprocess.call([sys.executable, *c]):
        sys.exit(f"\n멈춤: {os.path.basename(c[0])} 에서 멈췄습니다. {STOP}")


def pack(out, files):
    out = os.path.join(R, out)
    with zipfile.ZipFile(out + ".part", "w", zipfile.ZIP_DEFLATED) as z:
        for f, n in files:
            z.write(f, n)
    os.replace(out + ".part", out)
    return f"{os.path.basename(out)}  ({os.path.getsize(out)/1e6:.0f} MB)"


res = lambda: [(os.path.join(WORK, "results", f), f) for f in sorted(os.listdir(os.path.join(WORK, "results")))]


def maps():
    """Per-pixel results of the test photos (every second pixel), for further questions without running anything again."""
    import numpy as np
    from ct.common import p, photos
    from ct.film import FILMS
    i8 = lambda x: np.clip(np.round(x[::2, ::2].astype(np.float32)), -127, 127).astype(np.int8)
    get = lambda k, r: np.load(p(k, r["ds"], r["id"] + ".npz")) if os.path.exists(p(k, r["ds"], r["id"] + ".npz")) else {}
    names = []
    for ds in ("prok", "fsa"):
        out = os.path.join(R, f"colortrust_main_maps_{ds}.zip")
        with zipfile.ZipFile(out + ".part", "w", zipfile.ZIP_STORED) as z:
            P = [r for r in photos() if r["ds"] == ds]
            for r in P:
                q, M, E, S, X = (get(k, r) for k in ("prep", "maps", "pred", "sd", "flux"))
                d = dict(ref=i8(q["ab"]), valid=np.packbits(q["valid"][::2, ::2]))
                for c in FILMS:
                    d[c + "_ddc"], d[c + "_cic"] = i8(M[f"{c}|ddc"]), i8(M[f"{c}|cic"])
                    d[c + "_p"] = np.round(-20 * np.log(np.clip(E[f"{c}|ddc"][2, ::2, ::2].astype(np.float32), 3e-6, 1))).astype(np.uint8)  # p = exp(-x/20)
                    d[c + "_g"] = M[f"{c}|g"][::4, ::4]
                    if c in S:
                        d[c + "_sd"] = i8(S[c])
                    if c in X:
                        d[c + "_flux"] = i8(X[c])
                b = io.BytesIO(); np.savez_compressed(b, **d); z.writestr(f"{r['role']}/{r['id']}.npz", b.getvalue())
            z.writestr("photos.json", json.dumps(P))
        os.replace(out + ".part", out); names.append(f"{os.path.basename(out)}  ({os.path.getsize(out)/1e6:.0f} MB)")
    return names


if a.part == "prepare":
    head(1, 4, "내려받기 (사진 약 1,700장과 FLUX.2)"); call(s("01_download.py"))
    head(2, 4, "사진 검사와 역할 나누기"); call(s("02_prepare.py"))
    head(3, 4, "유리원판 내려받기 (기준 색 점검용)"); call(s("01_download.py"), "plates")
    head(4, 4, "FLUX.2 지시문 고르기와 설계 고정"); call(s("03_freeze.py"))
    n = pack("colortrust_main_check.zip", res() + [(os.path.join(R, "FREEZE.json"), "FREEZE.json")])
    print(f"\n준비 완료. 이 파일을 Claude에게 올리고 확인을 받은 뒤 3_run_windows.bat 을 실행하세요:\n  {n}")
    sys.exit()

call(s("03_freeze.py"), "--check")
todo = STEPS[STEPS.index(a.start):]
import torch
if set(todo) & set(STEPS[:4]) and not torch.cuda.is_available():
    sys.exit("GPU를 찾지 못했습니다. 이 화면을 Claude에게 보내 주세요.")
gpus = a.gpus.split(",") if a.gpus else [str(i) for i in range(torch.cuda.device_count())]


def shards(script, *extra):
    P = [subprocess.Popen([sys.executable, s(script), "--shard", f"{i}/{len(gpus)}", *extra], env={**os.environ, "CUDA_VISIBLE_DEVICES": d}) for i, d in enumerate(gpus)]
    if any([q.wait() for q in P]):
        sys.exit(f"\n멈춤: {script} 에서 멈췄습니다. 메모리 부족이면 다른 프로그램을 닫고 다시 실행하세요. {STOP}")


for k, (n, name) in enumerate(zip(STEPS, ("컬러화 (DDColor, Zhang)", "Stable Diffusion", "FLUX.2", "오차 예측", "기준 색 점검", "분석"))):
    if n not in todo:
        continue
    head(k + 1, len(STEPS), name)
    if n == "colorize":
        shards("04_colorize.py", "--batch", str(a.batch))
    elif n in ("sd", "flux"):
        shards("05_generate.py", "--model", n)
    else:
        call(s({"predict": "06_predict.py", "reference": "07_reference.py", "analyze": "08_analyze.py"}[n]))
print("\n결과를 묶는 중입니다.", flush=True)
out = [pack("colortrust_main_results.zip", res() + [(os.path.join(R, "FREEZE.json"), "FREEZE.json")])] + maps()
print("\n완료. 이 파일들을 Claude에게 올려 주세요:\n  " + "\n  ".join(out))
