"""One command for everything after installation:  python run_all.py
Options: --gpus 0,1   --batch 8   --no-diffusion   --from download|prepare|colorize|diffusion|predictor|analyze"""
import argparse
import json
import os
import subprocess
import sys
import zipfile

R = os.path.dirname(os.path.abspath(__file__))
STEPS = ["download", "prepare", "colorize", "diffusion", "predictor", "analyze"]
ap = argparse.ArgumentParser()
ap.add_argument("--gpus", default=None)
ap.add_argument("--batch", type=int, default=8)
ap.add_argument("--no-diffusion", action="store_true")
ap.add_argument("--from", dest="start", default="download", choices=STEPS)
a = ap.parse_args()
s = lambda n: os.path.join(R, "scripts", n)
todo = STEPS[STEPS.index(a.start):]
STOP = "위 메시지를 복사해 Claude에게 보내 주세요. 같은 파일을 다시 실행하면 이어서 진행합니다."


def head(n, name):
    print(f"\n===== {STEPS.index(n)+1}/{len(STEPS)}단계: {name} =====", flush=True)


def call(*c):
    if subprocess.call([sys.executable, *c]):
        sys.exit(f"\n멈춤: {os.path.basename(c[0])} 에서 오류가 났습니다. {STOP}")


def shards(script, *extra):
    P = [subprocess.Popen([sys.executable, s(script), "--shard", f"{i}/{len(gpus)}", *extra], env={**os.environ, "CUDA_VISIBLE_DEVICES": d})
         for i, d in enumerate(gpus)]
    return not any([q.wait() for q in P])


if "download" in todo:
    head("download", "내려받기")
    call(s("01_download.py"), "code", "weights", "coco", "prok", "fsa", *([] if a.no_diffusion else ["diffusion"]))
if "prepare" in todo:
    head("prepare", "사진 준비와 기준 색 정리")
    call(s("02_prepare.py"))
import torch
if set(todo) & {"colorize", "diffusion", "predictor"} and not torch.cuda.is_available():
    sys.exit("GPU를 찾지 못했습니다. 1_setup_windows.bat 마지막 화면을 보내 주세요.")
gpus = a.gpus.split(",") if a.gpus else [str(i) for i in range(torch.cuda.device_count())]
if "colorize" in todo:
    head("colorize", "컬러화")
    if not shards("03_colorize.py", "--batch", str(a.batch)):
        sys.exit(f"\n멈춤: 컬러화에서 오류가 났습니다. 메모리 부족이면 명령 끝에 --batch 2 를 붙이세요. {STOP}")
if "diffusion" in todo and not a.no_diffusion:
    head("diffusion", "확산 모델 표본 (선택 단계)")
    if not os.path.exists(os.path.join(R, "weights", "diffusion_ok")):
        print("확산 모델을 받지 못해 이 단계를 건너뜁니다. 나머지는 그대로 진행합니다.")
    elif not shards("04_diffusion.py"):
        print("확산 모델 단계에서 오류가 났습니다. 이 신호 없이 계속합니다. 위 메시지를 결과와 함께 보내 주세요.")
if "predictor" in todo:
    head("predictor", "오차 예측 모델 학습")
    call(s("05_predictor.py"))
head("analyze", "분석")
call(s("06_analyze.py"))
sys.path.insert(0, R)
from ct.common import WORK
z = os.path.join(R, "colortrust2_results.zip")
with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as h:
    for f in sorted(os.listdir(os.path.join(WORK, "results"))):
        h.write(os.path.join(WORK, "results", f), f)
print(f"\n완료. 이 파일을 Claude에게 올려 주세요: {z}  ({os.path.getsize(z)/1e6:.0f} MB)")
