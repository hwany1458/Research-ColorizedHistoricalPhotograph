#!/usr/bin/env bash
# Linux (RTX 3090 x2, driver 510.108.03): PyTorch 2.5.1 with CUDA 11.8. Makes ./venv only.
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
"$PY" -c 'import sys; v=sys.version_info[:2]; sys.exit(0 if (3,9)<=v<=(3,12) else "Python 3.9-3.12 이 필요합니다. 예) PYTHON=python3.10 bash env/setup_linux.sh")'
"$PY" -m venv venv
venv/bin/python -m pip install -q --upgrade pip
venv/bin/python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu118
venv/bin/python -m pip install -r env/requirements.txt
venv/bin/python env/check.py
