"""Checks the installation. Copy everything it prints if something fails."""
import os
import platform
import shutil
import sys

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
bad = []
print("Python", platform.python_version(), platform.platform())
for m in ("numpy", "scipy", "cv2", "skimage", "matplotlib", "timm", "diffusers", "transformers", "torch", "torchvision"):
    try:
        print(f"  {m} {__import__(m).__version__}")
    except Exception as e:
        bad.append(m); print(f"  {m} FAILED: {e}")
if "torch" not in bad:
    import torch
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            d = torch.cuda.get_device_properties(i)
            x = torch.randn(64, 64, device=f"cuda:{i}")
            print(f"  GPU {i}: {d.name}, {d.total_memory/1e9:.0f} GB, calculation {'ok' if torch.isfinite(x @ x).all() else 'FAILED'}")
    else:
        bad.append("GPU"); print("  GPU not found")
free = shutil.disk_usage(R).free / 1e9
print(f"  free disk {free:.0f} GB")
if free < 35:
    bad.append("disk space (35 GB needed)")
print("설치 확인 완료. 다음: README_KO.md 의 2단계" if not bad else f"문제: {bad}. 위 내용을 모두 복사해 Claude에게 보내 주세요.")
