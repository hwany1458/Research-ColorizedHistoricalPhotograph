"""Models, COCO val2017 and the two Library of Congress colour sets. Safe to re-run: finished files are skipped."""
import csv
import io
import json
import os
import sys
import time
import urllib.error
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ct.common import ROOT, cfg, decode, fetch, fetch_file, old_package, p, reuse

C = cfg()
SRC = {"DDColor": ("piddnad/DDColor", "2adb63f2656ac41cbdf7b894cddd94121a3faf13"),
       "colorization": ("richzhang/colorization", "4f6009ed1495b1300231ebeb41cc4015557ddef7"),
       "KAIR": ("cszn/KAIR", "fc1732f4a4514e42ce15e5b3a1e18c828af47a1e")}
S3, FORK = "https://colorizers.s3.us-east-2.amazonaws.com/", "https://github.com/clibdev/colorization/releases/latest/download/"


def code():
    for name, (repo, sha) in SRC.items():
        dst = os.path.join(ROOT, "external", name)
        if os.path.isdir(dst):
            print("already there:", name); continue
        z = zipfile.ZipFile(io.BytesIO(fetch(f"https://codeload.github.com/{repo}/zip/{sha}")))
        z.extractall(os.path.join(ROOT, "external"))
        os.rename(os.path.join(ROOT, "external", f"{name}-{sha}"), dst)
        print("code:", name)


def weights():
    w = os.path.join(ROOT, "weights")
    for f in ("colorization_release_v2-9b330a0b.pth", "siggraph17-df00044c.pth", "ddcolor_modelscope.bin"):
        reuse("weights/" + f, os.path.join(w, f))
    fetch_file([S3 + "colorization_release_v2-9b330a0b.pth", FORK + "colorization-eccv-16.pth"],
               os.path.join(w, "colorization_release_v2-9b330a0b.pth"), "9b330a0bae53f4ded77b1e23defbf78beaa09c10ebc4c4999e8e4f4a160b93f9")
    fetch_file([S3 + "siggraph17-df00044c.pth", FORK + "colorization-siggraph-17.pth",
                "https://huggingface.co/ckpt/colorization/resolve/main/siggraph17-df00044c.pth"],
               os.path.join(w, "siggraph17-df00044c.pth"), "df00044c0a4d7c3edcecf6f75437ce346a66e7a42612d9b968e1a7e17dbc6f66")
    fetch_file(["https://huggingface.co/piddnad/ddcolor_modelscope/resolve/main/pytorch_model.bin"],
               os.path.join(w, "ddcolor_modelscope.bin"), min_bytes=800_000_000)
    fetch_file(["https://github.com/cszn/KAIR/releases/download/v1.0/drunet_gray.pth"], os.path.join(w, "drunet_gray.pth"),
               "e27fb29456732c604c8ee3ac3e92ecadd2a7a4e36a8be675e92ebbf93a240de4")
    fetch_file(["https://download.pytorch.org/models/resnet34-b627a593.pth"], os.path.join(w, "resnet34-b627a593.pth"), "b627a593")


def diffusion():
    """Stable Diffusion 1.5 (half precision) and the brightness ControlNet, about 3.6 GB. Optional."""
    w = os.path.join(ROOT, "weights")
    if os.path.exists(os.path.join(w, "diffusion_ok")):
        print("already there: diffusion model"); return
    from huggingface_hub import snapshot_download
    snapshot_download("stable-diffusion-v1-5/stable-diffusion-v1-5", local_dir=os.path.join(w, "sd15"),
                      allow_patterns=["model_index.json", "scheduler/*", "tokenizer/*", "feature_extractor/*", "text_encoder/config.json", "text_encoder/model.fp16.safetensors",
                                      "unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors", "vae/config.json", "vae/diffusion_pytorch_model.fp16.safetensors"])
    snapshot_download("latentcat/control_v1p_sd15_brightness", local_dir=os.path.join(w, "brightness"),
                      allow_patterns=["config.json", "diffusion_pytorch_model.safetensors"])
    for f in ("sd15/unet/diffusion_pytorch_model.fp16.safetensors", "sd15/text_encoder/model.fp16.safetensors", "sd15/vae/diffusion_pytorch_model.fp16.safetensors",
              "brightness/diffusion_pytorch_model.safetensors"):
        if not os.path.exists(os.path.join(w, f)):
            raise RuntimeError("missing after download: " + f)
    open(os.path.join(w, "diffusion_ok"), "w").write("ok")


def coco():
    reuse("work/raw/val2017.zip", p("raw", "val2017.zip"), 700_000_000)
    fetch_file(["http://images.cocodataset.org/zips/val2017.zip"], p("raw", "val2017.zip"), min_bytes=700_000_000)


def save(name, items, want, extra=lambda n: {}):
    """items yields (id, group, url); keeps decodable photos until `want`. The manifest is rewritten as it grows."""
    man, rows, miss = p("raw", name, "manifest.csv"), [], 0
    for pid, grp, url in items:
        if len(rows) >= want:
            break
        f, gone = p("raw", name, f"{pid}.jpg"), p("raw", name, f"{pid}.none")
        reuse(f"work/raw/{name}/{pid}.jpg", f)
        if os.path.exists(gone):
            continue
        if not os.path.exists(f):
            b = fetch(url)
            time.sleep(1.2)  # be polite to loc.gov
            if b is None or decode(b) is None:
                open(gone, "w").close(); miss += 1
                if miss > 150 and not rows:
                    raise RuntimeError(f"none of the first {miss} addresses worked, e.g. {url}")
                continue
            with open(f, "wb") as h:
                h.write(b)
        rows.append(dict(id=pid, group=grp, url=url, **extra(len(rows))))
        sys.stdout.write(f"\r  {name} {len(rows)}/{want} "); sys.stdout.flush()
    print()
    if not rows:
        raise RuntimeError("no photo could be downloaded")
    with open(man, "w", newline="", encoding="utf-8") as h:
        wr = csv.DictWriter(h, list(rows[0])); wr.writeheader(); wr.writerows(rows)
    if len(rows) < want:
        print(f"  note: only {len(rows)} of {want} photos were available for {name}")


def prok():
    """The first 130 photos are those of pilot 1 (now used for development only); the rest are new and at least
    `dev_gap` plate numbers away from every development photo."""
    nums = [int(n) for n in np.random.default_rng(C["seed"]).permutation(np.arange(1, 2000))]
    nd, dev = C["n_prok_dev"], []
    def it():
        for n in nums:
            if len(dev) >= nd and min(abs(n - d) for d in dev) <= C["dev_gap"]:
                continue
            m = 20000 + n
            pid = f"prokc{m}"
            yield pid, f"p{n//20}", f"https://tile.loc.gov/storage-services/service/pnp/prokc/{m//100*100:05d}/{m}v.jpg"
            if len(dev) < nd and os.path.exists(p("raw", "prok", pid + ".jpg")):
                dev.append(n)
    save("prok", it(), nd + C["n_prok_new_download"], lambda k: dict(role="dev" if k < nd else "new"))


def fsa():
    """35 mm slides LC-DIG-fsac-1a33849 onwards, asked for by number at the image server (the catalogue service failed in pilot 1)."""
    nums = np.random.default_rng(C["seed"] + 1).permutation(np.arange(33849, 35480))
    def it():
        for n in map(int, nums):
            yield f"fsac1a{n}", f"f{n//10}", (f"https://tile.loc.gov/storage-services/service/pnp/fsac/1a{n//1000*1000:05d}/1a{n//100*100:05d}/1a{n:05d}v.jpg")
    save("fsa", it(), C["n_fsa_download"], lambda k: dict(role="new"))


if __name__ == "__main__":
    want = sys.argv[1:] or ["code", "weights", "coco", "prok", "fsa", "diffusion"]
    print("pilot 1 folder:", old_package() or "not found (everything is downloaded again)")
    failed = {}
    for k in want:
        print("==", k)
        try:
            globals()[k]()
        except Exception as e:
            print("  FAILED:", type(e).__name__, e); failed[k] = f"{type(e).__name__}: {e}"[:500]
    json.dump(failed, open(p("results", "download_log.json"), "w"), indent=1)
    if set(failed) - {"fsa", "diffusion"}:
        sys.exit(f"Failed: {list(failed)}. Run this again; finished files are kept.")
    if failed:
        print("Optional parts failed:", list(failed), "- the main test goes on without them.")
