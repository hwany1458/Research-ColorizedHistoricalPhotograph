"""Models, COCO val2017 and the new Library of Congress photos. Safe to run again: finished files are skipped."""
import csv
import io
import json
import os
import sys
import time
import zipfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ct.common import ROOT, cfg, decode, fetch, fetch_file, old_packages, p, reuse

C = cfg()
SEEN = json.load(open(os.path.join(ROOT, "data", "seen.json"), encoding="utf-8"))
SRC = {"DDColor": ("piddnad/DDColor", "2adb63f2656ac41cbdf7b894cddd94121a3faf13"),
       "colorization": ("richzhang/colorization", "4f6009ed1495b1300231ebeb41cc4015557ddef7")}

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
    ck = os.path.join(w, "error_predictor.pt")
    reuse("work/predictor.pt", ck)
    if not os.path.exists(ck):
        raise RuntimeError("The error predictor trained in pilot 2 was not found. Put this folder beside colortrust_pilot2_v0.2 (file work/predictor.pt).")


def sd():
    """Stable Diffusion 1.5 (half precision) and the brightness ControlNet, about 3.6 GB."""
    w = os.path.join(ROOT, "weights")
    for x in ("sd15", "brightness", "diffusion_ok"):
        reuse("weights/" + x, os.path.join(w, x))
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


def flux():
    """FLUX.2 [klein] 4B (Apache 2.0), about 16 GB."""
    d, c = os.path.join(ROOT, "weights", "flux2klein"), C["flux"]
    if os.path.exists(d + "_ok.json"):
        print("already there: FLUX.2 klein"); return
    from huggingface_hub import HfApi, snapshot_download
    sha = HfApi().model_info(c["repo"]).sha
    snapshot_download(c["repo"], revision=sha, local_dir=d, allow_patterns=["model_index.json", "scheduler/*", "tokenizer/*", "text_encoder/*", "transformer/*", "vae/*"])
    for x in ("tokenizer", "text_encoder", "transformer", "vae", "scheduler"):
        if not os.path.isdir(os.path.join(d, x)):
            raise RuntimeError("missing after download: " + x)
    json.dump(dict(repo=c["repo"], revision=sha), open(d + "_ok.json", "w"))


def coco():
    reuse("work/raw/val2017.zip", p("raw", "val2017.zip"), 700_000_000)
    fetch_file(["http://images.cocodataset.org/zips/val2017.zip"], p("raw", "val2017.zip"), min_bytes=700_000_000)


def save(name, items, want):
    """items yields (id, url); keeps readable photos until `want`."""
    man, rows, miss, n = p("raw", name, "manifest.csv"), [], 0, 0
    for pid, url in items:
        if len(rows) >= want:
            break
        n += 1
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
            with open(f + ".part", "wb") as h:
                h.write(b)
            os.replace(f + ".part", f)
        rows.append(dict(id=pid, url=url))
        sys.stdout.write(f"\r  {name}: {len(rows)} photos, {n} numbers tried "); sys.stdout.flush()
    print()
    if not rows:
        raise RuntimeError("no photo could be downloaded")
    with open(man, "w", newline="", encoding="utf-8") as h:
        wr = csv.DictWriter(h, list(rows[0])); wr.writeheader(); wr.writerows(rows)


def prok_numbers():
    """Every plate number that the pilots did not look at and that is not next to a photo whose results were seen."""
    seen, used = set(SEEN["prok_checked"]), np.array([int(x[-5:]) - 20000 for x in SEEN["prok_used"]])
    n = [k for k in range(1, 2000) if k not in seen and np.abs(used - k).min() >= C["prok_min_distance"]]
    return [int(k) for k in np.random.default_rng(C["seed"]).permutation(n)]


def prok():
    save("prok", ((f"prokc{20000+n}", f"https://tile.loc.gov/storage-services/service/pnp/prokc/{(20000+n)//100*100:05d}/{20000+n}v.jpg") for n in prok_numbers()), 10 ** 9)


def fsa():
    seen = np.array(SEEN["fsa_checked"])
    n = [k for k in range(33849, 35480) if np.abs(seen - k).min() >= 2]
    nums = [int(k) for k in np.random.default_rng(C["seed"] + 1).permutation(n)]
    save("fsa", ((f"fsac1a{n}", f"https://tile.loc.gov/storage-services/service/pnp/fsac/1a{n//1000*1000:05d}/1a{n//100*100:05d}/1a{n:05d}v.jpg") for n in nums), C["n_fsa_download"])


def plates():
    """Glass negatives (three frames) of some test photos, to measure the error of the colour reference itself."""
    R = [r for r in json.load(open(p("prep", "photos.json"), encoding="utf-8")) if r.get("plate")]
    n = [int(r["id"][-5:]) - 20000 for r in R]
    save("plates", ((f"prok{k:05d}", f"https://tile.loc.gov/storage-services/service/pnp/prok/{k//100*100:05d}/{k:05d}v.jpg") for k in n), 10 ** 9)


if __name__ == "__main__":
    want = sys.argv[1:] or ["code", "weights", "coco", "sd", "flux", "prok", "fsa"]
    print("folders of the pilots:", old_packages() or "not found")
    log = p("results", "download_log.json")
    failed = json.load(open(log)) if os.path.exists(log) else {}
    for k in want:
        print("==", k)
        failed.pop(k, None)
        try:
            globals()[k]()
        except Exception as e:
            print("  FAILED:", type(e).__name__, e); failed[k] = f"{type(e).__name__}: {e}"[:500]
    json.dump(failed, open(log, "w"), indent=1)
    if set(failed) & {"code", "weights", "coco", "sd", "prok", "fsa"} & set(want):
        sys.exit("A needed download failed (see FAILED above). Run the same file again; finished parts are skipped.")
