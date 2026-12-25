"""Runs every step on made-up photos with stand-in models. First:  python <main study>/tests/smoke_test.py --keep   then:  python tests/smoke_test_extra.py <kept folder> <main study>"""
import json
import os
import subprocess
import sys
import tempfile
import zipfile

import cv2
import numpy as np

R = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); old, main = sys.argv[1:3]
sys.path.insert(0, main)
import importlib.util
q = importlib.util.spec_from_file_location("m", os.path.join(main, "tests", "smoke_test.py")); m = importlib.util.module_from_spec(q); q.loader.exec_module(m)
tmp = tempfile.mkdtemp(prefix="추가 시험 "); rng = np.random.default_rng(5); X = json.load(open(os.path.join(R, "config.json"), encoding="utf-8")); X.update(n_fsa_min=10, n_modern=60, modern_sizes=[60, 120], bootstrap=500)
json.dump(X, open(os.path.join(tmp, "x.json"), "w")); os.makedirs(os.path.join(tmp, "raw", "fsa")); ids = []
for i in range(30):
    im = np.zeros((280, 400, 3), np.float32); im[14:-14, 18:-18] = m.scene(rng, 252, 364); n = f"fsac1a{34003+7*i}"; ids.append(n)
    if i == 4:  # the same scene as a photo of the main study must be dropped
        im = cv2.imread(os.path.join(old, "raw", "fsa", f"fsac1a{34000+7*4}.jpg"))[..., ::-1].astype(np.float32) / 255
    m.write(os.path.join(tmp, "raw", "fsa", n + ".jpg"), im)
open(os.path.join(tmp, "raw", "fsa", "manifest.csv"), "w").write("id,url\n" + "".join(f"{i},x\n" for i in ids))
with zipfile.ZipFile(os.path.join(tmp, "raw", "val2014.zip"), "w") as z:
    for i in range(200):
        z.writestr(f"val2014/COCO_val2014_{i+100:012d}.jpg", cv2.imencode(".jpg", (255 * m.scene(rng, 200, 260)[..., ::-1]).astype(np.uint8))[1].tobytes())
env = {**os.environ, "CT_WORK": tmp, "CT_MAIN": main, "CT_MAIN_WORK": old, "CT_MAIN_CONFIG": os.path.join(old, "c.json"), "CT_XCONFIG": os.path.join(tmp, "x.json"), "CT_WEIGHTS": os.path.join(old, "weights"), "CT_TEST": "1", "PYTHONUTF8": "1"}
for k in range(2):  # the second time everything finished must be skipped
    r = subprocess.run([sys.executable, os.path.join(R, "run_extra.py"), "--mock"], env=env, capture_output=True, text=True, encoding="utf-8"); print(r.stdout[-6000:] if not k else r.stdout[-700:]); assert r.returncode == 0, r.stderr[-4000:]
new = json.load(open(os.path.join(tmp, "prep", "photos.json"))); assert ids[4] not in {r["id"] for r in new}; assert not {x[-16:-4] for x in json.load(open(os.path.join(tmp, "prep", "modern.json")))} & {f"{i:012d}" for i in range(120)}
X["seed"] += 1; json.dump(X, open(os.path.join(tmp, "x.json"), "w")); r = subprocess.run([sys.executable, os.path.join(R, "run_extra.py"), "--mock"], env=env, capture_output=True, text=True, encoding="utf-8"); assert r.returncode != 0; print("a changed setting is noticed")
print("kept in", tmp, "\nALL TESTS PASSED")
