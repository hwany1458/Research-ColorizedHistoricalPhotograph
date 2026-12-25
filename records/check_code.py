"""Compare the published code with the checksums that were recorded before each run."""
import hashlib
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
bad = 0
for record, folder in (("FREEZE_main.json", "colortrust_main_v1.0"), ("FREEZE_followup.json", "colortrust_extra_v1.0")):
    want = json.load(open(os.path.join(HERE, record), encoding="utf-8"))["sha256"]
    have = {}
    for root, _, files in os.walk(os.path.join(HERE, "..", "code", folder)):
        for f in files:
            if "__pycache__" not in root:
                have.setdefault(f, set()).add(hashlib.sha256(open(os.path.join(root, f), "rb").read()).hexdigest())
    same = [f for f in want if want[f] in have.get(f, ())]
    changed = [f for f in want if f in have and want[f] not in have[f]]
    absent = [f for f in want if f not in have]
    bad += len(changed)
    print(f"{folder}: {len(same)} files identical, {len(changed)} changed {changed or ''}")
    print("  recorded but not part of this repository (made during the run, or archived separately):", ", ".join(absent))
raise SystemExit(bool(bad))
