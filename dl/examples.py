"""Pick example failures of the fine-tuned judge for the report: labelled test pairs where the
seed-averaged prediction is confidently wrong between eligible and excluded, and the exclusion
criteria are inside the 512-token window. Writes results/dl/examples.json (note, criteria, probabilities).
Usage: python dl/examples.py sweep_full_lr2e-5 full_s1 full_s2
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "dl"))
from train import section  # noqa: E402

rows = {(r["pid"], r["tid"]): r for r in map(json.loads, open(ROOT / "data" / "dl" / "test.jsonl"))}
probs = defaultdict(list)
for tag in sys.argv[1:]:
    for line in open(ROOT / "results" / "dl" / "preds" / f"{tag}.jsonl"):
        p = json.loads(line)
        if p["grade"] in (1, 2):
            probs[(p["pid"], p["tid"])].append(p["pred"])

tok = AutoTokenizer.from_pretrained("ncbi/MedCPT-Cross-Encoder")
out = []
for k, ps in probs.items():
    if len(ps) != len(sys.argv) - 1:
        continue
    avg = [sum(p[c] for p in ps) / len(ps) for c in range(3)]
    r = rows[k]
    wrong = (r["grade"] == 1 and avg[2] > 0.6) or (r["grade"] == 2 and avg[1] > 0.6)
    if not wrong:
        continue
    ids = tok(r["note"], r["trial"], truncation="longest_first", max_length=512)["input_ids"]
    if "exclusion criteria" not in tok.decode(ids).lower():
        continue
    out.append({"pid": k[0], "tid": k[1], "true": {1: "excluded", 2: "eligible"}[r["grade"]],
                "probs_nr_exc_eli": [round(x, 3) for x in avg], "note": r["note"],
                "title": section(r["trial"], "Title:", ["\nTarget conditions:"]),
                "inclusion": section(r["trial"], "Inclusion criteria:", ["\nExclusion criteria:"])[:1500],
                "exclusion": section(r["trial"], "Exclusion criteria:", [])[:1500]})
out.sort(key=lambda e: -max(e["probs_nr_exc_eli"][1:]))
json.dump(out, open(ROOT / "results" / "dl" / "examples.json", "w"), indent=1)
print(len(out), "confident eligible/excluded errors with the exclusion criteria in view")
for e in out[:8]:
    print(e["pid"], e["tid"], e["true"], e["probs_nr_exc_eli"], len(e["note"]), e["title"][:70])
