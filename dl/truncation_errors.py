"""Do the judge's eligible/excluded confusions happen more often when the exclusion criteria are cut
off by the 512-token limit? Splits the labelled test pairs by whether the 'Exclusion criteria'
heading survives truncation, and reports error rates for each group, pooled over the given runs.
Usage: python dl/truncation_errors.py sweep_full_lr2e-5 full_s1 full_s2
"""
import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
rows = {(r["pid"], r["tid"]): r for r in map(json.loads, open(ROOT / "data" / "dl" / "test.jsonl"))}
tok = AutoTokenizer.from_pretrained("ncbi/MedCPT-Cross-Encoder")
kept = {}
for k, r in rows.items():
    if r["grade"] >= 0:
        ids = tok(r["note"], r["trial"], truncation="longest_first", max_length=512)["input_ids"]
        kept[k] = "exclusion criteria" in tok.decode(ids).lower()

stats = {True: {}, False: {}}
for tag in sys.argv[1:]:
    for line in open(ROOT / "results" / "dl" / "preds" / f"{tag}.jsonl"):
        p = json.loads(line)
        k = (p["pid"], p["tid"])
        if k not in kept:
            continue
        pred = max(range(3), key=lambda c: p["pred"][c])
        s = stats[kept[k]].setdefault(p["grade"], [0, 0, 0])
        s[pred] += 1

out = {}
for k, name in [(True, "exclusion_heading_kept"), (False, "exclusion_heading_cut")]:
    g = stats[k]
    n_exc, n_eli = sum(g.get(1, [0])), sum(g.get(2, [0]))
    out[name] = {"labelled_pairs": sum(sum(v) for v in g.values()) // max(len(sys.argv) - 1, 1),
                 "excluded_pred_eligible": g[1][2] / n_exc if n_exc else None,
                 "eligible_pred_excluded": g[2][1] / n_eli if n_eli else None,
                 "accuracy": sum(g[c][c] for c in g) / sum(sum(v) for v in g.values())}
print(json.dumps(out, indent=1))
json.dump(out, open(ROOT / "results" / "dl" / "truncation_errors.json", "w"), indent=1)
