"""How much of each input survives the 512-token limit? For each test pair, report whether the
'Exclusion criteria' heading is inside the first --max_len tokens of the (note, trial) input,
for the original trial text and for the criteria-first format.
Usage: python dl/truncation_stats.py
"""
import json
import sys
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import DATA, criteria_first  # noqa: E402


def main(max_len=512, crit_words=80):
    tok = AutoTokenizer.from_pretrained("ncbi/MedCPT-Cross-Encoder")
    rows = [json.loads(line) for line in open(DATA / "test.jsonl")]
    out = {}
    for fmt in ("original", "criteria_first"):
        full_len, kept_exc, kept_inc = [], [], []
        for r in rows:
            trial = r["trial"] if fmt == "original" else criteria_first(r["trial"], crit_words)
            enc = tok(r["note"], trial, truncation="longest_first", max_length=max_len)
            text = tok.decode(enc["input_ids"])
            full_len.append(len(tok(r["note"], trial)["input_ids"]))
            kept_exc.append("exclusion criteria" in text.lower())
            kept_inc.append("inclusion criteria" in text.lower())
        out[fmt] = {"median_full_tokens": float(np.median(full_len)),
                    "share_over_limit": float(np.mean([n > max_len for n in full_len])),
                    "share_inclusion_heading_kept": float(np.mean(kept_inc)),
                    "share_exclusion_heading_kept": float(np.mean(kept_exc))}
    print(json.dumps(out, indent=1))
    json.dump(out, open(Path(__file__).resolve().parent.parent / "results" / "dl" / "truncation_stats.json", "w"),
              indent=1)


if __name__ == "__main__":
    main()
