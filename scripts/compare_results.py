"""Compare two results folders. Usage: python scripts/compare_results.py <frozen_dir> <new_dir>
Numbers are compared with a tolerance of 1e-9. Timing fields are ignored. Exit code 1 if anything differs."""
import json
import math
import sys
from pathlib import Path

IGNORE = {"sec"}


def diff(a, b, path, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in IGNORE:
                continue
            if k not in a or k not in b:
                out.append(f"{path}/{k}: missing on one side")
            else:
                diff(a[k], b[k], f"{path}/{k}", out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append(f"{path}: list length {len(a)} vs {len(b)}")
        else:
            for i, (x, y) in enumerate(zip(a, b)):
                diff(x, y, f"{path}[{i}]", out)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if not (math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-9) or (math.isnan(a) and math.isnan(b))):
            out.append(f"{path}: {a} vs {b}")
    elif a != b:
        out.append(f"{path}: {str(a)[:60]} vs {str(b)[:60]}")


def load(p):
    if p.suffix == ".jsonl":
        return [json.loads(l) for l in open(p) if l.strip()]
    return json.load(open(p))


old, new = Path(sys.argv[1]), Path(sys.argv[2])
names = sys.argv[3:] or sorted(p.name for p in old.glob("*.json*") if not p.name.endswith("_calls.jsonl") and "e2e_trec_2021_" not in p.name or p.name.endswith("_bm25.json"))
bad = 0
for n in names:
    if not (new / n).exists():
        print(f"MISSING  {n}")
        bad += 1
        continue
    out = []
    diff(load(old / n), load(new / n), "", out)
    print(f"{'SAME    ' if not out else 'DIFFERENT'} {n}" + ("" if not out else f"  ({len(out)} differences, first: {out[0]})"))
    bad += bool(out)
sys.exit(1 if bad else 0)
