"""Run a judge over the 1,015 expert-labelled rules.

Usage: uv run python src/run_rules.py jev v2      -> results/judge_jev_v2.jsonl
       uv run python src/run_rules.py jev v1      -> results/judge_jev_v1.jsonl
       uv run python src/run_rules.py luna        -> results/judge_luna.jsonl
Add a number at the end to run only the first N patient-trial groups (smoke test).
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm

import judges
from common import RESULTS
from judge_eval import load_gold


def main(who, prompt="v2", limit=None):
    df = load_gold()
    name = f"judge_jev_{prompt}" if who == "jev" else ("judge_luna" if prompt == "v1" else f"judge_luna_{prompt}")
    cache = judges.Cache(RESULTS / f"{name}_calls.jsonl")
    groups = list(df.groupby(["patient_id", "trial_id", "criterion_type"], sort=False))
    if limit:
        groups = groups[:limit]

    def work(item):
        (pid, tid, ctype), g = item
        key = f"{pid}|{tid}|{ctype}"
        hit = cache.get(key)
        if hit:
            return hit
        rules = {int(r.annotation_id): r.criterion_text for r in g.itertuples()}
        note, title = g.note.iloc[0], g.trial_title.iloc[0]
        if who == "jev":
            out, usage = judges.jev_rules(note, title, ctype, rules, prompt)
        else:
            out, usage = judges.luna_rules(note, title, ctype, rules, prompt)
        return cache.put(key, {"verdicts": {str(k): v for k, v in out.items()}, "usage": usage, "n_rules": len(rules)})

    with ThreadPoolExecutor(8) as ex:
        calls = list(tqdm(ex.map(work, groups), total=len(groups), desc=name))

    rows, tin, tout, sec = [], 0, 0, 0.0
    for c in calls:
        tin += c["usage"]["in"]
        tout += c["usage"]["out"]
        sec += c["usage"]["sec"]
        for aid, v in c["verdicts"].items():
            rows.append({"annotation_id": int(aid), "label": v["label"], "confidence": v.get("confidence"),
                         "probs": v.get("probs"), "reason": v.get("reason"),
                         # share the call's tokens evenly over its rules for per-rule cost accounting
                         "tok_in": c["usage"]["in"] / c["n_rules"], "tok_out": c["usage"]["out"] / c["n_rules"],
                         "sec": c["usage"]["sec"] / c["n_rules"]})
    with open(RESULTS / f"{name}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    usd = judges.cost({"in": tin, "out": tout}, who)
    print(f"{name}: {len(rows)} rule verdicts from {len(calls)} calls, {tin} in / {tout} out tokens, "
          f"${usd:.4f}, {sec / max(len(calls), 1):.2f}s per call, model {calls[0]['usage']['model']}")


if __name__ == "__main__":
    a = sys.argv[1:]
    lim = int(a.pop()) if a and a[-1].isdigit() else None
    main(a[0], a[1] if len(a) > 1 else ("v2" if a[0] == "jev" else "v1"), lim)
