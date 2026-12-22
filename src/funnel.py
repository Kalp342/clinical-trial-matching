"""Where do eligible trials get lost, and which trials does each judge accept?

Usage: uv run python src/funnel.py trec_2021 --patients 40 --topk 20 --run hybrid_kwluna
Reads the caches written by run_e2e.py (no API calls) and uses only fully judged patients.
A rule judge "accepts" a trial when no inclusion rule fails and no exclusion rule applies.
The one-verdict judge accepts a trial when its label is "eligible".
"""
import argparse
import json
import random

import judges
from common import RESULTS, load_corpus, load_qrels
from run_e2e import parse_rules


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cohort")
    ap.add_argument("--patients", type=int, default=40)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--run", default="hybrid_kwluna")
    ap.add_argument("--jev-prompt", default="v2")
    a = ap.parse_args()
    corpus, qrels = load_corpus(a.cohort), load_qrels(a.cohort)
    runs = json.load(open(RESULTS / f"runs_{a.cohort}.json"))[a.run]
    rng = random.Random(0)
    pids = sorted(p for p in runs if p in qrels)
    pids = sorted(rng.sample(pids, min(a.patients, len(pids))))
    search, oracle = {}, {}
    for p in pids:  # same sampling order as run_e2e.py
        search[p] = runs[p][:a.topk]
        pool = []
        for grade in (2, 1, 0):
            ids = sorted(t for t, g in qrels[p].items() if g == grade and t in corpus)
            pool += rng.sample(ids, min(10, len(ids)))
        rng.shuffle(pool)
        oracle[p] = pool
    jev = judges.Cache(RESULTS / f"e2e_{a.cohort}_jev_{a.jev_prompt}.jsonl")
    lr = judges.Cache(RESULTS / f"e2e_{a.cohort}_luna_rules.jsonl")
    lt = judges.Cache(RESULTS / f"e2e_{a.cohort}_luna_trial.jsonl")

    def need(p, t):
        m = corpus[t]["metadata"]
        return [f"{p}|{t}|{c}" for c in ("inclusion", "exclusion") if parse_rules(m.get(f"{c}_criteria"))]

    def done(p, t):
        return lt.get(f"{p}|{t}") and all(jev.get(k) and lr.get(k) for k in need(p, t))

    pids = [p for p in pids if all(done(p, t) for t in search[p] + oracle[p])]

    def rule_accept(cache, p, t, tau=None, other=None):
        for k in need(p, t):
            for rid, v in cache.get(k)["verdicts"].items():
                lab = v["label"]
                if other is not None and lab in ("not included", "excluded"):  # Luna re-checks Jev's rejections
                    alt = other.get(k)["verdicts"].get(rid)
                    lab = alt["label"] if alt else lab
                if lab in ("not included", "excluded"):
                    return False
        return True

    judges_ = {
        "luna_one_verdict": lambda p, t: lt.get(f"{p}|{t}")["verdict"]["label"] == "eligible",
        "luna_rules": lambda p, t: rule_accept(lr, p, t),
        "jev_rules": lambda p, t: rule_accept(jev, p, t),
        "jev_luna_recheck": lambda p, t: rule_accept(jev, p, t, other=lr),
    }
    out = {"patients": len(pids)}
    # Funnel on the real search list
    elig_all = sum(1 for p in pids for t, g in qrels[p].items() if g == 2 and t in corpus)
    elig_top = [(p, t) for p in pids for t in search[p] if qrels[p].get(t) == 2]
    out["funnel"] = {"eligible_total": elig_all, f"eligible_in_top{a.topk}": len(elig_top)}
    for name, fn in judges_.items():
        out["funnel"][f"kept_by_{name}"] = sum(fn(p, t) for p, t in elig_top)
    # Acceptance by true label on the labelled pool
    out["accept_rate"] = {}
    for name, fn in judges_.items():
        row = {}
        for grade, gname in ((2, "eligible"), (1, "excluded"), (0, "not_relevant")):
            pairs = [(p, t) for p in pids for t in oracle[p] if qrels[p].get(t) == grade]
            row[gname] = [sum(fn(p, t) for p, t in pairs), len(pairs)]
        out["accept_rate"][name] = row
    # Rules per trial and how many trials have at least one rejecting rule, eligible trials only
    pairs = [(p, t) for p in pids for t in oracle[p] if qrels[p].get(t) == 2]
    n_rules = [sum(len(jev.get(k)["verdicts"]) for k in need(p, t)) for p, t in pairs]
    out["rules_per_eligible_trial"] = sum(n_rules) / max(len(n_rules), 1)
    json.dump(out, open(RESULTS / f"funnel_{a.cohort}.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
