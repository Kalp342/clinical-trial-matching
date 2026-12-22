"""Demo: match one patient to trials, from the patient note to a ranked list.

Usage: uv run python src/demo.py trec_2022 trec-20225 [--live]
Search uses the saved search run (rebuilding the index takes minutes). The Jev trial judge runs
live with --live (20 calls, about 2 seconds); without it the saved calls are shown.
"""
import argparse
import json
import textwrap
import time
from concurrent.futures import ThreadPoolExecutor

import judges
from common import DATA, RESULTS, load_corpus, load_qrels, load_queries
from jev_trial import jev_trial
from run_e2e import trial_text

GOLD = {2: "eligible", 1: "excluded", 0: "not relevant", None: "no label"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cohort")
    ap.add_argument("patient")
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--topk", type=int, default=20)
    a = ap.parse_args()
    corpus, qrels, queries = load_corpus(a.cohort), load_qrels(a.cohort), load_queries(a.cohort)
    note = queries[a.patient]
    print("STEP 1  Patient note")
    print(textwrap.fill(note, 96, initial_indent="  ", subsequent_indent="  "))

    kw = json.load(open(DATA / a.cohort / "id2queries_luna.json"))[a.patient]["conditions"]
    print(f"\nSTEP 2  Luna writes a condition list for search ({len(kw)} conditions)")
    print(textwrap.fill(", ".join(kw), 96, initial_indent="  ", subsequent_indent="  "))

    runs = json.load(open(RESULTS / f"runs_{a.cohort}.json"))
    cand = runs["hybrid_kwluna"][a.patient][:a.topk]
    n_elig = sum(qrels[a.patient].get(t) == 2 for t in cand)
    print(f"\nSTEP 3  Search (BM25 + MedCPT, fused) returns the top {a.topk} of {len(corpus):,} trials")
    print(f"  Eligible trials in the first 10 of the search order: {sum(qrels[a.patient].get(t) == 2 for t in cand[:10])}")

    print(f"\nSTEP 4  The Jev trial judge reads each trial once ({'live calls' if a.live else 'saved calls'})")
    cache = judges.Cache(RESULTS / f"e2e_{a.cohort}_jev_trial.jsonl")
    t0 = time.time()
    if a.live:
        with ThreadPoolExecutor(10) as ex:
            res = list(ex.map(lambda t: jev_trial(note, trial_text(corpus[t])), cand))
        verdicts, usage = [r[0] for r in res], [r[1] for r in res]
    else:
        hits = [cache.get(f"{a.patient}|{t}") for t in cand]
        verdicts, usage = [h["verdict"] for h in hits], [h["usage"] for h in hits]
    wall = time.time() - t0
    tokens = sum(u["in"] for u in usage)
    usd = tokens * judges.PRICE["jev"]["in"] / 1e6
    gain = [2 * v["probs"]["eligible"] + v["probs"]["excluded"] for v in verdicts]
    order = sorted(range(len(cand)), key=lambda i: (-gain[i], i))

    print("\nSTEP 5  Ranked list (score = 2 x P(eligible) + P(excluded))")
    print(f"  {'#':>2} {'trial':12s} {'Jev verdict':13s} {'score':>5s} {'conf':>5s}  {'TREC label':12s} title")
    for r, i in enumerate(order[:10], 1):
        t, v = cand[i], verdicts[i]
        print(f"  {r:>2} {t:12s} {v['label']:13s} {gain[i]:5.2f} {v['confidence']:5.2f}  {GOLD[qrels[a.patient].get(t)]:12s} "
              f"{corpus[t]['title'][:44]}")
    top10 = [cand[i] for i in order[:10]]
    print(f"\n  Eligible trials in the first 10 after the judge: {sum(qrels[a.patient].get(t) == 2 for t in top10)} (search order: "
          f"{sum(qrels[a.patient].get(t) == 2 for t in cand[:10])})")
    lt = judges.Cache(RESULTS / f"e2e_{a.cohort}_luna_trial.jsonl")
    luna = [lt.get(f"{a.patient}|{t}") for t in cand]
    print(f"\nSTEP 6  Cost and time for this patient ({a.topk} trials)")
    print(f"  Jev trial judge : {tokens:,} input tokens, ${usd:.4f}, {sum(u['sec'] for u in usage):.1f} s of model time"
          + (f", {wall:.1f} s wall clock" if a.live else ""))
    if all(luna):
        lusd = sum(judges.cost(h["usage"], "luna") for h in luna)
        print(f"  Luna trial judge: ${lusd:.4f}, {sum(h['usage']['sec'] for h in luna):.1f} s of model time (saved calls)")


if __name__ == "__main__":
    main()
