"""End-to-end ranking on a TREC cohort: search, judge the candidates, re-rank.

Usage: uv run python src/run_e2e.py trec_2021 --patients 25 --topk 20 --run hybrid_note [--tau 0.7] [--project]
Two candidate pools per patient:
  search  the top-k trials of a saved retrieval run
  oracle  a labelled pool (up to 10 eligible, 10 excluded, 10 not relevant) = "perfect search"
Systems compared on each pool: search order only, one Luna verdict per trial, rule-by-rule with
Jev, rule-by-rule with Luna, and the Jev-first cascade.
--project judges 12 pairs, prints the projected cost of the full run, and stops.
"""
import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm

import judges
from common import RESULTS, evaluate, load_corpus, load_qrels, load_queries
from judge_eval import DISQUALIFYING

MAX_RULES = 25  # per type, per trial


def parse_rules(text):
    """Split a criteria block into rules the way TrialGPT does (blank-line separated)."""
    rules = []
    for part in (text or "").split("\n\n"):
        part = " ".join(part.split())
        low = part.lower()
        if len(part) < 5 or low.startswith("inclusion criteria") or low.startswith("exclusion criteria") or low == ":":
            continue
        rules.append(part.lstrip(": ").strip())
    return rules[:MAX_RULES]


def trial_text(d):
    m = d["metadata"]
    return (f"Title: {d['title']}\nTarget conditions: {m.get('diseases_list', '')}\n"
            f"Summary: {m.get('brief_summary', '')}\nInclusion criteria:\n{m.get('inclusion_criteria', '')}\n"
            f"Exclusion criteria:\n{m.get('exclusion_criteria', '')}")[:12000]


def rule_score(verdicts):
    """TrialGPT's linear aggregation without its LLM terms.

    verdicts: {"inclusion": [labels], "exclusion": [labels]}.
    score = share of inclusion rules met - 1 if any inclusion rule fails - 1 if any exclusion rule fires.
    """
    inc, exc = verdicts.get("inclusion", []), verdicts.get("exclusion", [])
    met = sum(l == "included" for l in inc) / len(inc) if inc else 0.0
    return met - (1 if any(l == "not included" for l in inc) else 0) - (1 if any(l == "excluded" for l in exc) else 0)


def soft_score(verdicts):
    """Softer aggregation: each failed rule costs its share instead of a flat -1 for any failure."""
    inc, exc = verdicts.get("inclusion", []), verdicts.get("exclusion", [])
    met = sum(l == "included" for l in inc) / len(inc) if inc else 0.0
    fail = sum(l == "not included" for l in inc) / len(inc) if inc else 0.0
    fire = sum(l == "excluded" for l in exc) / len(exc) if exc else 0.0
    return met - fail - fire


def prob_score(cache, p, t):
    """Jev only: use the option probabilities instead of the hard labels."""
    score = 0.0
    c = cache.get(f"{p}|{t}|inclusion")
    if c:
        pr = [v["probs"] for v in c["verdicts"].values()]
        score += sum(x["included"] for x in pr) / len(pr) - max(x["not included"] for x in pr)
    c = cache.get(f"{p}|{t}|exclusion")
    if c:
        score -= max(v["probs"]["excluded"] for v in c["verdicts"].values())
    return score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cohort")
    ap.add_argument("--patients", type=int, default=25)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--run", default="hybrid_note")
    ap.add_argument("--tau", type=float, default=0.7)
    ap.add_argument("--jev-prompt", default="v2")
    ap.add_argument("--project", action="store_true")
    ap.add_argument("--tag", default="", help="suffix for the output file name")
    ap.add_argument("--eval-only", action="store_true", help="no API calls: score the patients already fully judged")
    ap.add_argument("--skip", default="", help="comma list of judges to skip: jev,luna_rules,luna_trial")
    a = ap.parse_args()
    skip = set(filter(None, a.skip.split(",")))

    corpus, queries, qrels = load_corpus(a.cohort), load_queries(a.cohort), load_qrels(a.cohort)
    runs = json.load(open(RESULTS / f"runs_{a.cohort}.json"))[a.run]
    rng = random.Random(0)
    pids = sorted(p for p in runs if p in qrels)
    pids = sorted(rng.sample(pids, min(a.patients, len(pids))))

    pools = {"search": {}, "oracle": {}}
    for p in pids:
        pools["search"][p] = runs[p][:a.topk]
        pool = []
        for grade in (2, 1, 0):
            ids = sorted(t for t, g in qrels[p].items() if g == grade and t in corpus)
            pool += rng.sample(ids, min(10, len(ids)))
        rng.shuffle(pool)  # the oracle pool has no meaningful input order
        pools["oracle"][p] = pool
    pairs = sorted({(p, t) for pool in pools.values() for p, ts in pool.items() for t in ts})
    print(f"{a.cohort}: {len(pids)} patients, {len(pairs)} patient-trial pairs to judge")

    caches = {k: judges.Cache(RESULTS / f"e2e_{a.cohort}_{k}.jsonl")
              for k in (f"jev_{a.jev_prompt}", "luna_rules", "luna_trial")}
    jev_key = f"jev_{a.jev_prompt}"

    def work(pair):
        p, t = pair
        d, note = corpus[t], queries[p]
        rules = {"inclusion": parse_rules(d["metadata"].get("inclusion_criteria")),
                 "exclusion": parse_rules(d["metadata"].get("exclusion_criteria"))}
        for ctype, rs in rules.items():
            if not rs:
                continue
            rd = dict(enumerate(rs))
            key = f"{p}|{t}|{ctype}"
            if "jev" not in skip and not caches[jev_key].get(key):
                out, u = judges.jev_rules(note, d["title"], ctype, rd, a.jev_prompt)
                caches[jev_key].put(key, {"verdicts": {str(k): v for k, v in out.items()}, "usage": u, "n_rules": len(rd)})
            if "luna_rules" not in skip and not caches["luna_rules"].get(key):
                out, u = judges.luna_rules(note, d["title"], ctype, rd)
                caches["luna_rules"].put(key, {"verdicts": {str(k): v for k, v in out.items()}, "usage": u, "n_rules": len(rd)})
        key = f"{p}|{t}"
        if "luna_trial" not in skip and not caches["luna_trial"].get(key):
            out, u = judges.luna_trial(note, trial_text(d))
            caches["luna_trial"].put(key, {"verdict": out, "usage": u})

    if a.eval_only:
        def judged(p, t):
            m = corpus[t]["metadata"]
            need = [f"{p}|{t}|{c}" for c in ("inclusion", "exclusion") if parse_rules(m.get(f"{c}_criteria"))]
            return (caches["luna_trial"].get(f"{p}|{t}") and all(caches[jev_key].get(k) for k in need)
                    and all(caches["luna_rules"].get(k) for k in need))
        pids = [p for p in pids if all(judged(p, t) for pool in pools.values() for t in pool[p])]
        pools = {name: {p: pool[p] for p in pids} for name, pool in pools.items()}
        pairs = sorted({(p, t) for pool in pools.values() for p, ts in pool.items() for t in ts})
        print(f"eval-only: {len(pids)} fully judged patients, {len(pairs)} pairs")
        todo = []
    else:
        todo = pairs[:12] if a.project else pairs
    with ThreadPoolExecutor(16) as ex:
        list(tqdm(ex.map(work, todo), total=len(todo), desc="judging", mininterval=30))

    def spend(cache, who, only=None):
        tot = {"in": 0, "out": 0, "sec": 0.0, "calls": 0}
        for k, c in cache.data.items():
            if only is not None and tuple(k.split("|")[:2]) not in only:
                continue
            for f in ("in", "out", "sec"):
                tot[f] += c["usage"][f]
            tot["calls"] += 1
        tot["usd"] = judges.cost(tot, who)
        return tot

    if a.project:
        done = set(todo)
        scale = len(pairs) / len(todo)
        for name, who in ((jev_key, "jev"), ("luna_rules", "luna"), ("luna_trial", "luna")):
            s = spend(caches[name], who, done)
            print(f"{name:12s} {s['calls']:4d} calls on {len(todo)} pairs: ${s['usd']:.4f} -> "
                  f"projected ${s['usd'] * scale:.2f} for {len(pairs)} pairs, {s['sec'] / max(s['calls'], 1):.2f}s per call")
        return

    def labels(cache, p, t, cascade_from=None):
        v = {}
        for ctype in ("inclusion", "exclusion"):
            c = cache.get(f"{p}|{t}|{ctype}")
            if not c:
                continue
            ls = []
            for rid, x in c["verdicts"].items():
                lab = x["label"]
                if cascade_from is not None and x.get("confidence", 1.0) < a.tau:
                    alt = cascade_from.get(f"{p}|{t}|{ctype}")
                    if alt and rid in alt["verdicts"]:
                        lab = alt["verdicts"][rid]["label"]
                ls.append(lab)
            v[ctype] = ls
        return v

    report = {"args": vars(a), "patients": pids, "pairs": len(pairs)}
    order = {"eligible": 2, "excluded": 1, "not relevant": 0}
    for pool_name, pool in pools.items():
        q = {p: {t: qrels[p].get(t, 0) for t in ts} for p, ts in pool.items()} if pool_name == "oracle" \
            else {p: qrels[p] for p in pool}
        systems = {"search_only" if pool_name == "search" else "random_order": pool}
        if "luna_trial" not in skip:
            systems["luna_one_verdict"] = {
                p: sorted(ts, key=lambda t: (-order[caches["luna_trial"].get(f"{p}|{t}")["verdict"]["label"]],
                                             -caches["luna_trial"].get(f"{p}|{t}")["verdict"]["score"], ts.index(t)))
                for p, ts in pool.items()}
        if "jev" not in skip:
            systems["jev_rules"] = {p: sorted(ts, key=lambda t: (-rule_score(labels(caches[jev_key], p, t)), ts.index(t)))
                                    for p, ts in pool.items()}
        if "jev" not in skip:
            systems["jev_rules_soft"] = {p: sorted(ts, key=lambda t: (-soft_score(labels(caches[jev_key], p, t)), ts.index(t)))
                                         for p, ts in pool.items()}
            systems["jev_rules_prob"] = {p: sorted(ts, key=lambda t: (-prob_score(caches[jev_key], p, t), ts.index(t)))
                                         for p, ts in pool.items()}
        if "luna_rules" not in skip:
            systems["luna_rules_soft"] = {p: sorted(ts, key=lambda t: (-soft_score(labels(caches["luna_rules"], p, t)), ts.index(t)))
                                          for p, ts in pool.items()}
        if "luna_rules" not in skip:
            systems["luna_rules"] = {p: sorted(ts, key=lambda t: (-rule_score(labels(caches["luna_rules"], p, t)), ts.index(t)))
                                     for p, ts in pool.items()}
        if "jev" not in skip and "luna_rules" not in skip:
            systems[f"cascade_tau{a.tau}"] = {
                p: sorted(ts, key=lambda t: (-rule_score(labels(caches[jev_key], p, t, caches["luna_rules"])), ts.index(t)))
                for p, ts in pool.items()}
        report[pool_name] = {}
        print(f"\n[{pool_name} pool]  {'system':20s}{'ndcg@10':>9s}{'p@10':>8s}{'excl@10':>9s}")
        for name, run in systems.items():
            m, _ = evaluate(run, q)
            report[pool_name][name] = m
            print(f"{'':15s}{name:20s}{m['ndcg@10']:9.3f}{m['p@10']:8.3f}{m['excl@10']:9.3f}")

        # Trial-level safety: an eligible trial that a rule judge would remove (score < 0).
        for jname, cache in ((jev_key, caches[jev_key]), ("luna_rules", caches["luna_rules"])):
            if jname.split("_")[0] in skip or jname in skip:
                continue
            elig = [(p, t) for p, ts in pool.items() for t in ts if qrels[p].get(t) == 2]
            wrong = [(p, t) for p, t in elig if rule_score(labels(cache, p, t)) < 0]
            report[pool_name][f"{jname}_eligible_rejected"] = [len(wrong), len(elig)]
            print(f"{'':15s}{jname}: rejects {len(wrong)} of {len(elig)} eligible trials")

    used = {(p, t) for p, t in pairs}
    report["spend"] = {jev_key: spend(caches[jev_key], "jev", used), "luna_rules": spend(caches["luna_rules"], "luna", used),
                       "luna_trial": spend(caches["luna_trial"], "luna", used)}
    for k, s in report["spend"].items():
        print(f"{k:12s} {s['calls']} calls, ${s['usd']:.3f}, {s['sec'] / max(s['calls'], 1):.2f}s per call")
    json.dump(report, open(RESULTS / f"e2e_{a.cohort}{'_partial' if a.eval_only else ''}{a.tag}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
