"""Side experiment (after the Milestone 3 freeze): Jev as a trial judge.

One Jev request for each patient-trial pair, on the same 40 patients and the same two candidate
pools as run_e2e.py. Compared with the Luna trial judge and the Jev rule judge from the saved calls.

Usage: uv run python src/jev_trial.py trec_2021 [--project]
Ranking scores, fixed before the run:
  primary   expected gain from the three-way choice: 2 * P(eligible) + 1 * P(excluded)
  second    P(eligible) from a yes/no question
  third     P(relevant) + P(eligible) from two yes/no questions
"""
import argparse
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm

import judges
from common import RESULTS, evaluate, load_corpus, load_qrels, load_queries
from run_e2e import rule_score, trial_text

OPTIONS = {
    "eligible": "The patient has the condition the trial targets and meets the inclusion criteria, and no exclusion criterion applies.",
    "excluded": "The patient has the condition the trial targets, but fails an inclusion criterion or meets an exclusion criterion.",
    "not_relevant": "The trial targets a condition the patient does not have, or the note gives no basis to consider the trial.",
}


def jev_trial(note, text):
    from typesafe_sdk import Choice, Noul
    questions = {
        "verdict": Choice(instructions="Can the patient in `patient_note` enrol in the clinical trial in `trial`? "
                                       "If the note never mentions a medically important condition, assume the patient does not have it.",
                          criteria=OPTIONS),
        "eligible": Noul(instructions="The patient in `patient_note` meets the inclusion criteria of the clinical trial in `trial`, "
                                      "and no exclusion criterion applies."),
        "relevant": Noul(instructions="The clinical trial in `trial` targets a condition that the patient in `patient_note` has."),
    }
    t0 = time.time()
    resp = judges._retry(lambda: judges.jev_client().system_one(state={"patient_note": note, "trial": text}, questions=questions))
    v = resp.answers["verdict"]
    out = {"label": v.choice.replace("_", " "), "confidence": v.confidence,
           "probs": {k.replace("_", " "): p for k, p in v.probabilities.items()},
           "p_eligible": resp.answers["eligible"].noul, "p_relevant": resp.answers["relevant"].noul}
    usage = {"in": resp.usage.input_tokens, "out": resp.usage.output_tokens, "sec": time.time() - t0, "model": resp.model}
    return out, usage


def pools_for(cohort, patients, topk, run_name):
    """Same patient sample and pools as run_e2e.py (seed 0)."""
    corpus, qrels = load_corpus(cohort), load_qrels(cohort)
    runs = json.load(open(RESULTS / f"runs_{cohort}.json"))[run_name]
    rng = random.Random(0)
    pids = sorted(p for p in runs if p in qrels)
    pids = sorted(rng.sample(pids, min(patients, len(pids))))
    search, oracle = {}, {}
    for p in pids:
        search[p] = runs[p][:topk]
        pool = []
        for grade in (2, 1, 0):
            ids = sorted(t for t, g in qrels[p].items() if g == grade and t in corpus)
            pool += rng.sample(ids, min(10, len(ids)))
        rng.shuffle(pool)
        oracle[p] = pool
    return corpus, qrels, pids, {"search": search, "oracle": oracle}


def boot_ci(diffs, n=10000, seed=0):
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cohort")
    ap.add_argument("--patients", type=int, default=40)
    ap.add_argument("--topk", type=int, default=20)
    ap.add_argument("--run", default="hybrid_kwluna")
    ap.add_argument("--project", action="store_true")
    a = ap.parse_args()
    corpus, qrels, pids, pools = pools_for(a.cohort, a.patients, a.topk, a.run)
    queries = load_queries(a.cohort)
    pairs = sorted({(p, t) for pool in pools.values() for p, ts in pool.items() for t in ts})
    cache = judges.Cache(RESULTS / f"e2e_{a.cohort}_jev_trial.jsonl")
    lt = judges.Cache(RESULTS / f"e2e_{a.cohort}_luna_trial.jsonl")
    jr = judges.Cache(RESULTS / f"e2e_{a.cohort}_jev_v2.jsonl")

    def work(pair):
        p, t = pair
        key = f"{p}|{t}"
        if not cache.get(key):
            out, u = jev_trial(queries[p], trial_text(corpus[t]))
            cache.put(key, {"verdict": out, "usage": u})

    todo = pairs[:12] if a.project else pairs
    with ThreadPoolExecutor(16) as ex:
        list(tqdm(ex.map(work, todo), total=len(todo), desc="jev trial judge", mininterval=10))
    used = [cache.get(f"{p}|{t}") for p, t in todo]
    tin, sec = sum(c["usage"]["in"] for c in used), sum(c["usage"]["sec"] for c in used)
    usd = tin * judges.PRICE["jev"]["in"] / 1e6
    print(f"{len(used)} calls, {tin} input tokens, ${usd:.4f}, {sec / len(used):.2f}s per call, model {used[0]['usage']['model']}")
    if a.project:
        print(f"projected for {len(pairs)} pairs: ${usd * len(pairs) / len(todo):.2f}")
        return

    def jv(p, t):
        return cache.get(f"{p}|{t}")["verdict"]

    def lv(p, t):
        return lt.get(f"{p}|{t}")["verdict"]

    order = {"eligible": 2, "excluded": 1, "not relevant": 0}

    def jev_rule_score(p, t):
        v = {}
        for c in ("inclusion", "exclusion"):
            hit = jr.get(f"{p}|{t}|{c}")
            if hit:
                v[c] = [x["label"] for x in hit["verdicts"].values()]
        return rule_score(v)

    scorers = {
        "search order / random": None,
        "Luna trial judge": lambda p, t: (order[lv(p, t)["label"]], lv(p, t)["score"]),
        "Jev rule judge": lambda p, t: (jev_rule_score(p, t),),
        "Jev trial judge, primary (2*P(elig)+P(excl))": lambda p, t: (2 * jv(p, t)["probs"]["eligible"] + jv(p, t)["probs"]["excluded"],),
        "Jev trial judge, P(eligible) yes/no": lambda p, t: (jv(p, t)["p_eligible"],),
        "Jev trial judge, P(relevant)+P(eligible)": lambda p, t: (jv(p, t)["p_relevant"] + jv(p, t)["p_eligible"],),
    }
    report = {"patients": len(pids), "pairs": len(pairs), "usd": usd, "sec_per_call": sec / len(used)}
    for pool_name, pool in pools.items():
        q = {p: {t: qrels[p].get(t, 0) for t in ts} for p, ts in pool.items()} if pool_name == "oracle" else {p: qrels[p] for p in pool}
        per = {}
        print(f"\n[{'our search, top 20' if pool_name == 'search' else 'labelled pool'}]  {'system':46s}{'nDCG@10':>9s}{'P@10':>8s}")
        report[pool_name] = {}
        for name, fn in scorers.items():
            run = pool if fn is None else {p: sorted(ts, key=lambda t: tuple(-x for x in fn(p, t)) + (ts.index(t),)) for p, ts in pool.items()}
            m, per[name] = evaluate(run, q)
            report[pool_name][name] = {"ndcg@10": m["ndcg@10"], "p@10": m["p@10"]}
            print(f"{'':22s}{name:46s}{m['ndcg@10']:9.3f}{m['p@10']:8.3f}")
        base = "Luna trial judge"
        for name in list(scorers)[3:]:
            d = [per[name][p]["ndcg@10"] - per[base][p]["ndcg@10"] for p in pids]
            lo, hi = boot_ci(d)
            wins = sum(x > 0 for x in d)
            report[pool_name][name]["diff_vs_luna_trial"] = [sum(d) / len(d), lo, hi, wins]
            print(f"{'':22s}{name}: minus Luna trial judge = {sum(d) / len(d):+.3f} (95% interval {lo:+.3f} to {hi:+.3f}), better on {wins} of {len(pids)} patients")

    # How each trial judge labels trials of each true class (labelled pool)
    print("\nShare of labelled-pool trials that the judge calls eligible, by true label:")
    for name, lab in (("Luna trial judge", lambda p, t: lv(p, t)["label"]), ("Jev trial judge", lambda p, t: jv(p, t)["label"])):
        row = []
        for grade, g in ((2, "eligible"), (1, "excluded"), (0, "irrelevant")):
            prs = [(p, t) for p in pids for t in pools["oracle"][p] if qrels[p].get(t) == grade]
            k = sum(lab(p, t) == "eligible" for p, t in prs)
            row.append(f"{g} {k}/{len(prs)} ({k / len(prs):.0%})")
            report.setdefault("called_eligible", {}).setdefault(name, {})[g] = [k, len(prs)]
        print(f"  {name:18s} " + ", ".join(row))
    lt_used = [lt.get(f"{p}|{t}") for p, t in pairs]
    lusd = sum(judges.cost(c["usage"], "luna") for c in lt_used)
    lsec = sum(c["usage"]["sec"] for c in lt_used) / len(lt_used)
    report["luna_trial_usd"], report["luna_trial_sec_per_call"] = lusd, lsec
    print(f"\nCost for these {len(pairs)} pairs: Jev trial judge ${usd:.3f} ({sec / len(used):.2f}s per call), "
          f"Luna trial judge ${lusd:.3f} ({lsec:.2f}s per call)")
    json.dump(report, open(RESULTS / f"jev_trial_{a.cohort}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
