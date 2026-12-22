"""Build the patient-trial pairs for the deep learning experiments.

Splits (all patient-level, so no patient appears in two splits):
  train   60 TREC 2021 patients, every labelled pair (about 29k pairs)
  val     15 TREC 2021 patients, their search pool (top 20) and labelled pool
  test    the 50 TREC 2022 patients (test50), the same search and labelled pools that the
          Jev and Luna judges were scored on, so the results compare directly

Each pair also carries the saved Jev trial-judge probabilities when they were saved
(results/e2e_trec_202X_jev_trial.jsonl). These are used for the distillation experiment.

Usage: python dl/build_data.py            (writes data/dl/*.jsonl and data/dl/splits.json)
Needs data/trec_2021/corpus.jsonl and data/trec_2022/corpus.jsonl (see README).
"""
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from common import RESULTS, load_queries  # noqa: E402
from pools import make_pools  # noqa: E402

OUT = ROOT / "data" / "dl"


def trial_text(d):
    """Same trial text as src/run_e2e.py, which the Jev and Luna judges read (copied here so this
    script does not import the API clients)."""
    m = d["metadata"]
    return (f"Title: {d['title']}\nTarget conditions: {m.get('diseases_list', '')}\n"
            f"Summary: {m.get('brief_summary', '')}\nInclusion criteria:\n{m.get('inclusion_criteria', '')}\n"
            f"Exclusion criteria:\n{m.get('exclusion_criteria', '')}")[:12000]
N_VAL = 15
SPLIT_SEED = 0


def load_jev(cohort):
    path = RESULTS / f"e2e_{cohort}_jev_trial.jsonl"
    out = {}
    for line in open(path):
        if line.strip():
            d = json.loads(line)
            out[d["key"]] = d["verdict"]["probs"]
    return out


def row(pid, tid, notes, corpus, qrels, jev, pools=()):
    probs = jev.get(f"{pid}|{tid}")
    return {"pid": pid, "tid": tid, "note": notes[pid], "trial": trial_text(corpus[tid]),
            "grade": qrels.get(pid, {}).get(tid, -1),  # -1 = no TREC label (counts as 0 in nDCG)
            "jev": [probs["not relevant"], probs["excluded"], probs["eligible"]] if probs else None,
            "pools": list(pools)}


def write(name, rows):
    with open(OUT / f"{name}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    n_lab = sum(r["grade"] >= 0 for r in rows)
    print(f"{name:6s} {len(rows):6d} pairs, {n_lab} labelled, {len({r['pid'] for r in rows})} patients")


def pool_rows(pids, pools, notes, corpus, qrels, jev):
    rows, seen = [], {}
    for p in pids:
        for pool_name in ("search", "oracle"):
            for t in pools[pool_name][p]:
                key = (p, t)
                if key in seen:
                    seen[key]["pools"].append(pool_name)
                    continue
                r = row(p, t, notes, corpus, qrels, jev, [pool_name])
                seen[key] = r
                rows.append(r)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    corpus21, qrels21, pids21, _, pools21 = make_pools("trec_2021")
    corpus22, qrels22, pids22, _, pools22 = make_pools("trec_2022")
    notes21, notes22 = load_queries("trec_2021"), load_queries("trec_2022")
    jev21, jev22 = load_jev("trec_2021"), load_jev("trec_2022")

    rng = random.Random(SPLIT_SEED)
    order = sorted(pids21)
    rng.shuffle(order)
    val, train = sorted(order[:N_VAL]), order[N_VAL:]  # train keeps the shuffled order: the first k
    # patients form the k-patient subsets of the data-size experiment, so the subsets are nested.

    train_rows = [row(p, t, notes21, corpus21, qrels21, jev21)
                  for p in train for t in sorted(qrels21[p]) if t in corpus21]
    write("train", train_rows)
    write("val", pool_rows(val, pools21, notes21, corpus21, qrels21, jev21))
    write("test", pool_rows(pids22, pools22, notes22, corpus22, qrels22, jev22))
    json.dump({"train_order": train, "val": val, "test": pids22, "seed": SPLIT_SEED},
              open(OUT / "splits.json", "w"), indent=1)


if __name__ == "__main__":
    main()
