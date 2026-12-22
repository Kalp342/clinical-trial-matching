"""Final runs: judge every candidate pair of a cohort with the frozen judges. All calls are cached.

Usage: uv run python src/final_run.py trec_2021 [--judges jev_trial,luna_trial,jev_rules,luna_rules] [--rep 2]
--rep N writes to separate cache files (suffix _rN) so a repeat makes fresh calls.
The rule judges skip the bm25 pool (it is only needed for the floor and the planned baseline).
"""
import argparse
from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm

import judges
from common import RESULTS, load_queries
from jev_trial import jev_trial
from pools import make_pools
from run_e2e import parse_rules, trial_text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cohort")
    ap.add_argument("--judges", default="jev_trial,luna_trial,jev_rules,luna_rules")
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--threads", type=int, default=12)
    a = ap.parse_args()
    want = a.judges.split(",")
    sfx = "" if a.rep == 1 else f"_r{a.rep}"
    corpus, qrels, pids, _, pools = make_pools(a.cohort)
    queries = load_queries(a.cohort)
    files = {"jev_trial": f"e2e_{a.cohort}_jev_trial{sfx}.jsonl", "luna_trial": f"e2e_{a.cohort}_luna_trial{sfx}.jsonl",
             "jev_rules": f"e2e_{a.cohort}_jev_v2{sfx}.jsonl", "luna_rules": f"e2e_{a.cohort}_luna_rules{sfx}.jsonl"}
    cache = {k: judges.Cache(RESULTS / files[k]) for k in want}
    trial_pairs = sorted({(p, t) for pool in pools.values() for p, ts in pool.items() for t in ts})
    rule_pairs = sorted({(p, t) for name in ("search", "oracle") for p, ts in pools[name].items() for t in ts})
    jobs = []
    for p, t in trial_pairs:
        for j in ("jev_trial", "luna_trial"):
            if j in want and not cache[j].get(f"{p}|{t}"):
                jobs.append((j, p, t, None))
    for p, t in rule_pairs:
        m = corpus[t]["metadata"]
        for ctype in ("inclusion", "exclusion"):
            if not parse_rules(m.get(f"{ctype}_criteria")):
                continue
            for j in ("jev_rules", "luna_rules"):
                if j in want and not cache[j].get(f"{p}|{t}|{ctype}"):
                    jobs.append((j, p, t, ctype))
    jobs.sort(key=lambda x: (x[0].startswith("luna"), x[1], x[2]))  # fast Jev calls first
    print(f"{a.cohort}{sfx}: {len(pids)} patients, {len(trial_pairs)} pairs, {len(jobs)} calls to make", flush=True)

    def work(job):
        j, p, t, ctype = job
        d, note = corpus[t], queries[p]
        try:
            if j == "jev_trial":
                out, u = jev_trial(note, trial_text(d))
                cache[j].put(f"{p}|{t}", {"verdict": out, "usage": u})
            elif j == "luna_trial":
                out, u = judges.luna_trial(note, trial_text(d))
                cache[j].put(f"{p}|{t}", {"verdict": out, "usage": u})
            else:
                rd = dict(enumerate(parse_rules(d["metadata"].get(f"{ctype}_criteria"))))
                fn = judges.jev_rules if j == "jev_rules" else judges.luna_rules
                out, u = fn(note, d["title"], ctype, rd, "v2") if j == "jev_rules" else fn(note, d["title"], ctype, rd)
                cache[j].put(f"{p}|{t}|{ctype}", {"verdict" + "s": {str(k): v for k, v in out.items()}, "usage": u, "n_rules": len(rd)})
            return None
        except Exception as e:  # noqa: BLE001 - keep the run alive and report at the end
            return f"{j} {p} {t} {ctype}: {type(e).__name__}: {str(e)[:160]}"

    with ThreadPoolExecutor(a.threads) as ex:
        errs = [e for e in tqdm(ex.map(work, jobs), total=len(jobs), desc=f"{a.cohort}{sfx}", mininterval=30) if e]
    print(f"FINISHED {a.cohort}{sfx}: {len(jobs) - len(errs)} calls ok, {len(errs)} failed", flush=True)
    for e in errs[:20]:
        print("  FAILED", e, flush=True)


if __name__ == "__main__":
    main()
