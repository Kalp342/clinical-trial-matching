"""Final evaluation: every ranking system on every pool, with bootstrap intervals over patients.

Usage: uv run python src/final_eval.py trec_2021 [--rep 1]
Reads only saved calls (no API use). Writes results/final_eval_<cohort>[_rN].json.

Patient groups:
  trec_2021 "dev40"  the 40 patients used during development (Milestone 3)
  trec_2021 "new35"  the other 35 patients, first judged in the final run
  trec_2022 "test"   50 held-out patients, judged once
Thresholds for the selective systems are chosen on dev40 only (see select_on_dev) and then applied
unchanged to new35 and to trec_2022.
"""
import argparse
import json
import random
from pathlib import Path

import judges
from common import RESULTS, evaluate
from pools import make_pools
from run_e2e import parse_rules, rule_score, soft_score

ORDER = {"eligible": 2, "excluded": 1, "not relevant": 0}
REJECT = {"not included", "excluded"}
TOPK = 20


class Run:
    """All saved calls of one cohort and repeat, with scoring helpers."""

    def __init__(self, cohort, rep=1):
        sfx = "" if rep == 1 else f"_r{rep}"
        self.cohort = cohort
        self.corpus, self.qrels, self.pids, self.dev, self.pools = make_pools(cohort)
        c = lambda n: judges.Cache(RESULTS / f"e2e_{cohort}_{n}{sfx}.jsonl")  # noqa: E731
        self.jt, self.lt = c("jev_trial"), c("luna_trial")
        # rule judges are only run once; repeats reuse the first run for them
        c1 = lambda n: judges.Cache(RESULTS / f"e2e_{cohort}_{n}.jsonl")  # noqa: E731
        self.jr, self.lr = c1("jev_v2"), c1("luna_rules")

    # ---- single-pair scores (higher is better) ----
    def jev_gain(self, p, t):
        v = self.jt.get(f"{p}|{t}")["verdict"]
        return 2 * v["probs"]["eligible"] + v["probs"]["excluded"]

    def jev_conf(self, p, t):
        return self.jt.get(f"{p}|{t}")["verdict"]["confidence"]

    def jev_rel(self, p, t):
        return self.jt.get(f"{p}|{t}")["verdict"]["p_relevant"]

    def luna_gain(self, p, t):
        """Luna's label as a gain of 0, 1 or 2; its 0-100 score spreads trials inside a label."""
        v = self.lt.get(f"{p}|{t}")["verdict"]
        return ORDER[v["label"]] + (min(max(v["score"], 0), 100) / 100 - 0.5) * 0.98

    def rule_labels(self, cache, p, t, other=None, tau=None):
        out = {}
        for ctype in ("inclusion", "exclusion"):
            hit = cache.get(f"{p}|{t}|{ctype}")
            if not hit:
                continue
            labs = []
            for rid, x in hit["verdicts"].items():
                lab = x["label"]
                if other is not None and x.get("confidence", 1.0) < tau:
                    alt = other.get(f"{p}|{t}|{ctype}")
                    if alt and rid in alt["verdicts"]:
                        lab = alt["verdicts"][rid]["label"]
                labs.append(lab)
            out[ctype] = labs
        return out

    # ---- cost in USD and seconds for one pair ----
    def cost(self, cache, who, key):
        hit = cache.get(key)
        return (judges.cost(hit["usage"], who), hit["usage"]["sec"]) if hit else (0.0, 0.0)

    def pair_cost(self, system, p, t):
        jt = self.cost(self.jt, "jev", f"{p}|{t}")
        lt = self.cost(self.lt, "luna", f"{p}|{t}")
        jr = [self.cost(self.jr, "jev", f"{p}|{t}|{c}") for c in ("inclusion", "exclusion")]
        lr = [self.cost(self.lr, "luna", f"{p}|{t}|{c}") for c in ("inclusion", "exclusion")]
        add = lambda xs: (sum(x[0] for x in xs), sum(x[1] for x in xs))  # noqa: E731
        return {"jev_trial": jt, "luna_trial": lt, "jev_rules": add(jr), "luna_rules": add(lr)}[system]


def rank(ts, key):
    return sorted(ts, key=lambda t: tuple(-x for x in key(t)) + (ts.index(t),))


def systems_for(run, pool_name, pool, params):
    """Return {system name: ({pid: ranked trials}, {pid: (usd, sec)})} for one pool."""
    R, out = run, {}
    zero = {p: (0.0, 0.0) for p in pool}

    def per_patient_cost(parts, escalated=None):
        cost = {}
        for p, ts in pool.items():
            usd = sec = 0.0
            for name in parts:
                for t in ts:
                    if escalated is not None and name.startswith("luna") and t not in escalated[p]:
                        continue
                    c = R.pair_cost(name, p, t)
                    usd, sec = usd + c[0], sec + c[1]
            cost[p] = (usd, sec)
        return cost

    out["no judge"] = (dict(pool), zero)
    out["Luna trial judge"] = ({p: rank(ts, lambda t: (R.luna_gain(p, t),)) for p, ts in pool.items()}, per_patient_cost(["luna_trial"]))
    out["Jev trial judge"] = ({p: rank(ts, lambda t: (R.jev_gain(p, t),)) for p, ts in pool.items()}, per_patient_cost(["jev_trial"]))
    if pool_name == "bm25":
        return out
    out["Jev rule judge"] = ({p: rank(ts, lambda t: (rule_score(R.rule_labels(R.jr, p, t)),)) for p, ts in pool.items()},
                             per_patient_cost(["jev_rules"]))
    out["Jev rule judge, smaller penalty"] = ({p: rank(ts, lambda t: (soft_score(R.rule_labels(R.jr, p, t)),)) for p, ts in pool.items()},
                                              per_patient_cost(["jev_rules"]))
    out["Luna rule judge"] = ({p: rank(ts, lambda t: (rule_score(R.rule_labels(R.lr, p, t)),)) for p, ts in pool.items()},
                              per_patient_cost(["luna_rules"]))
    out["Jev rule judge + relevance gate"] = (
        {p: rank(ts, lambda t: (R.jev_rel(p, t) >= 0.5, rule_score(R.rule_labels(R.jr, p, t)))) for p, ts in pool.items()},
        per_patient_cost(["jev_rules", "jev_trial"]))
    # Rule-level selective use of Luna: Luna re-labels only some of Jev's rules
    def mixed(p, t, pick):
        labs, usd, sec = {}, 0.0, 0.0
        for ctype in ("inclusion", "exclusion"):
            hj, hl = R.jr.get(f"{p}|{t}|{ctype}"), R.lr.get(f"{p}|{t}|{ctype}")
            if not hj:
                continue
            out_l, n_esc = [], 0
            for rid, x in hj["verdicts"].items():
                lab = x["label"]
                if pick(x) and hl and rid in hl["verdicts"]:
                    lab, n_esc = hl["verdicts"][rid]["label"], n_esc + 1
                out_l.append(lab)
            labs[ctype] = out_l
            cj = R.cost(R.jr, "jev", f"{p}|{t}|{ctype}")
            cl = R.cost(R.lr, "luna", f"{p}|{t}|{ctype}")
            share = n_esc / max(len(hj["verdicts"]), 1)  # Luna would read only the escalated rules
            usd, sec = usd + cj[0] + cl[0] * share, sec + cj[1] + cl[1] * share
        return labs, usd, sec

    for name, pick in (("Jev rule judge, Luna on each rejection", lambda x: x["label"] in REJECT),
                       ("Jev rule judge, Luna if rule confidence < 0.55", lambda x: x.get("confidence", 1.0) < 0.55)):
        ranking, cost = {}, {}
        for p, ts in pool.items():
            m = {t: mixed(p, t, pick) for t in ts}
            ranking[p] = rank(ts, lambda t: (rule_score(m[t][0]),))
            cost[p] = (sum(v[1] for v in m.values()), sum(v[2] for v in m.values()))
        out[name] = (ranking, cost)
    # Trial-level selective use of Luna
    tau = params["tau"]
    esc = {p: {t for t in ts if R.jev_conf(p, t) < tau} for p, ts in pool.items()}
    out[f"Jev trial, Luna if confidence < {tau}"] = (
        {p: rank(ts, lambda t: (R.luna_gain(p, t) if t in esc[p] else R.jev_gain(p, t),)) for p, ts in pool.items()},
        per_patient_cost(["jev_trial", "luna_trial"], esc))
    tau2 = params["tau2"]
    esc2 = {p: {t for t in ts if R.jev_conf(p, t) < tau2} for p, ts in pool.items()}
    out[f"Jev trial, Luna second opinion if confidence < {tau2}"] = (
        {p: rank(ts, lambda t: ((R.jev_gain(p, t) + R.luna_gain(p, t)) / 2 if t in esc2[p] else R.jev_gain(p, t),)) for p, ts in pool.items()},
        per_patient_cost(["jev_trial", "luna_trial"], esc2))
    k = params["k"]
    top, ranked = {}, {}
    for p, ts in pool.items():
        by_jev = rank(ts, lambda t: (R.jev_gain(p, t),))
        top[p] = set(by_jev[:k])
        ranked[p] = rank(by_jev[:k], lambda t: (R.luna_gain(p, t),)) + by_jev[k:]
    out[f"Jev trial, Luna re-ranks Jev top {k}"] = (ranked, per_patient_cost(["jev_trial", "luna_trial"], top))
    out["Jev trial + Luna trial, average"] = (
        {p: rank(ts, lambda t: ((R.jev_gain(p, t) + R.luna_gain(p, t)) / 2,)) for p, ts in pool.items()},
        per_patient_cost(["jev_trial", "luna_trial"]))
    return out


def boot(values, n=10000, seed=0):
    rng = random.Random(seed)
    m = len(values)
    means = sorted(sum(values[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return [sum(values) / m, means[int(0.025 * n)], means[int(0.975 * n)]]


def summarise(run, group, params, pool_names=("search", "oracle", "bm25")):
    res = {}
    for pool_name in pool_names:
        pool = {p: run.pools[pool_name][p] for p in group}
        q = {p: {t: run.qrels[p].get(t, 0) for t in ts} for p, ts in pool.items()} if pool_name == "oracle" else {p: run.qrels[p] for p in pool}
        sysm = systems_for(run, pool_name, pool, params)
        per = {}
        res[pool_name] = {}
        for name, (ranking, cost) in sysm.items():
            _, pq = evaluate(ranking, q)
            per[name] = pq
            res[pool_name][name] = {
                "ndcg@10": boot([pq[p]["ndcg@10"] for p in group]),
                "p@10": boot([pq[p]["p@10"] for p in group]),
                "usd_per_patient": sum(c[0] for c in cost.values()) / len(group),
                "sec_per_patient": sum(c[1] for c in cost.values()) / len(group),
                "per_patient_ndcg": {p: pq[p]["ndcg@10"] for p in group},
            }
        base = "Luna trial judge"
        for name in sysm:
            if name != base:
                d = [per[name][p]["ndcg@10"] - per[base][p]["ndcg@10"] for p in group]
                res[pool_name][name]["diff_vs_luna_trial"] = boot(d) + [sum(x > 0 for x in d), sum(x < 0 for x in d)]
    return res


def accept_tables(run, group):
    """Trial-level decisions on the labelled pool, by true label, and the loss of eligible trials in the top 20."""
    R = run

    def rule_ok(cache, p, t):
        return not any(l in REJECT for ls in R.rule_labels(cache, p, t).values() for l in ls)

    judges_ = {
        "Luna trial judge": lambda p, t: R.lt.get(f"{p}|{t}")["verdict"]["label"] == "eligible",
        "Jev trial judge": lambda p, t: R.jt.get(f"{p}|{t}")["verdict"]["label"] == "eligible",
        "Luna rule judge": lambda p, t: rule_ok(R.lr, p, t),
        "Jev rule judge": lambda p, t: rule_ok(R.jr, p, t),
    }
    out = {"accept": {}, "funnel": {}, "label_3way": {}}
    for name, fn in judges_.items():
        out["accept"][name] = {}
        for grade, g in ((2, "eligible"), (1, "excluded"), (0, "irrelevant")):
            prs = [(p, t) for p in group for t in R.pools["oracle"][p] if R.qrels[p].get(t, 0) == grade]
            out["accept"][name][g] = [sum(fn(p, t) for p, t in prs), len(prs)]
    elig = [(p, t) for p in group for t in R.pools["search"][p] if R.qrels[p].get(t, 0) == 2]
    total = sum(1 for p in group for t, g in R.qrels[p].items() if g == 2 and t in R.corpus)
    out["funnel"] = {"eligible_all": total, "eligible_in_top20": len(elig),
                     **{f"kept by {n}": sum(fn(p, t) for p, t in elig) for n, fn in judges_.items()}}
    inv = {2: "eligible", 1: "excluded", 0: "not relevant"}
    for name, cache in (("Luna trial judge", R.lt), ("Jev trial judge", R.jt)):
        prs = [(p, t) for p in group for t in R.pools["oracle"][p]]
        ok = sum(cache.get(f"{p}|{t}")["verdict"]["label"] == inv[R.qrels[p].get(t, 0)] for p, t in prs)
        out["label_3way"][name] = [ok, len(prs)]
    n_rules = [sum(len(R.jr.get(k)["verdicts"]) for k in (f"{p}|{t}|inclusion", f"{p}|{t}|exclusion") if R.jr.get(k))
               for p in group for t in R.pools["oracle"][p]]
    out["rules_per_trial"] = sum(n_rules) / len(n_rules)
    return out


def select_on_dev(run):
    """Pick the confidence threshold and the re-rank depth on the 40 development patients only.

    Rule fixed in advance: the cheapest setting whose mean nDCG@10 on the search pool is within
    0.005 of the best setting of its family.
    """
    grid = {}
    for tau in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        s = summarise(run, run.dev, {"tau": tau, "tau2": 0.5, "k": 10}, ("search",))["search"][f"Jev trial, Luna if confidence < {tau}"]
        grid[f"tau={tau}"] = [s["ndcg@10"][0], s["usd_per_patient"]]
    for k in (5, 10, 15):
        s = summarise(run, run.dev, {"tau": 0.5, "tau2": 0.5, "k": k}, ("search",))["search"][f"Jev trial, Luna re-ranks Jev top {k}"]
        grid[f"k={k}"] = [s["ndcg@10"][0], s["usd_per_patient"]]
    for tau in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9):
        s = summarise(run, run.dev, {"tau": 0.5, "tau2": tau, "k": 10}, ("search",))["search"][f"Jev trial, Luna second opinion if confidence < {tau}"]
        grid[f"tau2={tau}"] = [s["ndcg@10"][0], s["usd_per_patient"]]

    def pick(prefix):
        fam = {n: v for n, v in grid.items() if n.split("=")[0] == prefix}
        best = max(v[0] for v in fam.values())
        ok = [(v[1], n) for n, v in fam.items() if v[0] >= best - 0.005]
        return min(ok)[1].split("=")[1]

    return {"tau": float(pick("tau")), "tau2": float(pick("tau2")), "k": int(pick("k")), "grid": grid}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cohort")
    ap.add_argument("--rep", type=int, default=1)
    ap.add_argument("--only", default="", help="evaluate one patient group only (for example dev40)")
    a = ap.parse_args()
    run = Run(a.cohort, a.rep)
    sel_path = RESULTS / "final_selected_params.json"
    if a.cohort == "trec_2021" and a.rep == 1:
        sel = select_on_dev(run)
        json.dump(sel, open(sel_path, "w"), indent=1)
    sel = json.load(open(sel_path))
    params = {"tau": sel["tau"], "tau2": sel["tau2"], "k": sel["k"]}
    groups = {"all75": run.pids, "dev40": run.dev, "new35": [p for p in run.pids if p not in set(run.dev)]} if a.cohort == "trec_2021" \
        else {"test50": run.pids}
    if a.only:
        groups = {a.only: groups[a.only]}
    out = {"cohort": a.cohort, "rep": a.rep, "params": params, "groups": {g: len(v) for g, v in groups.items()}}
    for g, pids in groups.items():
        out[g] = summarise(run, pids, params)
        out[g]["tables"] = accept_tables(run, pids)
    name = f"final_eval_{a.cohort}" + ("" if a.rep == 1 else f"_r{a.rep}") + (f"_{a.only}" if a.only else "")
    json.dump(out, open(RESULTS / f"{name}.json", "w"), indent=1)
    for g in groups:
        print(f"\n=== {a.cohort} {g} ({len(groups[g])} patients), tau={params['tau']}, k={params['k']} ===")
        for pool in ("bm25", "search", "oracle"):
            print(f"[{pool}]")
            for sname, s in out[g][pool].items():
                d = s.get("diff_vs_luna_trial")
                dtxt = f"  vs Luna trial {d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]" if d else ""
                print(f"  {sname:40s} nDCG {s['ndcg@10'][0]:.3f} [{s['ndcg@10'][1]:.3f}, {s['ndcg@10'][2]:.3f}]  P@10 {s['p@10'][0]:.3f}"
                      f"  ${s['usd_per_patient']:.4f}/patient{dtxt}")
        t = out[g]["tables"]
        print("accept by true label:", {n: {k: f"{v[0]}/{v[1]}" for k, v in d.items()} for n, d in t["accept"].items()})
        print("funnel:", t["funnel"], "| 3-way label accuracy:", t["label_3way"])


if __name__ == "__main__":
    main()
