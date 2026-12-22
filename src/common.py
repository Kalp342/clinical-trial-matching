"""Shared data loading and ranking metrics for the trial-matching project."""
import ast
import json
import math
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
RESULTS.mkdir(exist_ok=True)


def load_corpus(cohort):
    """Return {trial_id: {"title", "text", "metadata"}} for the judged-trial corpus."""
    corpus = {}
    with open(DATA / cohort / "corpus.jsonl") as f:
        for line in f:
            d = json.loads(line)
            corpus[d["_id"]] = d
    return corpus


def load_queries(cohort):
    """Return {patient_id: raw patient note}."""
    queries = {}
    with open(DATA / cohort / "queries.jsonl") as f:
        for line in f:
            d = json.loads(line)
            queries[d["_id"]] = d["text"]
    return queries


def load_keyword_queries(cohort, model="gpt-4-turbo"):
    """Return {patient_id: [condition, ...]} from the TrialGPT repo's cached keyword lists."""
    raw = json.load(open(DATA / cohort / "id2queries.json"))
    out = {}
    for pid, d in raw.items():
        val = d.get(model)
        if isinstance(val, str):
            try:
                val = json.loads(val)
            except json.JSONDecodeError:
                try:
                    val = ast.literal_eval(val)
                except (ValueError, SyntaxError):
                    val = {}
        out[pid] = [c for c in (val or {}).get("conditions", []) if isinstance(c, str) and c.strip()]
    return out


def load_qrels(cohort):
    """Return {patient_id: {trial_id: 0|1|2}}. 0 not relevant, 1 excluded, 2 eligible."""
    qrels = defaultdict(dict)
    with open(DATA / cohort / "qrels" / "test.tsv") as f:
        next(f)
        for line in f:
            q, d, s = line.rstrip("\n").split("\t")
            qrels[q][d] = int(s)
    return dict(qrels)


def _dcg(gains):
    return sum(g / math.log2(i + 2) for i, g in enumerate(gains))


def evaluate(run, qrels, ks=(50, 100, 500)):
    """run: {patient_id: [trial_id ranked best first]}. Returns macro-averaged metrics.

    ndcg@10      official TREC CT measure, gains 2 (eligible) / 1 (excluded) / 0.
    p@10         official: only eligible trials count as hits.
    judged@10    share of the top 10 that has any TREC label (unjudged counts as 0 gain).
    ndcg@10_j    same nDCG after dropping unjudged trials from the ranking.
    p@10_j       same P@10 after dropping unjudged trials.
    excl@10      share of top 10 labelled "excluded" (patient matches topic but is ruled out).
    recall@k     share of the patient's eligible trials found in the top k.
    """
    per_q = defaultdict(dict)
    for q, rels in qrels.items():
        ranked = run.get(q, [])
        ideal = sorted(rels.values(), reverse=True)[:10]
        idcg = _dcg(ideal)
        top = ranked[:10]
        per_q[q]["ndcg@10"] = _dcg([rels.get(d, 0) for d in top]) / idcg if idcg else 0.0
        per_q[q]["p@10"] = sum(rels.get(d, 0) == 2 for d in top) / 10
        per_q[q]["excl@10"] = sum(rels.get(d, 0) == 1 for d in top) / 10
        per_q[q]["judged@10"] = sum(d in rels for d in top) / 10
        judged = [d for d in ranked if d in rels][:10]
        per_q[q]["ndcg@10_j"] = _dcg([rels[d] for d in judged]) / idcg if idcg else 0.0
        per_q[q]["p@10_j"] = sum(rels[d] == 2 for d in judged) / 10
        n_elig = sum(v == 2 for v in rels.values())
        for k in ks:
            if n_elig:
                per_q[q][f"recall@{k}"] = sum(rels.get(d, 0) == 2 for d in ranked[:k]) / n_elig
    keys = ["ndcg@10", "p@10", "excl@10", "judged@10", "ndcg@10_j", "p@10_j"] + [f"recall@{k}" for k in ks]
    agg = {}
    for key in keys:
        vals = [m[key] for m in per_q.values() if key in m]
        agg[key] = sum(vals) / len(vals) if vals else float("nan")
    agg["n_patients"] = len(per_q)
    return agg, dict(per_q)
