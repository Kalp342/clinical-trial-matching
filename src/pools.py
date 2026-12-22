"""Candidate pools for the final runs.

TREC 2021: the 40 patients of the Milestone 3 run keep exactly the pools they had (seed 0), so the
saved calls stay valid. The other 35 patients get pools from a second generator (seed 1).
TREC 2022: all 50 patients, seed 0.
Pools per patient:
  search   top-k trials of the frozen search run (hybrid_kwluna)
  bm25     top-k trials of BM25 on the raw note (floor and planned baseline)
  oracle   labelled pool: up to 10 eligible, 10 excluded, 10 irrelevant trials, shuffled
"""
import json
import random

from common import RESULTS, load_corpus, load_qrels


def _labelled_pool(rng, qrels_p, corpus):
    pool = []
    for grade in (2, 1, 0):
        ids = sorted(t for t, g in qrels_p.items() if g == grade and t in corpus)
        pool += rng.sample(ids, min(10, len(ids)))
    rng.shuffle(pool)
    return pool


def make_pools(cohort, topk=20, run_name="hybrid_kwluna", corpus=None, qrels=None):
    corpus = corpus or load_corpus(cohort)
    qrels = qrels or load_qrels(cohort)
    runs = json.load(open(RESULTS / f"runs_{cohort}.json"))
    all_pids = sorted(p for p in runs[run_name] if p in qrels)
    rng = random.Random(0)
    first = sorted(rng.sample(all_pids, 40)) if cohort == "trec_2021" else all_pids
    oracle = {p: _labelled_pool(rng, qrels[p], corpus) for p in first}
    rest = [p for p in all_pids if p not in set(first)]
    rng2 = random.Random(1)
    for p in rest:
        oracle[p] = _labelled_pool(rng2, qrels[p], corpus)
    pools = {"search": {p: runs[run_name][p][:topk] for p in all_pids},
             "bm25": {p: runs["bm25_note"][p][:topk] for p in all_pids},
             "oracle": oracle}
    return corpus, qrels, all_pids, first, pools
