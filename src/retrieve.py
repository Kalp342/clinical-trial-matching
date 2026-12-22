"""Retrieval runs: BM25, MedCPT dense, and reciprocal-rank fusion, on raw notes or keyword queries.

Usage: uv run python src/retrieve.py trec_2021
Writes results/retrieval_<cohort>.json (metrics) and results/runs_<cohort>.json (top-1000 lists).
"""
import json
import sys
from collections import defaultdict

import bm25s
import numpy as np
import Stemmer
import torch
from tqdm import tqdm
from transformers import AutoModel, AutoTokenizer

from common import DATA, RESULTS, evaluate, load_corpus, load_keyword_queries, load_qrels, load_queries

TOPK = 1000
RRF_K = 20  # TrialGPT's default


def doc_text(d):
    return f"{d['title']}. {d['text']}"


def bm25_index(ids, corpus):
    stemmer = Stemmer.Stemmer("english")
    # Title repeated 3x and listed conditions 2x, as in the TrialGPT indexer.
    texts = []
    for i in ids:
        d = corpus[i]
        cond = d["metadata"].get("diseases_list", "")
        texts.append(" ".join([d["title"]] * 3 + [str(cond)] * 2 + [d["text"]]))
    toks = bm25s.tokenize(texts, stopwords="en", stemmer=stemmer, show_progress=False)
    retriever = bm25s.BM25()
    retriever.index(toks, show_progress=False)
    return retriever, stemmer


def bm25_search(retriever, stemmer, ids, queries, k=TOPK):
    out = []
    toks = bm25s.tokenize(queries, stopwords="en", stemmer=stemmer, show_progress=False)
    res, _ = retriever.retrieve(toks, k=k, show_progress=False)
    for row in res:
        out.append([ids[j] for j in row])
    return out


@torch.no_grad()
def encode(texts, model_name, max_length, batch_size=32, pair_titles=None):
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).to(device).eval()
    embs = []
    order = np.argsort([-len(t) for t in texts])  # length-sorted batches
    for s in tqdm(range(0, len(texts), batch_size), desc=model_name.split("/")[-1]):
        idx = order[s:s + batch_size]
        if pair_titles is not None:
            batch = [[pair_titles[i], texts[i]] for i in idx]
        else:
            batch = [texts[i] for i in idx]
        enc = tok(batch, truncation=True, padding=True, return_tensors="pt", max_length=max_length).to(device)
        e = model(**enc).last_hidden_state[:, 0, :].float().cpu().numpy()
        embs.append((idx, e))
    out = np.zeros((len(texts), embs[0][1].shape[1]), dtype=np.float32)
    for idx, e in embs:
        out[idx] = e
    return out


def dense_search(doc_emb, q_emb, ids, k=TOPK):
    scores = q_emb @ doc_emb.T
    top = np.argsort(-scores, axis=1)[:, :k]
    return [[ids[j] for j in row] for row in top]


def rrf(lists, weights=None, k=RRF_K, topk=TOPK):
    weights = weights or [1.0] * len(lists)
    score = defaultdict(float)
    for lst, w in zip(lists, weights):
        for rank, d in enumerate(lst):
            score[d] += w / (rank + 1 + k)
    return [d for d, _ in sorted(score.items(), key=lambda x: -x[1])][:topk]


def main(cohort):
    corpus = load_corpus(cohort)
    queries = load_queries(cohort)
    qrels = load_qrels(cohort)
    kw = load_keyword_queries(cohort)
    ids = sorted(corpus)
    pids = [p for p in queries if p in qrels]
    print(f"{cohort}: {len(ids)} trials, {len(pids)} patients with labels")

    retriever, stemmer = bm25_index(ids, corpus)
    runs = {}

    # 1. BM25 on the raw patient note
    res = bm25_search(retriever, stemmer, ids, [queries[p] for p in pids])
    runs["bm25_note"] = dict(zip(pids, res))

    # 2. Dense MedCPT on the raw note
    emb_path = RESULTS / f"medcpt_docs_{cohort}.npy"
    if emb_path.exists():
        doc_emb = np.load(emb_path)
    else:
        doc_emb = encode([corpus[i]["text"] for i in ids], "ncbi/MedCPT-Article-Encoder", 512,
                         pair_titles=[corpus[i]["title"] for i in ids])
        np.save(emb_path, doc_emb)
    q_emb = encode([queries[p] for p in pids], "ncbi/MedCPT-Query-Encoder", 512)
    res = dense_search(doc_emb, q_emb, ids)
    runs["medcpt_note"] = dict(zip(pids, res))

    # 3. Hybrid on the raw note
    runs["hybrid_note"] = {p: rrf([runs["bm25_note"][p], runs["medcpt_note"][p]]) for p in pids}

    # 4-7. Keyword queries: one search per condition, fused with weight 1/(position+1)
    def keyword_runs(kw, tag):
        flat = [(p, i, c) for p in pids for i, c in enumerate(kw.get(p, [])[:32])]
        kw_bm25 = bm25_search(retriever, stemmer, ids, [c for _, _, c in flat])
        kw_emb = encode([c for _, _, c in flat], "ncbi/MedCPT-Query-Encoder", 256)
        kw_dense = dense_search(doc_emb, kw_emb, ids)
        by_p = defaultdict(lambda: {"b": [], "d": [], "w": []})
        for (p, i, _), b, d in zip(flat, kw_bm25, kw_dense):
            by_p[p]["b"].append(b)
            by_p[p]["d"].append(d)
            by_p[p]["w"].append(1.0 / (i + 1))
        for name in ("bm25", "medcpt", "hybrid"):
            runs[f"{name}_{tag}"] = {}
        for p in pids:
            e = by_p[p]
            if not e["w"]:  # no keywords parsed: fall back to the note
                for name in ("bm25", "medcpt", "hybrid"):
                    runs[f"{name}_{tag}"][p] = runs[f"{name}_note"][p]
                continue
            runs[f"bm25_{tag}"][p] = rrf(e["b"], e["w"])
            runs[f"medcpt_{tag}"][p] = rrf(e["d"], e["w"])
            runs[f"hybrid_{tag}"][p] = rrf(e["b"] + e["d"], e["w"] + e["w"])
        runs[f"hybrid_note+{tag}"] = {p: rrf([runs["hybrid_note"][p], runs[f"hybrid_{tag}"][p]]) for p in pids}

    keyword_runs(kw, "keywords")  # GPT-4 lists published with TrialGPT
    luna_path = DATA / cohort / "id2queries_luna.json"
    if luna_path.exists():        # our own lists from keyword_gen.py
        luna_kw = {p: [c for c in d["conditions"] if c.strip()] for p, d in json.load(open(luna_path)).items()}
        keyword_runs(luna_kw, "kwluna")

    metrics, per_q = {}, {}
    for name, run in runs.items():
        metrics[name], per_q[name] = evaluate(run, qrels)
    json.dump(metrics, open(RESULTS / f"retrieval_{cohort}.json", "w"), indent=1)
    json.dump(per_q, open(RESULTS / f"retrieval_perq_{cohort}.json", "w"))
    json.dump(runs, open(RESULTS / f"runs_{cohort}.json", "w"))

    cols = ["ndcg@10", "p@10", "excl@10", "judged@10", "recall@50", "recall@100", "recall@500"]
    print(f"{'run':26s}" + "".join(f"{c:>11s}" for c in cols))
    for name, m in metrics.items():
        print(f"{name:26s}" + "".join(f"{m[c]:11.3f}" for c in cols))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "trec_2021")
