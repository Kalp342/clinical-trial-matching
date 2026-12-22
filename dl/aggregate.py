"""Summarise the deep learning runs: tables (markdown and JSON) and figures for the report.

Reads results/dl/*.json and results/dl/preds/*.jsonl, plus the saved Jev and Luna trial-judge calls
(hosted judges) for the same test50 pools.
Writes results/dl/summary.json, results/dl/tables.md and results/dl/fig_*.png.
Usage: python dl/aggregate.py
"""
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "dl"))
from common import RESULTS, load_qrels  # noqa: E402
from train import label_metrics, rank_metrics  # noqa: E402

OUT = RESULTS / "dl"
ORDER = {"eligible": 2, "excluded": 1, "not relevant": 0}


def load(tag):
    f = OUT / f"{tag}.json"
    return json.load(open(f)) if f.exists() else None


def best_sweep(mode):
    runs = [(json.load(open(f)), f.stem) for f in OUT.glob(f"sweep_{mode}_lr*.json")]
    if not runs:
        return None
    return max(runs, key=lambda x: x[0]["val"]["search"]["ndcg@10"])[1]


def groups():
    g = {}
    bf, bl = best_sweep("full"), best_sweep("lora")
    g["Fine-tuned cross-encoder (full)"] = [t for t in [bf, "full_s1", "full_s2"] if t and load(t)]
    g["Fine-tuned cross-encoder (LoRA)"] = [t for t in [bl, "lora_s1", "lora_s2"] if t and load(t)]
    for n in (10, 25, 40):
        g[f"full, {n} patients"] = [f"n{n}_s{s}" for s in range(3) if load(f"n{n}_s{s}")]
    g["full, 60 patients"] = g["Fine-tuned cross-encoder (full)"]
    g["Jev-pairs, TREC labels"] = [f"jevpairs_trec_s{s}" for s in range(3) if load(f"jevpairs_trec_s{s}")]
    g["Jev-pairs, Jev probabilities"] = [f"jevpairs_jev_s{s}" for s in range(3) if load(f"jevpairs_jev_s{s}")]
    g["Zero-shot MedCPT cross-encoder"] = ["zeroshot"] if load("zeroshot") else []
    g["Criteria first (full)"] = [f"critfirst_s{s}" for s in range(3) if load(f"critfirst_s{s}")]
    return g


def judge_preds(cohort, who, rows):
    """Predictions of a saved hosted judge for the test rows, in the format of train.py."""
    cache = {}
    for line in open(RESULTS / f"e2e_{cohort}_{who}_trial.jsonl"):
        if line.strip():
            d = json.loads(line)
            cache[d["key"]] = d["verdict"]
    out = []
    for r in rows:
        v = cache.get(f"{r['pid']}|{r['tid']}")
        if v is None:
            out.append(None)
        elif who == "jev":
            p = v["probs"]
            out.append([p["not relevant"], p["excluded"], p["eligible"]])
        else:  # Luna: one-hot label, ranked by label then its 0-100 score (as in src/final_eval.py)
            g = ORDER[v["label"]]
            out.append(float(g + (min(max(v["score"], 0), 100) / 100 - 0.5) * 0.98))
    return out


def luna_label_metrics(rows, cache_rows):
    preds = [None if p is None else [float(round(p) == k) for k in range(3)] for p in cache_rows]
    keep = [(r, p) for r, p in zip(rows, preds) if p is not None]
    return label_metrics([r for r, _ in keep], [p for _, p in keep])


def boot_diff(a, b, n=10000, seed=0):
    """Paired bootstrap over patients of mean(a - b). a, b: {patient: value}."""
    keys = sorted(set(a) & set(b))
    d = [a[k] - b[k] for k in keys]
    rng = random.Random(seed)
    m = len(d)
    means = sorted(sum(d[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    return [sum(d) / m, means[int(0.025 * n)], means[int(0.975 * n)]]


def seed_mean_per_patient(tags, pool="search"):
    per = defaultdict(list)
    for t in tags:
        for q, v in load(t)["test"][pool]["per_patient_ndcg@10"].items():
            per[q].append(v)
    return {q: float(np.mean(v)) for q, v in per.items()}


def stat(tags, get):
    vals = [get(load(t)) for t in tags]
    vals = [v for v in vals if v is not None]
    return (float(np.mean(vals)), float(np.std(vals)), len(vals)) if vals else (float("nan"), 0.0, 0)


def fmt(s, digits=3):
    m, sd, n = s
    if n == 0 or m != m:
        return "–"
    return f"{m:.{digits}f}" if n == 1 else f"{m:.{digits}f} ± {sd:.{digits}f}"


def main():
    rows = [json.loads(line) for line in open(ROOT / "data" / "dl" / "test.jsonl")]
    qrels = load_qrels("trec_2022")
    g = groups()
    summary = {"groups": g, "systems": {}}
    md = []

    # Reference hosted judges, rescored here on exactly the same rows.
    ref = {}
    for who, name in [("jev", "Jev trial judge (hosted)"), ("luna", "Luna trial judge (hosted)")]:
        preds = judge_preds("trec_2022", who, rows)
        keep = [(r, p if p is not None else (0.0 if who == "luna" else [1.0, 0.0, 0.0])) for r, p in zip(rows, preds)]
        rm = rank_metrics([r for r, _ in keep], [p for _, p in keep], qrels)
        lm = label_metrics(rows, [p if p is not None else [1.0, 0.0, 0.0] for p in preds]) if who == "jev" \
            else luna_label_metrics(rows, preds)
        ref[name] = {**rm, **lm, "missing_pairs": sum(p is None for p in preds)}
    search_only = rank_metrics(rows, [0.0] * len(rows), qrels)

    # Table 1: main comparison.
    md.append("## Table 1. Test50 (TREC 2022, held out). Mean ± s.d. over 3 seeds\n")
    md.append("| System | nDCG@10 search pool | P@10 search pool | nDCG@10 labelled pool | Macro-F1 | "
              "Trainable params | Train min | Judge sec / patient |")
    md.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    md.append(f"| Search only, no judge | {search_only['search']['ndcg@10']:.3f} | "
              f"{search_only['search']['p@10']:.3f} | – | – | – | – | – |")
    for name, m in ref.items():
        md.append(f"| {name} | {m['search']['ndcg@10']:.3f} | {m['search']['p@10']:.3f} | "
                  f"{m['oracle']['ndcg@10']:.3f} | {m.get('macro_f1', float('nan')):.3f} | – | – | "
                  f"{'2' if 'Jev' in name else '48'} (API) |")
    for name in ["Zero-shot MedCPT cross-encoder", "Fine-tuned cross-encoder (full)", "Fine-tuned cross-encoder (LoRA)"]:
        tags = g[name]
        if not tags:
            continue
        r0 = load(tags[0])
        row = {k: stat(tags, f) for k, f in {
            "s": lambda r: r["test"]["search"]["ndcg@10"], "p": lambda r: r["test"]["search"]["p@10"],
            "o": lambda r: r["test"]["oracle"]["ndcg@10"], "f1": lambda r: r["test"].get("macro_f1"),
            "min": lambda r: r.get("train_sec", 0) / 60,
            "inf": lambda r: r["test"]["inference_sec_per_patient_20_trials"]}.items()}
        summary["systems"][name] = {k: v for k, v in row.items()}
        md.append(f"| {name} | {fmt(row['s'])} | {fmt(row['p'])} | {fmt(row['o'])} | {fmt(row['f1'])} | "
                  f"{r0.get('trainable_params', 0):,} | {fmt(row['min'], 1)} | {fmt(row['inf'], 2)} |")

    # Paired differences against the hosted judges (seed-averaged per-patient nDCG, search pool).
    md.append("\n## Table 2. Paired difference on test50 search pool, 95% bootstrap interval over patients\n")
    md.append("| System | vs Jev trial judge | vs Luna trial judge |")
    md.append("| --- | --- | --- |")
    jev_pp = ref["Jev trial judge (hosted)"]["search"]["per_patient_ndcg@10"]
    luna_pp = ref["Luna trial judge (hosted)"]["search"]["per_patient_ndcg@10"]
    summary["paired"] = {}
    for name in ["Zero-shot MedCPT cross-encoder", "Fine-tuned cross-encoder (full)", "Fine-tuned cross-encoder (LoRA)"]:
        if not g[name]:
            continue
        pp = seed_mean_per_patient(g[name])
        dj, dl = boot_diff(pp, jev_pp), boot_diff(pp, luna_pp)
        summary["paired"][name] = {"vs_jev": dj, "vs_luna": dl}
        md.append(f"| {name} | {dj[0]:+.3f} [{dj[1]:+.3f}, {dj[2]:+.3f}] | {dl[0]:+.3f} [{dl[1]:+.3f}, {dl[2]:+.3f}] |")

    # Table 3: data size. Table 4: distillation.
    md.append("\n## Table 3. Amount of training data (full fine-tuning, nested patient subsets)\n")
    md.append("| Training patients | Training pairs | Val nDCG@10 | Test nDCG@10 search | Test nDCG@10 labelled |")
    md.append("| --- | --- | --- | --- | --- |")
    size_curve = []
    for n in (10, 25, 40, 60):
        tags = g[f"full, {n} patients"]
        if not tags:
            continue
        s = stat(tags, lambda r: r["test"]["search"]["ndcg@10"])
        size_curve.append((n, s))
        md.append(f"| {n} | {load(tags[0])['n_train_pairs']:,} | {fmt(stat(tags, lambda r: r['val']['search']['ndcg@10']))} | "
                  f"{fmt(s)} | {fmt(stat(tags, lambda r: r['test']['oracle']['ndcg@10']))} |")
    md.append("\n## Table 4. Same training pairs, different targets (distillation from Jev)\n")
    md.append("| Targets | Training pairs | Test nDCG@10 search | Test nDCG@10 labelled | Macro-F1 |")
    md.append("| --- | --- | --- | --- | --- |")
    for name in ["Jev-pairs, TREC labels", "Jev-pairs, Jev probabilities"]:
        tags = g[name]
        if tags:
            md.append(f"| {name.split(', ')[1]} | {load(tags[0])['n_train_pairs']:,} | "
                      f"{fmt(stat(tags, lambda r: r['test']['search']['ndcg@10']))} | "
                      f"{fmt(stat(tags, lambda r: r['test']['oracle']['ndcg@10']))} | "
                      f"{fmt(stat(tags, lambda r: r['test'].get('macro_f1')))} |")

    # Table 5: failure analysis, share of labelled-pool trials judged eligible, by true label.
    md.append("\n## Table 5. Share of labelled-pool trials judged eligible, by true TREC label (test50)\n")
    md.append("| Judge | Eligible | Excluded | Not relevant |")
    md.append("| --- | --- | --- | --- |")
    for name, m in ref.items():
        a = m["oracle_accept_rate_by_true_label"]
        md.append(f"| {name} | {a['eligible']:.0%} | {a['excluded']:.0%} | {a['not relevant']:.0%} |")
    for name in ["Fine-tuned cross-encoder (full)", "Fine-tuned cross-encoder (LoRA)"]:
        if g[name]:
            vals = [load(t)["test"]["oracle_accept_rate_by_true_label"] for t in g[name]]
            avg = {k: np.mean([v[k] for v in vals]) for k in vals[0]}
            md.append(f"| {name} | {avg['eligible']:.0%} | {avg['excluded']:.0%} | {avg['not relevant']:.0%} |")

    # Table 6: input format (does the 512-token limit cut off the criteria?).
    md.append("\n## Table 6. Trial text format, full fine-tuning, 3 seeds (test50)\n")
    md.append("| Trial text | nDCG@10 search | nDCG@10 labelled | Macro-F1 | Eligible judged eligible | "
              "Excluded judged eligible |")
    md.append("| --- | --- | --- | --- | --- | --- |")
    for name, label in [("Fine-tuned cross-encoder (full)", "Original order (summary before criteria)"),
                        ("Criteria first (full)", "Criteria first, 80 words each")]:
        tags = g[name]
        if tags:
            acc = [load(t)["test"]["oracle_accept_rate_by_true_label"] for t in tags]
            md.append(f"| {label} | {fmt(stat(tags, lambda r: r['test']['search']['ndcg@10']))} | "
                      f"{fmt(stat(tags, lambda r: r['test']['oracle']['ndcg@10']))} | "
                      f"{fmt(stat(tags, lambda r: r['test'].get('macro_f1')))} | "
                      f"{np.mean([a['eligible'] for a in acc]):.0%} | {np.mean([a['excluded'] for a in acc]):.0%} |")
    ts = OUT / "truncation_stats.json"
    if ts.exists():
        t = json.load(open(ts))
        md.append(f"\nInputs over 512 tokens: {t['original']['share_over_limit']:.0%}. Exclusion heading inside the "
                  f"512-token window: {t['original']['share_exclusion_heading_kept']:.0%} (original order), "
                  f"{t['criteria_first']['share_exclusion_heading_kept']:.0%} (criteria first).")

    # Table 7: LoRA capacity (rank and adapted layers).
    md.append("\n## Table 7. Capacity study, 3 seeds (test50)\n")
    md.append("| Variant | Trainable params | Min / run | Final train loss | Val nDCG@10 | Test nDCG@10 | Labelled nDCG@10 | Macro-F1 |")
    md.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    bl = best_sweep("lora")
    for name, tags in [("LoRA r4 (q, v)", [f"lora_r4_s{s}" for s in range(3)]),
                       ("LoRA r16 (q, v)", [bl, "lora_s1", "lora_s2"]),
                       ("LoRA r64 (q, v)", [f"lora_r64_s{s}" for s in range(3)]),
                       ("LoRA r16 (all layers)", [f"lora_all16_s{s}" for s in range(3)]),
                       ("Full fine-tuning", g["Fine-tuned cross-encoder (full)"])]:
        tags = [t for t in tags if t and load(t)]
        if not tags:
            continue
        r0 = load(tags[0])
        md.append(f"| {name} | {r0['trainable_params']:,} | {fmt(stat(tags, lambda r: r['train_sec'] / 60), 1)} | "
                  f"{fmt(stat(tags, lambda r: r['curve'][-1]['train_loss']), 2)} | "
                  f"{fmt(stat(tags, lambda r: r['val']['search']['ndcg@10']))} | "
                  f"{fmt(stat(tags, lambda r: r['test']['search']['ndcg@10']))} | "
                  f"{fmt(stat(tags, lambda r: r['test']['oracle']['ndcg@10']))} | "
                  f"{fmt(stat(tags, lambda r: r['test'].get('macro_f1')))} |")

    summary["reference"] = {}
    for k, v in ref.items():
        summary["reference"][k] = {kk: vv for kk, vv in v.items() if kk not in ("search", "oracle")}
        summary["reference"][k].update(search_ndcg=v["search"]["ndcg@10"], oracle_ndcg=v["oracle"]["ndcg@10"])
    (OUT / "tables.md").write_text("\n".join(md) + "\n")
    json.dump(summary, open(OUT / "summary.json", "w"), indent=1, default=float)
    print("\n".join(md))
    figures(g, size_curve, ref)


def figures(g, size_curve, ref):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    jev = ref["Jev trial judge (hosted)"]["search"]["ndcg@10"]
    luna = ref["Luna trial judge (hosted)"]["search"]["ndcg@10"]

    # Learning curves: validation nDCG@10 (search pool) and training loss against epoch.
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    for name, color in [("Fine-tuned cross-encoder (full)", "#2a6fb0"), ("Fine-tuned cross-encoder (LoRA)", "#d1495b")]:
        for i, t in enumerate(g[name]):
            c = load(t)["curve"]
            lab = name.split("(")[1].rstrip(")") if i == 0 else None
            ax[0].plot([p["epoch"] for p in c], [p["train_loss"] for p in c], color=color, alpha=0.7, label=lab)
            ax[1].plot([p["epoch"] for p in c], [p["val_ndcg_search"] for p in c], color=color, alpha=0.7, label=lab)
    ax[0].set(xlabel="Epoch", ylabel="Training loss (weighted cross-entropy)", title="Training loss")
    ax[1].set(xlabel="Epoch", ylabel="Validation nDCG@10 (search pool)", title="Validation ranking quality")
    for a in ax:
        a.legend(frameon=False)
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(OUT / "fig_learning_curves.png", dpi=200)

    # Data size against test nDCG@10, with the two hosted judges as reference lines.
    if size_curve:
        fig, ax = plt.subplots(figsize=(5, 3.6))
        xs = [n for n, _ in size_curve]
        ax.errorbar(xs, [s[0] for _, s in size_curve], yerr=[s[1] for _, s in size_curve], marker="o",
                    color="#2a6fb0", capsize=3, label="Fine-tuned cross-encoder (mean ± s.d., 3 seeds)")
        ax.axhline(jev, color="#7a7a7a", ls="--", lw=1)
        ax.text(xs[-1], jev, " Jev", va="center", fontsize=8, color="#555")
        ax.axhline(luna, color="#7a7a7a", ls=":", lw=1)
        ax.text(xs[-1], luna, " Luna", va="center", fontsize=8, color="#555")
        ax.set(xlabel="Training patients (TREC 2021)", ylabel="Test50 nDCG@10 (search pool)", xticks=xs)
        ax.spines[["top", "right"]].set_visible(False)
        ax.legend(frameon=False, fontsize=8, loc="lower right")
        fig.tight_layout()
        fig.savefig(OUT / "fig_data_size.png", dpi=200)


if __name__ == "__main__":
    main()
