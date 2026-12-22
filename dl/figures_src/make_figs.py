import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
C = json.load(open("curves.json")); R = json.load(open("runs.json"))
BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f47230", "#9c9c9c", "#1f1f1f", "#6b6b6b"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#c8c8c8", "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
def grid(ax): ax.grid(axis="y", color="#ececec", lw=0.8); ax.set_axisbelow(True)

# Figure 1: learning curves (a, b) and trainable parameters against quality (c)
L = json.load(open("lora_runs.json"))
fig, ax = plt.subplots(1, 3, figsize=(10.2, 2.9), gridspec_kw={"width_ratios": [1, 1, 1.15]})
for tags, col, name in [(["sweep_full_lr2e-5", "full_s1", "full_s2"], BLUE, "Full"),
                        (["sweep_lora_lr1e-4", "lora_s1", "lora_s2"], ORANGE, "LoRA r16")]:
    for t in tags:
        c = np.array(C[t]["c"])
        ax[0].plot(c[:, 0], c[:, 1], color=col, lw=1.4, alpha=0.85)
        ax[1].plot(c[:, 0], c[:, 2], color=col, lw=1.4, alpha=0.85)
    last = np.mean([C[t]["c"][-1][1] for t in tags]); ax[0].text(2.05, last, name, color=INK, va="center", fontsize=7.5)
    lastv = np.mean([C[t]["c"][-1][2] for t in tags]); ax[1].text(2.05, lastv, name, color=INK, va="center", fontsize=7.5)
ax[0].set(xlabel="Epoch", ylabel="Training loss", title="(a) Training loss, 3 seeds each", xlim=(0, 2.55))
ax[1].set(xlabel="Epoch", ylabel="Validation nDCG@10", title="(b) Validation nDCG@10", xlim=(0, 2.55))
groups = [("lora_r4", "r4"), ("lora_r16", "r16"), ("lora_r64", "r64"), ("full", "full")]
def ms(g, i): v = [L[f"{g}_s{s}"][i] for s in range(3)]; return np.mean(v), np.std(v)
x = [L[f"{g}_s0"][4] for g, _ in groups]
for i, lab, col, mk in [(1, "Test nDCG@10 (search pool)", BLUE, "o"), (3, "Macro-F1 (labelled test pairs)", ORANGE, "s")]:
    m = [ms(g, i) for g, _ in groups]
    ax[2].errorbar(x, [v[0] for v in m], yerr=[v[1] for v in m], color=col, marker=mk, ms=5, lw=1.6, capsize=2.5, label=lab)
    ma = ms("lora_all16", i)
    ax[2].errorbar([L["lora_all16_s0"][4]], [ma[0]], yerr=[ma[1]], color=col, marker="D", ms=5, mfc="white", capsize=2.5, lw=0)
for (g, n), xx in zip(groups, x):
    ax[2].text(xx, 0.692, n, ha="center", fontsize=7, color=INK2)
ax[2].set_xscale("log"); ax[2].set_ylim(0.42, 0.71)
ax[2].set(xlabel="Trainable parameters (log scale)", ylabel="Score", title="(c) Capacity against quality (mean ± s.d.)")
ax[2].legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(0.0, 0.53))
for a in ax: grid(a); a.title.set_fontsize(8.5); a.title.set_color(INK)
fig.tight_layout(); fig.savefig("../paper/figures/fig_learning_curves.png", dpi=220)

# Figure 2: main comparison on test50
def ms(tags): v = [R[t][1] for t in tags]; return np.mean(v), np.std(v)
rows = [("Search only (no judge)", 0.598, 0, GRAY), ("MedCPT cross-encoder, zero-shot", 0.653, 0, BLUE),
        ("Fine-tuned, LoRA", *ms(["sweep_lora_lr1e-4", "lora_s1", "lora_s2"]), BLUE),
        ("Fine-tuned, full", *ms(["sweep_full_lr2e-5", "full_s1", "full_s2"]), BLUE),
        ("Jev trial judge (hosted API)", 0.740, 0, ORANGE), ("Luna trial judge (hosted API)", 0.746, 0, ORANGE)]
fig, ax = plt.subplots(figsize=(6.2, 2.6))
y = np.arange(len(rows))[::-1]
for yi, (n, m, s, col) in zip(y, rows):
    ax.barh(yi, m, height=0.55, color=col)
    if s: ax.errorbar(m, yi, xerr=s, color=INK, capsize=2.5, lw=1)
    ax.text(m + 0.006 + (s or 0), yi, f"{m:.3f}", va="center", fontsize=8, color=INK)
ax.set_yticks(y, [r[0] for r in rows]); ax.set_xlim(0.5, 0.79)
ax.set_xlabel("Test50 nDCG@10, search pool (TREC 2022, held out)")
ax.grid(axis="x", color="#ececec", lw=0.8); ax.set_axisbelow(True)
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=BLUE, label="Trained or run here"), Patch(color=ORANGE, label="Hosted API judges")],
          frameon=False, fontsize=7.5, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=2)
fig.tight_layout(); fig.savefig("../paper/figures/fig_main_comparison.png", dpi=220)

# Figure 3: data size
ns = [10, 25, 40, 60]
tags = {10: ["n10_s0", "n10_s1", "n10_s2"], 25: ["n25_s0", "n25_s1", "n25_s2"], 40: ["n40_s0", "n40_s1", "n40_s2"],
        60: ["sweep_full_lr2e-5", "full_s1", "full_s2"]}
m = [ms(tags[n])[0] for n in ns]; s = [ms(tags[n])[1] for n in ns]
fig, ax = plt.subplots(figsize=(4.4, 2.8))
ax.errorbar(ns, m, yerr=s, color=BLUE, marker="o", ms=5, lw=2, capsize=3)
for n, v in zip(ns, m): ax.text(n, v + 0.012, f"{v:.3f}", ha="center", fontsize=7.5, color=INK)
for v, lab, ls, dy, va in [(0.746, "Luna 0.746", ":", 0.003, "bottom"), (0.740, "Jev 0.740", "--", -0.003, "top"),
                           (0.598, "Search only 0.598", "-", 0.003, "bottom")]:
    ax.axhline(v, color=GRAY, lw=1, ls=ls); ax.text(64, v + dy, lab, va=va, fontsize=7.5, color=INK2)
ax.set(xticks=ns, xlabel="Training patients (TREC 2021); pairs: 4.6k, 11.9k, 18.9k, 28.7k",
       ylabel="Test50 nDCG@10", xlim=(5, 82), ylim=(0.57, 0.77))
grid(ax); fig.tight_layout(); fig.savefig("../paper/figures/fig_data_size.png", dpi=220)
print("ok")
