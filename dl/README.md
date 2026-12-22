# Deep learning extension: a trained trial judge

Deep Learning (Fall 2026), Project 3. The matching system in the rest of this repository uses hosted
models (Jev and GPT-6 Luna) as the trial judge. Here we **train** a cross-encoder judge and ask:

1. Can a 110M-parameter cross-encoder, fine-tuned on TREC 2021 labels, rank trials for held-out
   TREC 2022 patients as well as the hosted judges (Jev 0.740, Luna 0.746 nDCG@10)?
2. Does parameter-efficient fine-tuning (LoRA) match full fine-tuning, and how does quality change with
   the number of trainable parameters (LoRA rank 4, 16, 64 on query/value; rank 16 on all layers)?
3. How much labelled data does the judge need?
4. Does training on Jev's probabilities (distillation) beat training on the TREC labels for the same pairs?
5. Failure analysis: does the 512-token input limit, which can cut off the exclusion criteria, cause the
   judge's eligible/excluded confusion? (`dl/truncation_stats.py`, `dl/truncation_errors.py`, and
   retraining with the criteria first: `--trial_format criteria_first`)

## Data and splits

| Split | Patients | Pairs | Use |
| --- | --- | --- | --- |
| train | 60 TREC 2021 | every labelled pair (28,680) | training; the first k patients form the nested k-patient subsets |
| val | 15 TREC 2021 | search pool (top 20) + labelled pool (701) | learning rate and checkpoint choice |
| test | 50 TREC 2022 (test50) | search pool + labelled pool (2,318) | reported once; the same pools the hosted judges were scored on |

The split is at patient level (seed 0, `dl/build_data.py`). The candidate pools come from
`src/pools.py`, so test numbers compare directly with the hosted judges' results.

## Model and training

- Base model: `ncbi/MedCPT-Cross-Encoder` (PubMedBERT, 110M parameters), input = patient note and
  trial text, 512 tokens, truncated from the longer side.
- Head: new 3-way linear layer (not relevant, excluded, eligible). Trials are ranked by the expected
  TREC gain 2 P(eligible) + P(excluded), the score that the Jev trial judge used.
- Loss: cross-entropy with inverse-frequency class weights (68% of training pairs are not relevant).
  Soft targets (Jev probabilities) use the same loss with the target distribution.
- AdamW, weight decay 0.01, linear warm-up (10%) and decay, batch 16, 2 epochs (at least 300
  steps), gradient clipping 1.0, bf16 on A100. Validation every 200 steps; the best validation
  checkpoint (search-pool nDCG@10) is evaluated on test.
- LoRA: rank 16, alpha 32, dropout 0.1, on the query and value projections; head trained in full.
  Capacity study: ranks 4 and 64 (alpha = 2 x rank) and rank 16 on every linear layer, at the rank-16 learning rate.
- Learning rate chosen on validation: full {1e-5, 2e-5, 5e-5}, LoRA {1e-4, 3e-4, 1e-3}.
- Three seeds (0, 1, 2) for every reported setting.

## Reproduce

```bash
bash dl/setup.sh                                   # venv, corpora, data/dl/*.jsonl, model weights
nohup bash dl/run_all.sh > logs/run_all.log 2>&1 &   # 39 runs, about 2.5 hours on one A100
python dl/aggregate.py                             # results/dl/tables.md and figures
python dl/truncation_errors.py sweep_full_lr2e-5 full_s1 full_s2   # errors split by truncation
python dl/examples.py sweep_full_lr2e-5 full_s1 full_s2            # confident failure examples
```

Single runs: `python dl/train.py --help`. Each run writes `results/dl/<tag>.json` (configuration,
learning curve, validation and test metrics) and `results/dl/preds/<tag>.jsonl` (test predictions).

## Report

`dl/paper/main.tex` (LaTeX, compiles with `latexmk -pdf`). Figures: `dl/figures_src/make_figs.py`.

## Compute

NYU HPC (burst), one NVIDIA A100-SXM4 40 GB, Python 3.9.18, torch 2.5.1, transformers 4.46.3,
peft 0.13.2.

## Acknowledgement

The training, data and aggregation scripts in this folder were written with the help of Claude
(Anthropic). We reviewed and ran the code and checked the evaluation: with
the saved Jev and Luna verdicts, `dl/aggregate.py` reproduces their test50 nDCG@10 (0.740 and 0.746).
