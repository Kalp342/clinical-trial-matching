# Can a Small Trained Judge Replace a Hosted Model? Clinical Trial Matching on TREC

Team: Kalp Patel (kpp10037), Rishi Ajith (ra4344). New York University, Fall 2026.

**Report:** [`dl/paper/main.pdf`](dl/paper/main.pdf) (LaTeX source in `dl/paper/`).

A matching system ranks clinical trials for a patient note in two steps: **search** (BM25 + MedCPT
retrieval with an LLM-written condition list) and a **judge** that reads each candidate trial. This
repository holds both steps. The deep learning study in `dl/` replaces the hosted judges (Jev and
GPT-6 Luna) with a **fine-tuned MedCPT cross-encoder** and runs four controlled studies on it.

## Main results (50 held-out TREC 2022 patients, nDCG@10, mean ± s.d. over 3 seeds)

| System | Test nDCG@10 | Trainable params | Judge time / patient |
| --- | --- | --- | --- |
| Search only | 0.598 | – | – |
| MedCPT cross-encoder, zero-shot | 0.653 | 0 | 0.03 s |
| Fine-tuned, LoRA r=64 (query/value) | 0.663 ± 0.008 | 2.4M | 0.03 s |
| Fine-tuned, full | 0.666 ± 0.007 | 109.5M | 0.03 s |
| Jev trial judge (hosted API) | 0.740 | – | 2 s |
| GPT-6 Luna trial judge (hosted API) | 0.746 | – | 48 s |

Controlled studies: full fine-tuning against LoRA with ranks 4/16/64 and all-layer adapters; amount
of training data (10/25/40/60 patients); distillation from Jev's probabilities; and a failure analysis
that tests (and rejects) the hypothesis that the 512-token limit causes the eligible/excluded confusion.

## Repository layout

| Path | Content |
| --- | --- |
| `dl/` | **Deep learning study**: data building, training (full / LoRA / zero-shot), evaluation, failure analysis, report. See [`dl/README.md`](dl/README.md). |
| `results/dl/` | Every trained-judge run: config, learning curve, validation and test metrics (`<tag>.json`), test predictions (`preds/`), summary tables (`tables.md`) |
| `src/` | Search pipeline and hosted judges (BM25, MedCPT, rank fusion, patient pools, evaluation) |
| `scripts/` | One-command reproduction of the search step and of the hosted-judge results |
| `results/` | Saved search runs and every saved hosted-model call (about 58,000), used as the reference judges |
| `data/` | Patient notes, TREC labels, LLM condition lists, physician-labelled criteria |

## Reproduce the deep learning study

Needs one GPU (we used an NVIDIA A100 40 GB on NYU HPC; the full study is about 2.5 GPU-hours).

```bash
bash scripts/unpack_results.sh                     # unpack the six gzipped result files
bash dl/setup.sh                                     # venv, trial corpora, data/dl/*.jsonl, model weights
nohup bash dl/run_all.sh > logs/run_all.log 2>&1 &   # all 39 runs; finished runs are skipped
python dl/aggregate.py                               # results/dl/tables.md
python dl/truncation_errors.py sweep_full_lr2e-5 full_s1 full_s2
python dl/examples.py sweep_full_lr2e-5 full_s1 full_s2
cd dl/figures_src && python make_figs.py             # report figures
cd ../paper && latexmk -pdf main.tex                 # report PDF
```

`dl/setup.sh` downloads the two trial corpora (137 MB each) from
`https://ftp.ncbi.nlm.nih.gov/pub/lu/TrialGPT/`. The saved results in `results/dl/` let you rebuild
every table without training: `python dl/aggregate.py`.

## Reproduce the search step and the hosted judges (no GPU, no API keys)

Install [uv](https://docs.astral.sh/uv/) and run `uv sync`, run `bash scripts/unpack_results.sh`, download the corpora as above, then

```bash
uv run python src/demo.py trec_2022 trec-202227   # one patient from note to ranked list, saved calls
bash scripts/reproduce_final.sh                    # all hosted-judge results from the saved calls
```

Running the hosted models again needs `TYPESAFE_API_KEY` and `OPENAI_API_KEY` in `.env`; the hosted
models are not deterministic, so new calls will not match the saved ones exactly.

## Data splits

| Split | Patients | Use |
| --- | --- | --- |
| Train | 60 TREC 2021 | every labelled pair (28,668), first k patients = nested subsets |
| Validation | 15 TREC 2021 | learning rate and checkpoint choice |
| Test (test50) | 50 TREC 2022 | reported once |

## Limits

Patient notes are synthetic. TREC labels cover only pooled trials, so unlabelled trials count as not
relevant. Jev is a hosted model whose version can change and whose training data are not public.
See Section 6 of the report.
