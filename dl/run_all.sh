#!/bin/bash
# Run every deep learning experiment, one after another, on one GPU (about 3 hours on an A100).
# A run whose results/dl/<tag>.json already exists is skipped, so the script can be restarted.
# Usage: nohup bash dl/run_all.sh > logs/run_all.log 2>&1 &
set -uo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="$PWD/.hf"
export HF_HUB_OFFLINE=1
source .venv/bin/activate
mkdir -p logs results/dl

run() {  # run <tag> <args...>
  local tag=$1; shift
  if [ -s "results/dl/${tag}.json" ]; then echo "skip ${tag}"; return; fi
  echo "=== ${tag} $(date +%H:%M:%S)"
  python dl/train.py --tag "${tag}" "$@" > "logs/${tag}.log" 2>&1 || echo "FAILED ${tag} (see logs/${tag}.log)"
  tail -n 1 "logs/${tag}.log"
}

# 0. Zero-shot MedCPT cross-encoder (no training): a quick check that the model loads.
run zeroshot --mode zeroshot

# 1. Learning-rate sweep on all 60 training patients, seed 0. Chosen on validation nDCG@10.
for lr in 1e-5 2e-5 5e-5; do run "sweep_full_lr${lr}" --mode full --lr "${lr}" --seed 0; done
for lr in 1e-4 3e-4 1e-3; do run "sweep_lora_lr${lr}" --mode lora --lr "${lr}" --seed 0; done

# 2. Full fine-tuning against LoRA, seeds 1 and 2 (seed 0 is the best sweep run).
for s in 1 2; do
  run "full_s${s}" --mode full --lr auto --seed "${s}"
  run "lora_s${s}" --mode lora --lr auto --seed "${s}"
done

# 3. Amount of training data: 10, 25 and 40 patients (nested subsets), 3 seeds.
for n in 10 25 40; do for s in 0 1 2; do
  run "n${n}_s${s}" --mode full --lr auto --n_train "${n}" --seed "${s}"
done; done

# 4. Distillation: the same training pairs (those with a saved Jev verdict), TREC labels against
#    Jev probabilities as targets, 3 seeds.
for s in 0 1 2; do
  run "jevpairs_trec_s${s}" --mode full --lr auto --subset jev --labels trec --seed "${s}"
  run "jevpairs_jev_s${s}" --mode full --lr auto --subset jev --labels jev --seed "${s}"
done

# 5. Input length: put both criteria lists inside the 512-token window (criteria first), 3 seeds.
python dl/truncation_stats.py > logs/truncation_stats.log 2>&1 || echo "FAILED truncation_stats"
for s in 0 1 2; do
  run "critfirst_s${s}" --mode full --lr auto --trial_format criteria_first --seed "${s}"
done

# 6. LoRA capacity: rank 4 and 64 on query/value, and rank 16 on every linear layer, 3 seeds,
#    at the learning rate chosen for rank 16 (alpha = 2 x rank keeps the update scale fixed).
for s in 0 1 2; do
  run "lora_r4_s${s}" --mode lora --lr auto --lora_r 4 --seed "${s}"
  run "lora_r64_s${s}" --mode lora --lr auto --lora_r 64 --seed "${s}"
  run "lora_all16_s${s}" --mode lora --lr auto --lora_r 16 --lora_targets all --seed "${s}"
done

echo "all done $(date +%H:%M:%S)"
