#!/bin/bash
# One-time setup on NYU HPC (or any Linux machine with a GPU).
# Creates .venv, installs the packages, downloads the two trial corpora and the MedCPT
# cross-encoder, and builds data/dl/{train,val,test}.jsonl.
# Usage: bash dl/setup.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HOME="$PWD/.hf"
bash scripts/unpack_results.sh

if [ ! -d .venv ]; then
  python3 -m venv .venv
fi
source .venv/bin/activate
pip install -q --upgrade pip
# Versions used for the report (NYU HPC burst, Python 3.9, A100 40 GB, CUDA 12.4 wheels).
pip install -q torch==2.5.1 transformers==4.46.3 peft==0.13.2 numpy matplotlib

for y in 2021 2022; do
  f="data/trec_${y}/corpus.jsonl"
  if [ ! -s "$f" ]; then
    curl -L -o "$f" "https://ftp.ncbi.nlm.nih.gov/pub/lu/TrialGPT/trec_${y}_corpus.jsonl"
  fi
done

python dl/build_data.py
python -c "from transformers import AutoTokenizer, AutoModelForSequenceClassification as M; \
m='ncbi/MedCPT-Cross-Encoder'; AutoTokenizer.from_pretrained(m); M.from_pretrained(m); print('model cached')"
python -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), \
torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
echo "setup done"
