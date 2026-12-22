#!/bin/bash
# Rebuild the search runs (BM25, MedCPT, fusion). No API keys needed. Downloads the MedCPT models from Hugging Face.
# Takes about 25 minutes on an Apple M5 the first time, because it embeds 26,000 trials for each year.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${1:-"uv run python"}
$PY src/retrieve.py trec_2021
$PY src/retrieve.py trec_2022
