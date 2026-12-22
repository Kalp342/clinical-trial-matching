#!/bin/bash
# Regenerate every result file from the saved model calls. No API keys and no network are needed.
# Usage: bash scripts/reproduce_from_cache.sh [python]     (default: uv run python)
# Needs data/trec_2021/corpus.jsonl and data/trec_2022/corpus.jsonl (see README, "Data that is not in the archive").
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${1:-"uv run python"}
$PY src/keyword_gen.py trec_2021
$PY src/keyword_gen.py trec_2022
for a in "jev v1" "jev v2" "jev v3" "luna v1" "luna v2"; do $PY src/run_rules.py $a; done
$PY src/judge_eval.py results/judge_jev_v1.jsonl results/judge_jev_v2.jsonl results/judge_jev_v3.jsonl results/judge_luna.jsonl results/judge_luna_v2.jsonl
$PY src/cascade.py v2 judge_luna
$PY src/run_e2e.py trec_2021 --patients 40 --topk 20 --run hybrid_kwluna --tau 0.5
$PY src/run_e2e.py trec_2021 --patients 40 --topk 20 --run bm25_note --skip jev,luna_rules --tag _bm25
$PY src/funnel.py trec_2021 --patients 40 --topk 20 --run hybrid_kwluna
echo "done: results/*.json regenerated from cached calls"
