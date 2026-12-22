#!/bin/bash
# Rebuild every table and figure of the final report from the saved model calls.
# No API keys and no network are needed. Usage: bash scripts/reproduce_final.sh [python]
# Needs data/trec_2021/corpus.jsonl and data/trec_2022/corpus.jsonl (see README).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${1:-"uv run python"}
$PY src/rules_holdout.py                     # rule judges on the patient-level split
$PY src/final_eval.py trec_2021              # dev40, new35, all75; chooses thresholds on dev40
$PY src/final_eval.py trec_2021 --rep 2      # repeats of the two trial judges
$PY src/final_eval.py trec_2021 --rep 3
$PY src/final_eval.py trec_2022              # held-out year, thresholds from dev40
$PY src/repeats.py                           # run-to-run variation
if [ -f paper/make_assets.py ]; then $PY paper/make_assets.py; fi  # tables and figure of the earlier report, if present
echo "done."
