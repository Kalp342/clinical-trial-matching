#!/bin/bash
# The six largest saved-result files are stored gzipped (GitHub web-upload size limit).
# Unpack them once, before running anything else. Usage: bash scripts/unpack_results.sh
set -euo pipefail
cd "$(dirname "$0")/.."
for f in results/*.gz; do
  [ -f "${f%.gz}" ] || gunzip -k "$f"
done
echo "unpacked"
