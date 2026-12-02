#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python

for script in 00_split_dataset 01_analyze_dataset 02_rms_logistic_baseline 03_augment_dataset 04_extract_features; do
    echo "=== $script ==="
    "$PY" -W ignore "$script.py"
done
