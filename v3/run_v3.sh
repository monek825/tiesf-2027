#!/usr/bin/env bash
# V3 (exploratory). Needs V2 outputs (v2/outputs/extreme/{predictions.csv.gz,models/}). ~15 min on 2 cores.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
$PY -m v3.src.train pm
$PY -m v3.src.train tw
$PY -m v3.src.evaluate
