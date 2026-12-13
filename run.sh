#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
$PY -m pytest -q tests
$PY -m src.run_pipeline
[ -f src/evaluate.py ] && $PY -m src.evaluate
[ -f src/figures.py ] && $PY -m src.figures
exit 0
