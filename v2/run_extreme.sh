#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
$PY -m pytest v2/tests -q
$PY -m v2.src.xtrain
$PY -m v2.src.xevaluate
$PY -m v2.src.xfigures
