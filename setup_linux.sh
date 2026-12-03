#!/usr/bin/env sh
set -eu
cd "$(dirname "$0")"
"${PYTHON_BIN:-python3.12}" -m venv .venv
.venv/bin/python -m pip install -r requirements-extended.txt
