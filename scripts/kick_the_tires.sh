#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python="${PYTHON:-python3}"
"$python" -m pytest -v
"$python" scripts/demo.py --dry-run
tmpdir="$(mktemp -d)"
trap 'rm -rf "$tmpdir"' EXIT
"$python" -m eval.verify_offline_766 --receipt "$tmpdir/verification.json"
PYTHON="$python" ./scripts/reproduce_figures.sh --output-dir "$tmpdir"
