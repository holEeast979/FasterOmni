#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
"${PYTHON:-python3}" -m eval.runner --suite main --output-dir outputs/main_table "$@"
