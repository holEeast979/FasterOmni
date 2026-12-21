#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 2 || "$1" != nfloor_gating_20261201_approved || ! "$2" =~ ^[A-Za-z0-9][A-Za-z0-9_-]*$ ]]; then
    echo "Usage: bash scripts/launch_minicpm_gpu.sh nfloor_gating_20261201_approved RUN_ID" >&2
    exit 2
fi

authorization=$1
result="${MINICPM_RESULT_ROOT:-/autodl-fs/data/results}/$2"
python="${MINICPM_PYTHON:-/root/autodl-tmp/venvs/minicpmo45/bin/python}"
model="${MINICPM_MODEL:-/autodl-fs/data/models/MiniCPM-o-4_5}"
data_root="${MINICPM_DATA_ROOT:-/root/autodl-tmp/data}"
cd -- "$(dirname -- "$0")/.."
result="$("$python" -B -c 'from pathlib import Path; import sys
from scripts.run_minicpm_generalization import validate_result_path
print(validate_result_path(Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]))' "$result" "$data_root" "$model")"
exec 9>/tmp/minicpmo45_generalization.lock
flock -n 9
mkdir -p -- "$result"
if [[ -e "$result/POWER_REQUEST.json" ]]; then
    echo "This run already requested shutdown: $result" >&2
    exit 2
fi
rm -f -- "$result/SHUTDOWN_ALLOWED.json" "$result/FAILURE.json"

"$python" -B -u scripts/run_minicpm_generalization.py --result "$result" --model "$model" \
    --data-root "$data_root" --authorization "$authorization" --auto-shutdown \
    >>"$result/controller.log" 2>&1 &
controller_pid=$!
printf '%s\n' "$controller_pid" >"$result/controller.pid"

"$python" -B -u -m tests.support.gpu_shutdown_guard --authorization "$authorization" \
    --auto-shutdown --result "$result" --controller-pid "$controller_pid" \
    >>"$result/shutdown_guard.log" 2>&1 &
guard_pid=$!
printf '%s\n' "$guard_pid" >"$result/shutdown_guard.pid"
wait "$guard_pid"
