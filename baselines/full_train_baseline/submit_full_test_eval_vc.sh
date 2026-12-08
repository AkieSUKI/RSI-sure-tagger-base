#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
export RUN_ROOT="${RUN_ROOT:-$ROOT/runs/qwen3_rsi4_full_gt_24dcu_v1}"
export NNODES="${NNODES:-8}" GPUS_PER_NODE="${GPUS_PER_NODE:-4}" SKIP_OVERLAP="${SKIP_OVERLAP:-1}"
export JOB="${JOB:-qwen3-rsi4-full-test-eval-32dcu-r2}"
exec bash "$ROOT/pipeline/submit_qwen3_rsi_test_eval_vc.sh" "$@"
