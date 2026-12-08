#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export SURE_TAGGER_REPO=${SURE_TAGGER_REPO:-/hpc_stor01/home/tao.liu01/codes/asr/sure-tagger}
source "$SURE_TAGGER_REPO/deploy/k100/env_container.sh"
export PYTHONPATH="$ROOT/pipeline:$SURE_TAGGER_MAIN${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
"$SURE_TAGGER_REPO/deploy/k100/gpu_wrappers/firered_gpu_python" "$ROOT/pipeline/verify_firered_repair.py" --quarantine
exec python3 -u "$ROOT/pipeline/run_rsi_gpu_recovery.py"
