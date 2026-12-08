#!/usr/bin/env bash
set -euo pipefail
MODEL=${1:?model is required}
shift
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SURE_TAGGER_REPO=${SURE_TAGGER_REPO:-/hpc_stor01/home/tao.liu01/codes/asr/sure-tagger}
export SURE_TAGGER_REPO
source "$SURE_TAGGER_REPO/deploy/k100/env_container.sh"
export PYTHONPATH="$ROOT/pipeline:$SURE_TAGGER_MAIN${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
case "$MODEL" in
  dass) wrapper=dass_gpu_python;;
  dnsmos) wrapper=dnsmos_gpu_python;;
  vad|brouhaha|aed|recrir) wrapper=firered_gpu_python;;
  cpu) exec python3 "$ROOT/pipeline/extract_openasr_acoustic.py" --model cpu "$@";;
  *) echo "Unknown acoustic model: $MODEL" >&2; exit 2;;
esac
exec "$SURE_TAGGER_REPO/deploy/k100/gpu_wrappers/$wrapper" "$ROOT/pipeline/extract_openasr_acoustic.py" --model "$MODEL" "$@"
