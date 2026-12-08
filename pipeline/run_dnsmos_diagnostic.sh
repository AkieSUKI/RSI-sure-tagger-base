#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
SURE_TAGGER_REPO=${SURE_TAGGER_REPO:-/hpc_stor01/home/tao.liu01/codes/asr/sure-tagger}
export SURE_TAGGER_REPO
source "$SURE_TAGGER_REPO/deploy/k100/env_container.sh"
export PYTHONPATH="$ROOT/pipeline:$SURE_TAGGER_MAIN${PYTHONPATH:+:$PYTHONPATH}"
exec "$SURE_TAGGER_REPO/deploy/k100/gpu_wrappers/dnsmos_gpu_python" "$ROOT/pipeline/diagnose_dnsmos_sample.py"
