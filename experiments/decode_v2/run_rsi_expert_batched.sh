#!/usr/bin/env bash
set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
if [[ "${1:-}" == "--help" || "${1:-}" == "-h" ]]; then
  echo 'Usage: run_rsi_expert_batched.sh EXPERT [decode options]'
  exec python3 "$ROOT/experiments/decode_v2/rsi_expert_worker_batched.py" --help
fi
expert=${1:?expert ID required}
shift
TAO=${TAO_ROOT:-/hpc_stor01/home/tao.liu01/english_curation}

case "$expert" in
  qwen3_asr_1_7b_hf) runtime=qwen-hf;;
  ark_asr_3b) runtime=ark;;
  canary_qwen_2_5b) runtime=canary;;
  hojo_asr_v1) runtime=hojo;;
  parakeet_tdt_0_6b_v2) runtime=parakeet;;
  *) echo "Unknown expert: $expert" >&2; exit 2;;
esac

site="$TAO/runtime/$runtime/lib/python3.11/site-packages"
export RSI_RUNTIME_SITE="$site"
export PYTHONPATH="$ROOT/experiments/decode_v2:$ROOT/pipeline:$ROOT/../dataset/test/rover_v1/code/vendor_py${PYTHONPATH:+:$PYTHONPATH}"

exec python3 -u -c 'import os,site,sys,runpy; p=os.environ["RSI_RUNTIME_SITE"]; site.addsitedir(p); sys.path.insert(0,p); sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name="__main__")' \
  "$ROOT/experiments/decode_v2/rsi_expert_worker_batched.py" \
  --expert "$expert" "$@"
