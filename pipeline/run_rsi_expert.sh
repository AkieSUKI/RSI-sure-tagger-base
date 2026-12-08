#!/usr/bin/env bash
set -euo pipefail
expert=${1:?expert ID required}
shift
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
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
export PYTHONPATH="$ROOT/pipeline:$ROOT/../dataset/test/rover_v1/code/vendor_py${PYTHONPATH:+:$PYTHONPATH}"
# Decode is dispatched to the length-bucketed v2 worker.  Keeping the action
# switch in this wrapper preserves the coordinator's single command contract,
# while train and smoke continue to use the worker that owns their training
# adapters.  The v2 worker imports Backend from pipeline/rsi_expert_worker.py,
# so both paths use the same verified model loading implementation.
action=""
args=("$@")
for ((index = 0; index < ${#args[@]}; index++)); do
  if [[ "${args[index]}" == "--action" && $((index + 1)) -lt ${#args[@]} ]]; then
    action="${args[index + 1]}"
    break
  elif [[ "${args[index]}" == --action=* ]]; then
    action="${args[index]#--action=}"
    break
  fi
done
if [[ "$action" == "decode" ]]; then
  export PYTHONPATH="$ROOT/experiments/decode_v2:$PYTHONPATH"
  exec python3 -u -c 'import os,sys,site,runpy; p=os.environ["RSI_RUNTIME_SITE"]; site.addsitedir(p); sys.path.insert(0,p); sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name="__main__")' \
    "$ROOT/experiments/decode_v2/rsi_expert_worker_batched.py" --expert "$expert" "$@"
fi
# site.addsitedir also loads Canary's parakeet_base.pth. Accelerator torch is
# inherited from the verified DCU image; the matching model package tree is
# put first, as in the successful five-lane inference jobs.
exec python3 -u -c 'import os,sys,site,runpy; p=os.environ["RSI_RUNTIME_SITE"]; site.addsitedir(p); sys.path.insert(0,p); sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name="__main__")' "$ROOT/pipeline/rsi_expert_worker.py" --expert "$expert" "$@"
