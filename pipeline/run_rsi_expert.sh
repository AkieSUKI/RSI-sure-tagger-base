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
export PYTHONPATH="$ROOT/../dataset/test/rover_v1/code/vendor_py${PYTHONPATH:+:$PYTHONPATH}"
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
worker="$ROOT/pipeline/rsi_expert_worker.py"
if [[ "$action" == "decode" ]]; then
  worker="$ROOT/experiments/decode_v2/rsi_expert_worker_batched.py"
fi
# Hojo's runtime omits librosa. Search the shared audio SDK after both
# Hojo's own packages and the image, so its installed dependencies win.
audio_fallback=""
if [[ "$runtime" == hojo ]]; then
  audio_fallback="$TAO/runtime/parakeet/lib/python3.11/site-packages"
fi
exec python3 -u -c '
import os
import runpy
import site
import sys

pipeline, audio_fallback = sys.argv[1:3]
sys.argv = sys.argv[3:]
runtime = os.environ["RSI_RUNTIME_SITE"]
# The coordinator may already have put pipeline (or a mount alias) on
# PYTHONPATH. Move it behind the runtime, its .pth entries and the image.
sys.path[:] = [p for p in sys.path if os.path.realpath(p) != os.path.realpath(pipeline)]
site.addsitedir(runtime)
sys.path.remove(runtime)
sys.path.insert(0, runtime)
if audio_fallback:
    sys.path.append(audio_fallback)
sys.path.append(pipeline)
runpy.run_path(sys.argv[0], run_name="__main__")
' "$ROOT/pipeline" "$audio_fallback" "$worker" --expert "$expert" "$@"
