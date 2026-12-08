#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN="${RSI_RUN:-rsi5_v1}"
mkdir -p "$ROOT/runs/$RUN/decode_pool"
if compgen -G "$ROOT/runs/$RUN/decode_pool/ready_*.json" > /dev/null; then
  echo 'Existing decoder readiness files found; use a fresh run or inspect existing workers before restarting.' >&2
  exit 1
fi
DEVICES=(0 2 3)
PIDS=()
for RANK in 0 1 2; do
  docker run --rm --runtime=dcu --ipc=host \
    --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri \
    --group-add 44 --group-add 109 -e "HIP_VISIBLE_DEVICES=${DEVICES[$RANK]}" \
    -v /opt/hyhal:/opt/hyhal:ro -v "$ROOT:/workspace/rsi" \
    -v /hpc_stor01/project/ezkws/ai-aps/qwen3_asr/pretrained_models:/workspace/models:ro \
    qwen3-asr:1.7b-dcu-dtk26.04-torch2.11 bash -lc \
    'cd /opt/qwen-dcu && PYTHONPATH=/opt/qwen-dcu:/workspace/rsi/pipeline python3 -u /workspace/rsi/pipeline/rsi_parallel_decode.py "$@"' decode \
    --model /workspace/models/Qwen3-ASR-1.7B \
    --pool "/workspace/rsi/runs/$RUN/decode_pool" --rank "$RANK" \
    > "$ROOT/runs/$RUN/decode_worker_$RANK.log" 2>&1 &
  PIDS+=("$!")
done
for PID in "${PIDS[@]}"; do wait "$PID"; done
