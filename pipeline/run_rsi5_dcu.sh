#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${QWEN_DCU_IMAGE:-qwen3-asr:1.7b-dcu-dtk26.04-torch2.11}"
DEVICE="${RSI_DEVICE:-1}"
RUN="${RSI_RUN:-rsi5_v1}"
mkdir -p "$ROOT/runs/$RUN" "$ROOT/runs/${RUN}_smoke"
docker run --rm --runtime=dcu --ipc=host \
  --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri \
  --group-add 44 --group-add 109 \
  -e "HIP_VISIBLE_DEVICES=$DEVICE" \
  -e "RSI_DECODE_POOL=${RSI_DECODE_POOL:-}" \
  -v /opt/hyhal:/opt/hyhal:ro \
  -v "$ROOT:/workspace/rsi" \
  -v /hpc_stor01/project/ezkws/ai-aps/qwen3_asr/pretrained_models:/workspace/models:ro \
  "$IMAGE" bash -lc 'cd /opt/qwen-dcu && PYTHONPATH=/opt/qwen-dcu:/workspace/rsi/pipeline python3 -u /workspace/rsi/pipeline/run_rsi5.py "$@"' rsi \
  --model /workspace/models/Qwen3-ASR-1.7B \
  --data "/workspace/rsi/runs/$RUN/data" \
  --output "/workspace/rsi/runs/${RSI_OUTPUT:-$RUN}" "$@"
