#!/usr/bin/env bash
set -euo pipefail

# Native DCU trainer shipped in qwen3-asr:1.7b-dcu-dtk26.04-torch2.11.
# The trainer refuses to run without a real HIP device and writes an
# independently auditable full-model checkpoint.
IMAGE="${QWEN_DCU_IMAGE:-qwen3-asr:1.7b-dcu-dtk26.04-torch2.11}"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TRAIN_FILE="${TRAIN_FILE:?set TRAIN_FILE}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/runs/qwen3_dcu_v1}"
MODEL_PATH="${MODEL_PATH:-/hpc_stor01/project/ezkws/ai-aps/qwen3_asr/pretrained_models/Qwen3-ASR-1.7B}"
STEPS="${STEPS:-2000}"
LR="${LR:-1e-5}"

mkdir -p "$OUTPUT_DIR"
GPU_ARGS=()
if [[ -n "${HIP_VISIBLE_DEVICES:-}" ]]; then
  GPU_ARGS+=(--env "HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES")
fi
docker run --rm --runtime=dcu --ipc=host \
  --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri \
  --group-add 44 --group-add 109 \
  "${GPU_ARGS[@]}" \
  -v "$ROOT:/workspace/rsi" \
  -v "$(dirname "$TRAIN_FILE"):/workspace/train:ro" \
  -v "$(dirname "$MODEL_PATH"):/workspace/models:ro" \
  -v /opt/hyhal:/opt/hyhal:ro \
  -v "$OUTPUT_DIR:/workspace/output" \
  -w /opt/qwen-dcu "$IMAGE" bash -lc '
    python3 train.py --model /workspace/models/Qwen3-ASR-1.7B \
      --train-file /workspace/train/'"$(basename "$TRAIN_FILE")"' \
      --output /workspace/output --steps '"$STEPS"' --lr '"$LR"'
  '
