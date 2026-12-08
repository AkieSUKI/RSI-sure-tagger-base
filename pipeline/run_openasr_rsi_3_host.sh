#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
IMAGE="${QWEN_DCU_IMAGE:-docker.v2.aispeech.com/hpc/ai_bigdata-qwen3-asr:v0.0.2-dcu-patch}"
MODEL_DIR="${MODEL_DIR:-/hpc_stor01/project/ezkws/ai-aps/qwen3_asr/pretrained_models}"
AUDIT_WORKERS="${AUDIT_WORKERS:-4}"
AUDIT_BATCH_SIZE="${AUDIT_BATCH_SIZE:-8}"

[[ -d "$MODEL_DIR/Qwen3-ASR-1.7B" ]] || { echo "missing model directory" >&2; exit 2; }

GPU_ARGS=()
if [[ -n "${HIP_VISIBLE_DEVICES:-}" ]]; then
  GPU_ARGS+=(--env "HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES")
fi

exec docker run --rm --runtime=dcu --ipc=host \
  --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri \
  --group-add 44 --group-add 109 \
  "${GPU_ARGS[@]}" \
  -v /opt/hyhal:/opt/hyhal:ro \
  -v "$ROOT:/workspace/rsi" \
  -v "$MODEL_DIR:/workspace/models:ro" \
  "$IMAGE" bash -lc \
  'cd /opt/qwen-dcu && PYTHONPATH=/opt/qwen-dcu:/workspace/rsi/pipeline \
   AUDIT_WORKERS="$1" AUDIT_BATCH_SIZE="$2" \
   bash /workspace/rsi/pipeline/run_openasr_rsi_3_dcu.sh' \
  runner "$AUDIT_WORKERS" "$AUDIT_BATCH_SIZE"
