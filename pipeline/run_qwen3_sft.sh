#!/usr/bin/env bash
set -euo pipefail

# GPU execution entry point. This is intentionally a thin wrapper around the
# released Qwen3-ASR trainer so checkpoints remain loadable by Qwen3ASRModel.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
QWEN_ROOT="${QWEN_ROOT:-/aistor/hpc_stor01/home/tao.liu01/codes/asr/Qwen3-ASR}"
MODEL_PATH="${MODEL_PATH:-/hpc_stor01/project/ezkws/ai-aps/qwen3_asr/pretrained_models/Qwen3-ASR-1.7B}"
TRAIN_FILE="${TRAIN_FILE:?set TRAIN_FILE to pseudo-label train.jsonl}"
EVAL_FILE="${EVAL_FILE:-}"
OUTPUT_DIR="${OUTPUT_DIR:-$ROOT/runs/qwen3_sft_v1}"
NPROC="${NPROC_PER_NODE:-1}"

if [[ ! -f "$TRAIN_FILE" ]]; then
  echo "missing TRAIN_FILE=$TRAIN_FILE" >&2
  exit 2
fi
if [[ ! -d "$MODEL_PATH" ]]; then
  echo "missing MODEL_PATH=$MODEL_PATH" >&2
  exit 2
fi

# The released SFT script sets fp16=True whenever bf16 is unavailable.  On a
# CPU-only node that reaches model loading and then fails deep inside Trainer,
# wasting minutes and often leaving a partial output directory.  Fail before
# loading 1.7B parameters; the DCU wrapper performs its stricter HIP check in
# the image-native trainer.
python3 - <<'PY'
import sys
try:
    import torch
except Exception as exc:
    print(f"cannot import torch: {exc}", file=sys.stderr)
    raise SystemExit(2)
if not torch.cuda.is_available():
    print("Qwen SFT requires a visible CUDA/HIP device; torch.cuda.is_available() is false", file=sys.stderr)
    raise SystemExit(2)
PY

ARGS=("$QWEN_ROOT/finetuning/qwen3_asr_sft.py" --model_path "$MODEL_PATH" --train_file "$TRAIN_FILE" --output_dir "$OUTPUT_DIR" --batch_size "${BATCH_SIZE:-1}" --grad_acc "${GRAD_ACC:-16}" --lr "${LR:-2e-5}" --epochs "${EPOCHS:-1}" --save_steps "${SAVE_STEPS:-200}" --save_total_limit "${SAVE_TOTAL_LIMIT:-3}" --num_workers "${NUM_WORKERS:-2}")
if [[ -n "$EVAL_FILE" ]]; then
  ARGS+=(--eval_file "$EVAL_FILE")
fi

if [[ "$NPROC" -gt 1 ]]; then
  torchrun --nproc_per_node="$NPROC" "${ARGS[@]}"
else
  python3 "${ARGS[@]}"
fi
