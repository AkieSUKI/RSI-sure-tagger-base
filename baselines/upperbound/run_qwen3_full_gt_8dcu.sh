#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
RUN_ROOT="${RUN_ROOT:-$ROOT/runs/qwen3_full_dev_test_gt_8dcu_20261201}"
TRAIN_FILE="${TRAIN_FILE:-$RUN_ROOT/train.jsonl}"
OUTPUT_DIR="${OUTPUT_DIR:-$RUN_ROOT/model}"
MODEL_PATH="${MODEL_PATH:-/hpc_stor01/project/ezkws/ai-aps/qwen3_asr/pretrained_models/Qwen3-ASR-1.7B}"
NNODES="${NNODES:-2}"
NPROC_PER_NODE="${NPROC_PER_NODE:-4}"
NODE_RANK="${NODE_RANK:-${RANK:?VC pod RANK is required}}"
PHASE_DIR="${PHASE_DIR:-$RUN_ROOT/telemetry/node$NODE_RANK/phase}"
BATCH_SIZE="${BATCH_SIZE:-4}" GRAD_ACC="${GRAD_ACC:-2}"
NUM_WORKERS="${NUM_WORKERS:-4}" PREFETCH="${PREFETCH:-2}"
(( NNODES*NPROC_PER_NODE == 8 && NODE_RANK >= 0 && NODE_RANK < NNODES && BATCH_SIZE*GRAD_ACC == 8 )) ||
  { echo 'Expected 8 ranks, valid node rank, and global batch size 64' >&2; exit 2; }
[[ -r "$TRAIN_FILE" && -d "$MODEL_PATH" ]] || { echo "Manifest or base model unavailable" >&2; exit 2; }
[[ ! -e "$OUTPUT_DIR/TRAINING_COMPLETE.json" ]] || { echo "Output already completed" >&2; exit 2; }
resume=()
if [[ -n "${RESUME_FROM:-}" ]]; then
  [[ -s "$RESUME_FROM/CHECKPOINT_COMPLETE.json" ]] || { echo "Incomplete resume checkpoint" >&2; exit 2; }
  resume=(--resume-from "$RESUME_FROM")
fi
export PYTHONPATH="$ROOT/pipeline:$ROOT/baselines/upperbound:/aistor/hpc_stor01/home/tao.liu01/codes/asr/Qwen3-ASR${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
mkdir -p "$OUTPUT_DIR" "$PHASE_DIR"
# Only the master task checks output occupancy, before it binds a rendezvous.
if [[ -z "${RESUME_FROM:-}" && "$NODE_RANK" == 0 && -n "$(find "$OUTPUT_DIR" -mindepth 1 -print -quit)" ]]; then
  echo "Output is not empty; set OUTPUT_DIR to a fresh path, or RESUME_FROM to a complete checkpoint" >&2
  exit 2
fi
exec python3 -m torch.distributed.run --nproc_per_node="$NPROC_PER_NODE" --nnodes="$NNODES" --node_rank="$NODE_RANK" \
  --master_addr="${MASTER_ADDR:?VC MASTER_ADDR is required}" --master_port="${MASTER_PORT:-23456}" \
  "$ROOT/baselines/upperbound/qwen3_full_gt_sft.py" --model "$MODEL_PATH" --manifest "$TRAIN_FILE" --output "$OUTPUT_DIR" \
  --phase-dir "$PHASE_DIR" --batch-size "$BATCH_SIZE" --grad-acc "$GRAD_ACC" --workers "$NUM_WORKERS" \
  --prefetch "$PREFETCH" "${resume[@]}"
