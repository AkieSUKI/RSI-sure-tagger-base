#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
RUN_ROOT="${RUN_ROOT:-$ROOT/runs/qwen3_rsi4_full_gt_24dcu_v1}"
CANDIDATES="${CANDIDATES:-$ROOT/runs/openasr_rsi_upstream_train_v1/upstream_teachers/train_candidates.jsonl.gz}"
TRAIN_FILE="${TRAIN_FILE:-$RUN_ROOT/train_gt_v2.jsonl}"
PREP_MARKER="${PREP_MARKER:-$RUN_ROOT/train_gt_v2.complete.json}"
MODEL_PATH="${MODEL_PATH:-/hpc_stor01/project/ezkws/ai-aps/qwen3_asr/pretrained_models/Qwen3-ASR-1.7B}"
NNODES="${NNODES:-6}"
NODE_RANK="${RANK:-0}"
MASTER_PORT="${MASTER_PORT:-23456}"

[[ -d "$MODEL_PATH" ]] || { echo "missing MODEL_PATH=$MODEL_PATH" >&2; exit 2; }
[[ -f "$CANDIDATES" ]] || { echo "missing CANDIDATES=$CANDIDATES" >&2; exit 2; }
mkdir -p "$RUN_ROOT"
export PYTHONPATH="$ROOT/pipeline:$ROOT/baselines/full_train_baseline:/aistor/hpc_stor01/home/tao.liu01/codes/asr/Qwen3-ASR${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

if [[ "$NODE_RANK" == 0 ]]; then
  set +e
  python3 "$ROOT/baselines/full_train_baseline/prepare_qwen3_rsi_gt.py" \
    --candidates "$CANDIDATES" --output "$TRAIN_FILE" --marker "$PREP_MARKER" \
    > "$RUN_ROOT/prepare.log" 2>&1
  PREP_STATUS=$?
  set -e
  if [[ "$PREP_STATUS" -ne 0 ]]; then
    printf 'GT manifest preparation failed with status %s\n' "$PREP_STATUS" > "$RUN_ROOT/PREPARE_FAILED"
    cat "$RUN_ROOT/prepare.log" >&2
    exit "$PREP_STATUS"
  fi
  touch "$RUN_ROOT/PREPARE_OK"
else
  while [[ ! -f "$RUN_ROOT/PREPARE_OK" ]]; do
    [[ -f "$RUN_ROOT/PREPARE_FAILED" ]] && { cat "$RUN_ROOT/PREPARE_FAILED" >&2; exit 1; }
    sleep 15
  done
fi

exec python3 -m torch.distributed.run \
  --nproc_per_node=4 --nnodes="$NNODES" --node_rank="$NODE_RANK" \
  --master_addr="${MASTER_ADDR:?MASTER_ADDR is required}" \
  --master_port="$MASTER_PORT" \
  "$ROOT/pipeline/qwen3_asr_sft_final.py" \
  --model_path "$MODEL_PATH" \
  --train_file "$TRAIN_FILE" \
  --output_dir "$RUN_ROOT/checkpoints" \
  --batch_size 2 --grad_acc 4 --lr 3e-6 --epochs 1 \
  --save_strategy steps --save_steps 1000 --save_total_limit 2 \
  --model_dtype float32 --gradient_checkpointing 1 \
  --num_workers 4 --pin_memory 1 --persistent_workers 1 \
  --prefetch_factor 2 --log_steps 10
