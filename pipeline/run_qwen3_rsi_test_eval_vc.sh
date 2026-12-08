#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUN_ROOT="${RUN_ROOT:?RUN_ROOT required}"
MODEL_DIR="${MODEL_DIR:-$RUN_ROOT/checkpoints}"
EVAL_DIR="${EVAL_DIR:-$RUN_ROOT/eval_full_test}"
BASE_MODEL="${BASE_MODEL:-/hpc_stor01/project/ezkws/ai-aps/qwen3_asr/pretrained_models/Qwen3-ASR-1.7B}"
BASE_EXTRA_DIR="${BASE_EXTRA_DIR:-$ROOT/runs/qwen3_full_dev_test_gt_8dcu_20261201/eval/base_extra}"
NNODES="${NNODES:?NNODES required}"
GPUS_PER_NODE="${GPUS_PER_NODE:-4}"
WORLD_SIZE=$((NNODES * GPUS_PER_NODE))
SKIP_OVERLAP="${SKIP_OVERLAP:-0}"

host="$(hostname -s)"
case "$host" in
  *-master-0) job=${host%-master-0} ;;
  *-worker-*) job=${host%-worker-*} ;;
  *) job=${EVAL_JOB_ID:-${MASTER_ADDR:?missing shared eval job key}} ;;
esac
node=${NODE_RANK:-${RANK:-}}
if [[ -z $node ]]; then
  if [[ $host == *-master-0 ]]; then node=0
  elif [[ $host =~ -worker-([0-9]+)$ ]]; then node=$((10#${BASH_REMATCH[1]} + 1)); fi
fi
[[ $node =~ ^[0-9]+$ ]] || { echo "invalid node rank: $node" >&2; exit 2; }
node=$((10#$node))
(( node >= 0 && node < NNODES )) || { echo "node rank out of range: $node" >&2; exit 2; }
[[ $job =~ ^[[:alnum:]_.-]+$ && $job != . && $job != .. ]] || { echo "invalid job key: $job" >&2; exit 2; }
signals="$EVAL_DIR/jobs/$job"
pred_dir="$EVAL_DIR/preds_ws${WORLD_SIZE}"
mkdir -p "$signals" "$pred_dir"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export PYTHONPATH="$ROOT/pipeline:/aistor/hpc_stor01/home/tao.liu01/codes/asr/Qwen3-ASR${PYTHONPATH:+:$PYTHONPATH}"

pids=()
cleanup() {
  local rc=$? failed="$signals/node$node.failed"
  if (( rc != 0 )); then
    printf 'node %s exited %s\n' "$node" "$rc" > "$failed.tmp" && mv -- "$failed.tmp" "$failed"
    for pid in "${pids[@]}"; do kill "$pid" 2>/dev/null || :; done
  fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM
wait_file() {
  local deadline=$((SECONDS + 14400)) failed
  while :; do
    for failed in "$signals"/*.failed; do
      if [[ -f $failed ]]; then cat "$failed" >&2; return 1; fi
    done
    [[ ! -f $1 ]] || return 0
    (( SECONDS < deadline )) || { echo "timed out waiting for $1" >&2; return 1; }
    sleep 4
  done
}
signal() { printf 'ok\n' > "$1.tmp" && mv -- "$1.tmp" "$1"; }
eval_args=(--run-root "$RUN_ROOT" --model "$MODEL_DIR" --eval-dir "$EVAL_DIR" --base "$BASE_MODEL" --base-extra-dir "$BASE_EXTRA_DIR" --world-size "$WORLD_SIZE")
if (( node == 0 )); then
  extra=()
  if [[ $SKIP_OVERLAP == 1 ]]; then extra+=(--skip-overlap); fi
  PYTHONPATH="$ROOT/runtime/rsi_cpu_py311:$PYTHONPATH" python3 -u "$ROOT/pipeline/qwen3_rsi_test_eval.py" prepare "${eval_args[@]}" "${extra[@]}" 2>&1 | tee "$EVAL_DIR/prepare.log"
  signal "$signals/prepared"
else
  wait_file "$signals/prepared"
fi
for ((local_card=0; local_card<GPUS_PER_NODE; local_card++)); do
  rank=$((node * GPUS_PER_NODE + local_card))
  HIP_VISIBLE_DEVICES="$local_card" python3 -u "$ROOT/pipeline/qwen3_rsi_test_decode.py" --model "$MODEL_DIR" \
    --manifest "$ROOT/runs/openasr_rsi_upstream_train_v1/evaluator/audit_manifest.jsonl" --rank "$rank" --world-size "$WORLD_SIZE" \
    --output "$pred_dir/rank${rank}.jsonl.gz" > "$pred_dir/rank${rank}.log" 2>&1 &
  pids+=("$!")
done
for i in "${!pids[@]}"; do wait "${pids[i]}"; unset 'pids[i]'; done
signal "$signals/node${node}.decoded"
if (( node == 0 )); then
  for ((n=0; n<NNODES; n++)); do wait_file "$signals/node${n}.decoded"; done
  PYTHONPATH="$ROOT/runtime/rsi_cpu_py311:$PYTHONPATH" python3 -u "$ROOT/pipeline/qwen3_rsi_test_eval.py" report "${eval_args[@]}" > "$EVAL_DIR/scoring.log" 2>&1
  signal "$signals/scored"
else
  wait_file "$signals/scored"
fi
