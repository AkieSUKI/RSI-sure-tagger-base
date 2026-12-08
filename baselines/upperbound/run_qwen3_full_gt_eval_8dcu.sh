#!/usr/bin/env bash
# Both VC tasks enter this script after torchrun returns.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
run="${RUN_ROOT:?RUN_ROOT required}"
base="${MODEL_PATH:-/hpc_stor01/project/ezkws/ai-aps/qwen3_asr/pretrained_models/Qwen3-ASR-1.7B}"
node="${NODE_RANK:-${RANK:-}}"
host="$(hostname -s)"
case "$host" in
  *-master-0) node=0; job="${host%-master-0}" ;;
  *-worker-[0-9]*) node=1; job="${host%-worker-*}" ;;
  *) job="${EVAL_JOB_ID:-${MASTER_ADDR:?missing shared evaluation job key}}" ;;
esac
[[ "$node" =~ ^[01]$ ]] || { echo "invalid eval node rank '$node'" >&2; exit 2; }
[[ "$job" =~ ^[[:alnum:]_.-]+$ ]] || { echo "invalid shared evaluation job key" >&2; exit 2; }
ev="$run/eval"
signals="$ev/jobs/$job"
mkdir -p "$signals" "$ev/base_extra" "$ev/epoch2"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
export PYTHONPATH="$root/pipeline:$root/baselines/upperbound:/aistor/hpc_stor01/home/tao.liu01/codes/asr/Qwen3-ASR${PYTHONPATH:+:$PYTHONPATH}"

pids=()
cleanup() {
  rc=$?
  if (( rc != 0 )); then
    printf 'node %s exited %s\n' "$node" "$rc" > "$signals/node$node.failed"
    for p in "${pids[@]}"; do kill "$p" 2>/dev/null || true; done
  fi
}
trap cleanup EXIT
trap 'exit 130' INT TERM
wait_file() {
  local target="$1" deadline=$((SECONDS+14400))
  until [[ -s "$target" ]]; do
    if compgen -G "$signals/*.failed" >/dev/null; then echo "peer failed in evaluation" >&2; return 1; fi
    if (( SECONDS >= deadline )); then echo "timed out waiting for $target" >&2; return 1; fi
    sleep 4
  done
}
signal() { printf 'ok\n' > "$1.tmp"; mv "$1.tmp" "$1"; }

if [[ "$node" == 0 ]]; then
  python3 "$root/baselines/upperbound/qwen3_full_gt_eval.py" prepare --run-root "$run" --base "$base"
  signal "$signals/prepared"
else
  wait_file "$signals/prepared"
fi
for part in base_extra epoch2; do
  pids=()
  for local_card in 0 1 2 3; do
    rank=$((node*4+local_card))
    out="$ev/$part/rank$rank.jsonl.gz"
    if [[ "$part" == base_extra ]]; then
      cmd=(python3 -u "$root/pipeline/qwen3_full_dev_worker.py" --model "$base" --manifest "$ev/test_only.jsonl"
           --rank "$rank" --world-size 8 --output "$out" --batch-size 48 --max-batch-seconds 560
           --io-workers 4 --prefetch 3)
    else
      cmd=(python3 -u "$root/baselines/upperbound/qwen3_full_gt_decode.py" --model "$run/model"
           --manifest "$root/runs/openasr_rsi_upstream_train_v1/evaluator/audit_manifest.jsonl"
           --rank "$rank" --world-size 8 --output "$out")
    fi
    HIP_VISIBLE_DEVICES="$local_card" "${cmd[@]}" > "$ev/$part/rank$rank.log" 2>&1 &
    pids+=("$!")
  done
  for p in "${pids[@]}"; do wait "$p"; done
  pids=()
done
signal "$signals/node$node.decoded"
if [[ "$node" == 0 ]]; then
  wait_file "$signals/node1.decoded"
  PYTHONPATH="$root/runtime/rsi_cpu_py311:$PYTHONPATH" python3 "$root/baselines/upperbound/qwen3_full_gt_eval.py" report \
    --run-root "$run" --base "$base" > "$ev/scoring.log" 2>&1
  signal "$signals/scored"
else
  wait_file "$signals/scored"
fi
