#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
QUEUE="${QUEUE:-pdgpu-k100}"
PROJECT="${PROJECT:-english-curation}"
IMAGE="${IMAGE:-docker.v2.aispeech.com/hpc/jupyterlab-pytorch-rccl:2.7.1-ubuntu22.04-dtk26.04-py3.11-devel}"
NNODES="${NNODES:-16}"
GPUS_PER_NODE="${GPUS_PER_NODE:-4}"
CPU_PER_TASK="${CPU_PER_TASK:-32}"
MEM_PER_TASK="${MEM_PER_TASK:-192G}"
ENABLE_RDMA="${ENABLE_RDMA:-0}"
RUN_ROOT="${RUN_ROOT:-$ROOT/runs/qwen3_rsi4_full_gt_24dcu_v1}"
MODEL_DIR="${MODEL_DIR:-$RUN_ROOT/checkpoints}"
EVAL_DIR="${EVAL_DIR:-$RUN_ROOT/eval_full_test}"
JOB="${JOB:-qwen3-rsi4-full-test-eval-${NNODES}x${GPUS_PER_NODE}dcu}"
if (( $# > 1 )) || [[ $# == 1 && $1 != --dry-run ]]; then echo "Usage: $0 [--dry-run]" >&2; exit 2; fi
[[ -f $MODEL_DIR/TRAINING_COMPLETE.json ]] || { echo "missing $MODEL_DIR/TRAINING_COMPLETE.json" >&2; exit 2; }
remote=(env "NNODES=$NNODES" "GPUS_PER_NODE=$GPUS_PER_NODE" "RUN_ROOT=$RUN_ROOT" "MODEL_DIR=$MODEL_DIR" "EVAL_DIR=$EVAL_DIR")
for key in BASE_MODEL BASE_EXTRA_DIR SKIP_OVERLAP EVAL_JOB_ID; do
  if [[ -v $key ]]; then remote+=("$key=${!key}"); fi
done
remote+=(bash "$ROOT/pipeline/run_qwen3_rsi_test_eval_vc.sh")
printf -v cmd '%q ' "${remote[@]}"
args=(env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY -u all_proxy -u ALL_PROXY vc submit
  --type pytorch --partition "$QUEUE" --project "$PROJECT" --image "$IMAGE" --job "$JOB" --num-task "$NNODES"
  --gpu-per-task "$GPUS_PER_NODE" --cpu-per-task "$CPU_PER_TASK" --mem-per-task "$MEM_PER_TASK" --enable-rdma "$ENABLE_RDMA" --dir "$ROOT"
  --volume "$ROOT:$ROOT"
  --volume "/aistor/hpc_stor01/home/tao.liu01:/aistor/hpc_stor01/home/tao.liu01:ro"
  --volume "/aistor/hpc_stor01/home/tao.liu01:/hpc_stor01/home/tao.liu01:ro"
  --volume "/aistor/hpc_stor01/home/jiaqi.guo:/hpc_stor01/home/jiaqi.guo:ro"
  --volume "/aistor/hpc_stor01/project/ezkws:/hpc_stor01/project/ezkws:ro"
  --nopassenv --cmd "${cmd% }")
print_cmd() { printf '%q ' "${args[@]}"; printf '\n'; }
if [[ ${1:-} == --dry-run ]]; then print_cmd; exit 0; fi
mkdir -p "$EVAL_DIR"
log="$EVAL_DIR/vc_submit.log"
print_cmd > "$log"
rc=0
output=$("${args[@]}" 2>&1) || rc=$?
printf '%s\n' "$output" | tee -a "$log"
job_id=''
if [[ $output =~ job-[A-Za-z0-9_-]+ ]]; then job_id=${BASH_REMATCH[0]}; fi
python3 - "$job_id" "$NNODES" "$GPUS_PER_NODE" "$MODEL_DIR" "$EVAL_DIR" "$QUEUE" "$rc" <<'PY'
import json
import sys
from pathlib import Path
job, nodes, gpus, model, directory, queue, rc = sys.argv[1:]
nodes, gpus = int(nodes), int(gpus)
receipt = dict(job_id=job or None, nnodes=nodes, gpus_per_node=gpus, world_size=nodes*gpus,
               model_dir=model, eval_dir=directory, queue=queue, status='failed' if int(rc) else 'submitted')
(Path(directory) / 'submission.json').write_text(json.dumps(receipt, indent=2) + '\n')
PY
exit "$rc"
