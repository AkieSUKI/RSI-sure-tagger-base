#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
QUEUE="${QUEUE:-pdgpu-k100}"
IMAGE="${IMAGE:-docker.v2.aispeech.com/hpc/jupyterlab-pytorch-rccl:2.7.1-ubuntu22.04-dtk26.04-py3.11-devel}"
PROJECT="${PROJECT:-english-curation}"
JOB="${JOB:-qwen3-rsi4-full-gt-24dcu-v1-retry}"
RUN_ROOT="${RUN_ROOT:-$ROOT/runs/qwen3_rsi4_full_gt_24dcu_v1}"
mkdir -p "$RUN_ROOT"

if [[ -e "$RUN_ROOT/checkpoints" ]] && find "$RUN_ROOT/checkpoints" -mindepth 1 \
  ! -path "$RUN_ROOT/checkpoints/.datasets_cache" \
  ! -path "$RUN_ROOT/checkpoints/.datasets_cache/*" \
  ! -name ".dataset_ready" -print -quit | grep -q .; then
  echo "model output already exists: $RUN_ROOT/checkpoints" >&2
  exit 2
fi
RECEIPT="$RUN_ROOT/submission.json"
LOG="$RUN_ROOT/vc_submit.log"
CONTAINER_ROOT="$ROOT"
CMD="cd '$CONTAINER_ROOT' && NNODES=6 RUN_ROOT='$RUN_ROOT' CANDIDATES='$CONTAINER_ROOT/runs/openasr_rsi_upstream_train_v1/upstream_teachers/train_candidates.jsonl.gz' bash '$CONTAINER_ROOT/baselines/full_train_baseline/run_qwen3_rsi_gt_24dcu.sh'"

cat > "$RECEIPT" <<EOF
{
  "experiment": "qwen3_asr_1p7b_rsi4_full_gt_24dcu_v1",
  "status": "submitting",
  "train_rows": 9465602,
  "train_target": "exp10_supervised_original_text",
  "world_size": 24,
  "num_task": 6,
  "gpu_per_task": 4,
  "cpu_per_task": 32,
  "memory_per_task": "256G",
  "learning_rate": 3e-6,
  "epochs": 1,
  "global_batch": 192,
  "save_steps": 1000,
  "storage_quota_gb": 500,
  "storage_used_gb_at_submit": 136.61
}
EOF

ARGS=(vc submit --type pytorch --partition "$QUEUE" --project "$PROJECT"
  --image "$IMAGE" --job "$JOB" --num-task 6 --gpu-per-task 4
  --cpu-per-task 32 --mem-per-task 256G --enable-rdma 1 --dir "$CONTAINER_ROOT"
  --volume "$ROOT:$CONTAINER_ROOT"
  --volume "/aistor/hpc_stor01/home/tao.liu01:/aistor/hpc_stor01/home/tao.liu01:ro"
  --volume "/aistor/hpc_stor01/home/tao.liu01:/hpc_stor01/home/tao.liu01:ro"
  --volume "/aistor/hpc_stor01/home/jiaqi.guo:/hpc_stor01/home/jiaqi.guo:ro"
  --volume "/aistor/hpc_stor01/project/ezkws:/hpc_stor01/project/ezkws:ro"
  --nopassenv --cmd "$CMD")
printf '%q ' "${ARGS[@]}" | tee "$LOG"
printf '\n' | tee -a "$LOG"
set +e
SUBMIT_OUTPUT="$("${ARGS[@]}" 2>&1 | tee -a "$LOG")"
STATUS=${PIPESTATUS[0]}
set -e
if [[ "$STATUS" -ne 0 ]]; then
  exit "$STATUS"
fi
JOB_ID="$(printf '%s\n' "$SUBMIT_OUTPUT" | grep -oE 'job-[A-Za-z0-9_-]+' | head -1 || true)"
python3 - "$RECEIPT" "$JOB_ID" <<'PY'
import json
import pathlib
import sys
p = pathlib.Path(sys.argv[1])
d = json.loads(p.read_text())
d["status"] = "submitted"
d["job_id"] = sys.argv[2] or None
p.write_text(json.dumps(d, indent=2) + "\n")
PY
printf 'Submitted %s\n' "${JOB_ID:-unknown}"
