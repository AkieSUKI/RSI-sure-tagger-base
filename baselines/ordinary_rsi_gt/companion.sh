#!/usr/bin/env bash
# A VC task that supplies workers to one existing fleet. The primary owns the controller and shutdown.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
root=${RSI_FLEET_ROOT:?}; attempt=${FLEET_ATTEMPT:?}; allocation=${COMPANION_ID:?}
g=${GPUS_PER_NODE:?}; w=${WORKERS_PER_GPU:-2}; timeout=${JOIN_TIMEOUT:-300}
[[ $root == /* && $root != / && $attempt =~ ^[[:alnum:]_-]+$ && $allocation =~ ^[[:alnum:]_-]+$ &&
   $g =~ ^[12]$ && $w =~ ^[12]$ && $timeout =~ ^[1-9][0-9]{0,4}$ ]] || { echo 'Invalid companion configuration' >&2; exit 2; }
queue="$root/fleet_queues/$attempt"
deadline=$((SECONDS+timeout))
while :; do
  if [[ -e $queue/shutdown.flag ]]; then echo "Fleet $attempt already stopped"; exit 0; fi
  if [[ -s $queue/ready.flag ]] &&
     [[ $(<"$queue/ready.flag") == "$attempt" ]]; then break; fi
  if (( SECONDS >= deadline )); then echo "Join deadline expired for fleet $attempt"; exit 0; fi
  sleep 1
done
# VC task hostname and task rank distinguish two pods on the same physical node.
pod=${POD_NAME:-$(hostname -s)}
rank=${NODE_RANK:-${RANK:-0}}
[[ $pod =~ ^[a-zA-Z0-9_.-]+$ && $rank =~ ^[0-9]+$ ]] || { echo 'Invalid VC task identity' >&2; exit 2; }
tag="aux_${allocation}_${pod}_r${rank}"
mkdir -p "$queue/companions"
exec 8>>"$queue/companions/$tag.lock"
flock -n 8 || { echo "$tag already joined"; exit 0; }
if [[ -e $queue/shutdown.flag ]]; then exit 0; fi

# Verify the local allocation. All external control traffic uses the shared filesystem.
if ! python3 -B - "$queue" "$g" <<'PY'
import sys, torch
n = int(sys.argv[2])
if not torch.version.hip or torch.cuda.device_count() != n:
    raise RuntimeError(f"expected {n} DCUs, found {torch.cuda.device_count()}")
for i in range(n):
    if torch.ones(1, device=f"cuda:{i}").item() != 1:
        raise RuntimeError("DCU smoke failed")
print(f"Joining shared fleet {sys.argv[1]} with {n} GPUs", flush=True)
PY
then
  [[ -e $queue/shutdown.flag ]] && exit 0
  exit 1
fi
if [[ -e $queue/shutdown.flag ]]; then exit 0; fi
set -m
pids=()
cleanup() {
  local pid
  for pid in "${pids[@]}"; do kill -- "-$pid" 2>/dev/null || :; done
  for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || :; done
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
monitor_dir="$root/gpu_monitor/companions/$attempt"
if [[ ${RSI_ADAPTIVE_DECODE:-0} == 1 ]]; then
  python3 -Bu pipeline/fleet_utilization.py --queue "$queue" --cards "$g" --prefix "${tag}_g" &
else
  python3 -B pipeline/fleet_queue.py monitor --output-jsonl "$monitor_dir/$tag.jsonl" \
  --summary-json "$monitor_dir/${tag}_summary.json" --interval-sec 30 --stop-file "$queue/shutdown.flag" \
  --node-rank "$rank" --expected-cards "$g" &
fi
pids+=("$!")
workers=()
for ((i=0; i<g; i++)); do
  for ((s=0; s<w; s++)); do
    python3 -B baselines/ordinary_rsi_gt/shared_workers.py worker --queue-dir "$queue" --worker-id "${tag}_g${i}_s${s}" \
      --gpu-device "$i" --gpu-key "${tag}_g${i}" --join-timeout "$timeout" &
    workers+=("$!"); pids+=("$!")
  done
done
rc=0
for pid in "${workers[@]}"; do wait "$pid" || rc=$?; done
if [[ -e $queue/shutdown.flag ]]; then echo "$tag: primary stopped"; exit 0; fi
if (( rc != 0 )); then echo "$tag: worker exited $rc" >&2; exit "$rc"; fi
