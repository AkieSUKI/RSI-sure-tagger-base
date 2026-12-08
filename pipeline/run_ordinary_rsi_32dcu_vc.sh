#!/usr/bin/env bash
set -euo pipefail
export PYTHONUNBUFFERED=1
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD/pipeline${PYTHONPATH:+:$PYTHONPATH}"
export OPENBLAS_NUM_THREADS=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
CONFIG=${CONFIG:-pipeline/configs/ordinary_rsi_dev74k_fulltest_32dcu.json}
RUN_ROOT=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["run_root"])' "$CONFIG")
[[ $RUN_ROOT == /* && $RUN_ROOT != / ]] || { echo 'Expected absolute run_root' >&2; exit 2; }
GPUS_PER_NODE=${GPUS_PER_NODE:-4}
WORKERS_PER_GPU=${WORKERS_PER_GPU:-2}
[[ $WORKERS_PER_GPU =~ ^[1-9][0-9]*$ ]] || { echo 'Invalid workers per GPU' >&2; exit 2; }
host=$(hostname -s)
NODE_RANK=${NODE_RANK:-${RANK:-}}
if [[ -z $NODE_RANK ]]; then
  if [[ $host =~ (^|-)master-0$ ]]; then NODE_RANK=0
  elif [[ $host =~ (^|-)worker-([0-9]+)$ ]]; then NODE_RANK=$((10#${BASH_REMATCH[2]} + 1)); fi
fi
[[ $NODE_RANK =~ ^[0-7]$ && $GPUS_PER_NODE =~ ^[1-9][0-9]*$ ]] || { echo "Invalid rank/GPU count: $NODE_RANK/$GPUS_PER_NODE" >&2; exit 2; }
# Supplied once per submission so a peer cannot accept a previous job's ready flag.
attempt=${FLEET_ATTEMPT:?missing shared fleet attempt ID}
[[ $attempt =~ ^[[:alnum:]_-]+$ ]] || { echo 'Invalid attempt ID' >&2; exit 2; }
QUEUE_DIR=$RUN_ROOT/fleet_queues/$attempt
owns_lock=0
pids=()
# Give each background job a process group, including any running decoder children.
set -m
cleanup() {
  if (( owns_lock )); then
    python3 -B pipeline/fleet_queue.py shutdown --queue-dir "$QUEUE_DIR" || touch "$QUEUE_DIR/shutdown.flag"
  fi
  # Let the monitor flush its summary before terminating process groups.
  local tick pid running
  for ((tick=0; tick<4; tick++)); do
    running=0
    for pid in "${pids[@]}"; do
      if kill -0 "$pid" 2>/dev/null; then running=1; break; fi
    done
    (( running )) || break
    sleep 1
  done
  for pid in "${pids[@]}"; do kill -- "-$pid" 2>/dev/null || :; done
  for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || :; done
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT
if [[ $NODE_RANK == 0 ]]; then
  mkdir -p "$RUN_ROOT"
  exec 9>>"$RUN_ROOT/.fleet_run.lock"
  flock -n 9 || { echo 'Another fleet run owns the lock' >&2; exit 1; }
  mkdir -p "$RUN_ROOT/fleet_queues"
  mkdir "$QUEUE_DIR"  # Refuse to reuse a previous attempt.
  owns_lock=1
  python3 -B -c 'from rsi_metrics import official_aligner; assert official_aligner()("one cat", "one dog") == (1, 2); print("Official OpenASR scorer ready", flush=True)'
  python3 -B pipeline/fleet_queue.py server --queue-dir "$QUEUE_DIR" &
  server_pid=$!
  pids+=("$server_pid")
  deadline=$((SECONDS + 15))
  until [[ -s $QUEUE_DIR/queue_url.txt ]]; do
    kill -0 "$server_pid" && (( SECONDS < deadline )) || { echo 'Fleet server failed to start' >&2; exit 1; }
    sleep 0.1
  done
  printf '%s\n' "$attempt" > "$QUEUE_DIR/ready.tmp"
  mv "$QUEUE_DIR/ready.tmp" "$QUEUE_DIR/ready.flag"
else
  deadline=$((SECONDS + 300))
  until [[ -f $QUEUE_DIR/ready.flag ]] && [[ $(cat "$QUEUE_DIR/ready.flag" 2>/dev/null) == "$attempt" ]]; do
    (( SECONDS < deadline )) || { echo "Timed out waiting for $QUEUE_DIR/ready.flag" >&2; exit 1; }
    sleep 1
  done
fi
for ((g=0; g<GPUS_PER_NODE; g++)); do
  for ((s=0; s<WORKERS_PER_GPU; s++)); do
    python3 -B pipeline/fleet_queue.py worker --queue-dir "$QUEUE_DIR" --worker-id "n${NODE_RANK}_g${g}_s${s}" --gpu-device "$g" --gpu-key "n${NODE_RANK}_g${g}" &
    pids+=("$!")
  done
done
python3 -B pipeline/fleet_queue.py monitor --output-jsonl "$RUN_ROOT/gpu_monitor/node_${NODE_RANK}.jsonl" \
  --summary-json "$RUN_ROOT/gpu_monitor/node_${NODE_RANK}_summary.json" --interval-sec 30 \
  --stop-file "$QUEUE_DIR/shutdown.flag" --node-rank "$NODE_RANK" --expected-cards "$GPUS_PER_NODE" &
pids+=("$!")
if [[ $NODE_RANK == 0 ]]; then
  RSI_EXECUTION_MODE=fleet RSI_FLEET_QUEUE_DIR="$QUEUE_DIR" python3 -B pipeline/run_openasr_rsi_v1.py --config "$CONFIG" --lr-mode low
else
  until [[ -f $QUEUE_DIR/shutdown.flag ]]; do sleep 1; done
fi
