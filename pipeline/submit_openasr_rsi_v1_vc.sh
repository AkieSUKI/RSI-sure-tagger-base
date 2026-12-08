#!/usr/bin/env bash
set -euo pipefail
# Submit one multi-GPU orchestration task to pdgpu-k100. The runner keeps one
# dynamic FIFO lane per visible GPU, so the requested GPUs do the work directly
# instead of being left idle while a nested fleet is submitted.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
QUEUE="${QUEUE:-pdgpu-k100}"
IMAGE="${IMAGE:-docker.v2.aispeech.com/hpc/jupyterlab-pytorch-rccl:2.7.1-ubuntu22.04-dtk26.04-py3.11-devel}"
PROJECT="${PROJECT:-english-curation}"
JOB="${JOB:-${USER:-unknown}-openasr-rsi-$(date +%Y%m%d-%H%M%S)}"
 # The VC image already exposes /aistor and /hpc_stor01.  Using a synthetic
 # /workspace/rsi mount is not reliable on all queue nodes, so default to the
 # repository's canonical host-visible path and keep it overrideable.
CONTAINER_ROOT="${CONTAINER_ROOT:-$ROOT}"
TAO_ROOT="${TAO_ROOT:-/hpc_stor01/home/tao.liu01/english_curation}"
TAO_HOST="${TAO_HOST:-/aistor${TAO_ROOT}}"
ROOT_HOST="${ROOT_HOST:-$ROOT}"
CONFIG_REL="${CONFIG_REL:-runs/openasr_rsi_v2/config/openasr_rsi_lambda07.json}"
CONFIG_HOST="${CONFIG_HOST:-$ROOT/$CONFIG_REL}"
NUM_TASK="${NUM_TASK:-1}"
GPU_PER_TASK="${GPU_PER_TASK:-8}"
CPU_PER_TASK="${CPU_PER_TASK:-112}"
MEM_PER_TASK="${MEM_PER_TASK:-512G}"

# Use the same candidate selection for host preflight and the queued runner.
case "$#:${1-}" in
  0:) ;;
  1:--lr-mode=* | 2:--lr-mode) ;;
  *) echo "Usage: $0 [--lr-mode low|high|both]" >&2; exit 2 ;;
esac
[[ -f "$CONFIG_HOST" ]] || { echo "missing RSI config: $CONFIG_HOST" >&2; exit 2; }
[[ "$IMAGE" == docker.v2.aispeech.com/* ]] || { echo "IMAGE must be a registry DCU image" >&2; exit 2; }
CONFIG_GPU_COUNT="$(python3 - "$CONFIG_HOST" <<'PY'
import json,sys
config=json.load(open(sys.argv[1]))
devices=config.get('devices', [])
if not devices or len(set(map(str, devices))) != len(devices):
    raise SystemExit('config.devices must be a unique non-empty list')
print(len(devices))
PY
)"
[[ "$GPU_PER_TASK" == "$CONFIG_GPU_COUNT" ]] || {
  echo "GPU_PER_TASK=$GPU_PER_TASK must match config.devices=$CONFIG_GPU_COUNT for local lane execution" >&2
  exit 2
}
[[ "$CPU_PER_TASK" -ge "$GPU_PER_TASK" && "$CPU_PER_TASK" -le $((14 * GPU_PER_TASK)) ]] || {
  echo "CPU_PER_TASK must be between GPU_PER_TASK and 14*GPU_PER_TASK" >&2
  exit 2
}
# Never attach new code to a frozen attempt whose recorded pipeline hashes no
# longer match.  Use a fresh run_root for a retry; this preserves the failed
# attempt and prevents an unsafe cache/contract mix.
PYTHONPATH="$ROOT/pipeline${PYTHONPATH:+:$PYTHONPATH}" python3 - "$CONFIG_HOST" "$ROOT" <<'PY'
import hashlib, json, pathlib, sys
config = json.loads(pathlib.Path(sys.argv[1]).read_text())
root = pathlib.Path(sys.argv[2])
run_root = pathlib.Path(config.get('run_root', ''))
if not run_root.is_absolute():
    run_root = root / run_root
contract = run_root / 'run_contract.json'
if not contract.exists():
    raise SystemExit(0)
old = json.loads(contract.read_text()).get('config', {}).get('_code_sha256', {})
current = {}
for path in sorted((root / 'pipeline').glob('*.py')):
    if not path.name.startswith('test_'):
        current[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
if old != current:
    raise SystemExit(
        f'frozen run contract uses an older pipeline hash: {contract}; '
        'submit with a new run_root/attempt')
PY

# Refuse to queue a partial experiment.
PYTHONPATH="$ROOT/pipeline${PYTHONPATH:+:$PYTHONPATH}" python3 "$ROOT/pipeline/run_openasr_rsi_v1.py" --config "$CONFIG_HOST" --preflight "$@"
cd "$ROOT"
case "$CONFIG_HOST" in
  "$ROOT"/*) CONFIG_CONTAINER="$CONTAINER_ROOT/${CONFIG_HOST#"$ROOT"/}";;
  *) echo "CONFIG_HOST must be inside repository" >&2; exit 2;;
esac
CMD="cd '$CONTAINER_ROOT' && ROOT='$CONTAINER_ROOT' CONFIG='$CONFIG_CONTAINER' RSI_EXECUTION_MODE=local bash '$CONTAINER_ROOT/pipeline/run_openasr_rsi_3_dcu.sh'"
if (( $# )); then
  printf -v runner_args ' %q' "$@"
  CMD+="$runner_args"
fi

ARGS=(vc submit --type pytorch --partition "$QUEUE" --project "$PROJECT" --image "$IMAGE"
  --job "$JOB" --num-task "$NUM_TASK" --cpu-per-task "$CPU_PER_TASK"
  --mem-per-task "$MEM_PER_TASK" --gpu-per-task "$GPU_PER_TASK"
  --enable-rdma "${ENABLE_RDMA:-0}" --dir "$CONTAINER_ROOT"
  --volume "$ROOT_HOST:$CONTAINER_ROOT"
  --volume "$TAO_HOST:/hpc_stor01/home/tao.liu01/english_curation:ro"
  --volume "$TAO_HOST:/aistor${TAO_ROOT}:ro"
  --nopassenv --cmd "$CMD")
printf 'Submitting %s to %s (%sx%s GPU tasks)\n' "$JOB" "$QUEUE" "$NUM_TASK" "$GPU_PER_TASK" >&2
exec "${ARGS[@]}"
