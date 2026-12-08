#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
TAO=${TAO_ROOT:-/hpc_stor01/home/tao.liu01/english_curation}
site="$TAO/runtime/parakeet/lib/python3.11/site-packages"
export RSI_RUNTIME_SITE="$site"
export PYTHONPATH="$ROOT/pipeline:$ROOT/../dataset/test/rover_v1/code/vendor_py${PYTHONPATH:+:$PYTHONPATH}"
NPROC="${PARAKEET_DDP_NPROC:-4}"
case "$NPROC" in
  ''|*[!0-9]*) echo "PARAKEET_DDP_NPROC must be a positive integer" >&2; exit 2 ;;
esac
(( NPROC >= 1 )) || { echo "PARAKEET_DDP_NPROC must be positive" >&2; exit 2; }

# The companion trainer uses one process per visible accelerator.  Route every
# rank through the runtime-loading wrapper so the verified NeMo/Parakeet tree
# is installed before torchrun imports the trainer in child processes.  VC can
# provide one GPU task per node, so honor its multi-node rank contract when it
# is present and retain standalone single-node operation for a 4-GPU task.
WORLD_SIZE_ENV="${WORLD_SIZE:-1}"
if [[ "$WORLD_SIZE_ENV" =~ ^[0-9]+$ ]] && (( WORLD_SIZE_ENV > 1 )); then
  exec python3 -m torch.distributed.run \
    --nproc_per_node=1 --nnodes="$WORLD_SIZE_ENV" --node_rank="${RANK:-0}" \
    --master_addr="${MASTER_ADDR:?MASTER_ADDR is required for multi-node DDP}" \
    --master_port="${MASTER_PORT:-23456}" \
    "$ROOT/pipeline/torchrun_parakeet_ddp.py" "$@"
fi
exec python3 -m torch.distributed.run --standalone --nproc_per_node="$NPROC" \
  "$ROOT/pipeline/torchrun_parakeet_ddp.py" "$@"
