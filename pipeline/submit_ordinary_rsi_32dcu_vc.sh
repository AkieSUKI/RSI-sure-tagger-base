#!/usr/bin/env bash
set -euo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
cd "$(dirname "${BASH_SOURCE[0]}")/.."
ROOT=$(pwd -P)
CONFIG=${CONFIG:-pipeline/configs/ordinary_rsi_dev74k_fulltest_32dcu.json}
CONTAINER_ROOT=${CONTAINER_ROOT:-$ROOT}
ROOT_HOST=${ROOT_HOST:-$ROOT}
IMAGE=${IMAGE:-docker.v2.aispeech.com/hpc/jupyterlab-pytorch-rccl:2.7.1-ubuntu22.04-dtk26.04-py3.11-devel}
JOB=${JOB:-${USER:-unknown}-ordinary-rsi-$(date +%Y%m%d-%H%M%S)}
case "$#:${1-}" in 0:|1:--dry-run) ;; *) echo "Usage: $0 [--dry-run]" >&2; exit 2;; esac
CONFIG=$(realpath -e -- "$CONFIG")
[[ $CONFIG == "$ROOT"/* && -f $CONFIG ]] || { echo 'CONFIG must be a file in the repository' >&2; exit 2; }
python3 -B pipeline/run_openasr_rsi_v1.py --config "$CONFIG" --preflight --lr-mode low
attempt=$(python3 -c 'import uuid; print(uuid.uuid4().hex)')
printf -v cmd 'cd %q && CONFIG=%q FLEET_ATTEMPT=%q bash pipeline/run_ordinary_rsi_32dcu_vc.sh' \
  "$CONTAINER_ROOT" "$CONTAINER_ROOT/${CONFIG#"$ROOT"/}" "$attempt"
NUM_TASK=${NUM_TASK:-8}
args=(vc submit --type pytorch --partition pdgpu-k100 --project english-curation --image "$IMAGE" --job "$JOB"
  --num-task "$NUM_TASK" --cpu-per-task 32 --mem-per-task 192G --gpu-per-task 4 --enable-rdma 0 --dir "$CONTAINER_ROOT"
  --volume "$ROOT_HOST:$CONTAINER_ROOT"
  --volume "/aistor/hpc_stor01/home/tao.liu01:/aistor/hpc_stor01/home/tao.liu01:ro"
  --volume "/aistor/hpc_stor01/home/tao.liu01:/hpc_stor01/home/tao.liu01:ro"
  --volume "/aistor/hpc_stor01/home/jiaqi.guo:/hpc_stor01/home/jiaqi.guo:ro"
  --volume "/aistor/hpc_stor01/project/ezkws:/hpc_stor01/project/ezkws:ro"
  --volume "/aistor/hpc_stor01/home/huifei.wang_sx/dataset:/aistor/hpc_stor01/home/huifei.wang_sx/dataset:ro"
  --volume "/aistor/hpc_stor01/home/huifei.wang_sx/dataset:/hpc_stor01/home/huifei.wang_sx/dataset:ro"
  --nopassenv --cmd "$cmd")
if [[ $CONTAINER_ROOT != /hpc_stor01/home/huifei.wang_sx/RSI-sure-tagger-base ]]; then
  args+=(--volume "$ROOT_HOST:/hpc_stor01/home/huifei.wang_sx/RSI-sure-tagger-base")
fi
if [[ ${1:-} == --dry-run ]]; then printf '%q ' "${args[@]}"; printf '\n'; exit 0; fi
exec "${args[@]}"
