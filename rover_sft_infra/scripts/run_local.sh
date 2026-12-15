#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
export PYTHONPATH="$root:$root/pipeline:/aistor/hpc_stor01/home/tao.liu01/codes/asr/Qwen3-ASR"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 PYTHONUNBUFFERED=1
config=${1:?usage: run_local.sh CONFIG [--stage run|train|eval] [OPTIONS]}
shift
stage=run
args=()
while (($#)); do
    case "$1" in
        --stage) stage=${2:?missing stage}; shift ;;
        --stage=*) stage=${1#*=} ;;
        *) args+=("$1") ;;
    esac
    shift
done
case "$stage" in
    run|train|eval) exec python3 -m rover_sft_infra "$stage" --config "$config" "${args[@]}" ;;
    *) echo "Invalid stage: $stage" >&2; exit 2 ;;
esac
