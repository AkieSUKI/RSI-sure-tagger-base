#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
RUN_ROOT=${RUN_ROOT:-$ROOT/runs/openasr_rsi_v2}
TAO=${TAO_ROOT:-/hpc_stor01/home/tao.liu01/english_curation}
for expert in ${RSI_SMOKE_EXPERTS:-canary_qwen_2_5b qwen3_asr_1_7b_hf hojo_asr_v1 ark_asr_3b parakeet_tdt_0_6b_v2}; do
  case "$expert" in
    canary*) model="$TAO/models/Canary-Qwen-2.5B/load_model";;
    qwen*) model="$TAO/models/Qwen3-ASR-1.7B-hf";;
    hojo*) model="$TAO/models/Hojo-ASR-V1";;
    ark*) model="$TAO/models/ARK-ASR-3B";;
    parakeet*) model="$TAO/models/Parakeet-TDT-0.6B-V2";;
  esac
  output="$RUN_ROOT/smoke/${RSI_SMOKE_RUN_ID:-${VC_JOB_ID:-${HOSTNAME:-local}}}/$expert"
  mkdir -p "$output"
  bash "$ROOT/pipeline/run_rsi_expert.sh" "$expert" --action smoke --model "$model" \
    --manifest "$RUN_ROOT/input/smoke_audio.jsonl" --output "$output" > "$output/runtime.log" 2>&1
  echo "SMOKE_OK $expert $output"
done
