#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
while [[ ! -f runs/rsi5_v3/results.json || ! -f runs/rsi5_final_blind/data/report.json ]]; do sleep 10; done
python3 -c 'import json; assert not json.load(open("runs/rsi5_final_blind/data/report.json"))["errors"]'
launch() {
  local PAIR_ROLE="$1" PAIR_GPU="$2" PAIR_MODEL="$3"
  shift 3
  docker run --rm --runtime=dcu --ipc=host \
    --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri \
    --group-add 44 --group-add 109 -e "HIP_VISIBLE_DEVICES=$PAIR_GPU" \
    -v /opt/hyhal:/opt/hyhal:ro -v "$ROOT:/workspace/rsi" \
    -v /hpc_stor01/project/ezkws/ai-aps/qwen3_asr/pretrained_models:/workspace/models:ro \
    qwen3-asr:1.7b-dcu-dtk26.04-torch2.11 bash -lc \
    'cd /opt/qwen-dcu && PYTHONPATH=/opt/qwen-dcu:/workspace/rsi/pipeline python3 -u /workspace/rsi/pipeline/verify_rsi5_export.py "$@"' verify \
    --model "$PAIR_MODEL" --manifest /workspace/rsi/runs/rsi5_final_blind/data/audit.jsonl \
    --output "/workspace/rsi/runs/rsi5_final_blind/${PAIR_ROLE}_verification.json" "$@" \
    > "runs/rsi5_final_blind/${PAIR_ROLE}_verification.log" 2>&1
}
launch base 2 /workspace/models/Qwen3-ASR-1.7B &
BASE_JOB=$!
launch candidate 3 /workspace/rsi/runs/rsi5_v3/best_merged_model \
  --adapter /workspace/rsi/runs/rsi5_v3/best_adapter.pt &
CANDIDATE_JOB=$!
wait "$BASE_JOB"
wait "$CANDIDATE_JOB"
python3 pipeline/summarize_rsi_blind.py > runs/rsi5_final_blind/summary.log
