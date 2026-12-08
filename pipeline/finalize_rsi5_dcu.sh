#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
RUN="${RSI_RUN:-rsi5_v1}"
while [[ ! -f "runs/$RUN/results.json" ]]; do sleep 10; done
BEST="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["best"]["round"])' "runs/$RUN/results.json")"
if [[ "$BEST" == 0 ]]; then ROUND=round_00_base; else ROUND="$(printf 'round_%02d' "$BEST")"; fi
docker run --rm --runtime=dcu --ipc=host \
  --device=/dev/kfd --device=/dev/mkfd --device=/dev/dri \
  --group-add 44 --group-add 109 -e "HIP_VISIBLE_DEVICES=${RSI_VERIFY_DEVICE:-0}" \
  -v /opt/hyhal:/opt/hyhal:ro -v "$ROOT:/workspace/rsi" \
  qwen3-asr:1.7b-dcu-dtk26.04-torch2.11 \
  bash -lc 'cd /opt/qwen-dcu && PYTHONPATH=/opt/qwen-dcu:/workspace/rsi/pipeline python3 -u /workspace/rsi/pipeline/verify_rsi5_export.py "$@"' verify \
  --model "/workspace/rsi/runs/$RUN/best_merged_model" \
  --adapter "/workspace/rsi/runs/$RUN/best_adapter.pt" \
  --manifest "/workspace/rsi/runs/$RUN/data/audit.jsonl" \
  --expected-predictions "/workspace/rsi/runs/$RUN/$ROUND/audit_predictions.jsonl" \
  --output "/workspace/rsi/runs/$RUN/export_verification.json" \
  > "runs/$RUN/export_verification.log" 2>&1
# The platform Docker wrapper may mask an inner nonzero exit code. Require
# the concrete complete verification artifact before generating a report.
python3 -c 'import json,sys; assert json.load(open(sys.argv[1]))["status"]=="complete"' "runs/$RUN/export_verification.json"
python3 pipeline/summarize_rsi5.py --run "runs/$RUN" > "runs/$RUN/summary_report.log"
