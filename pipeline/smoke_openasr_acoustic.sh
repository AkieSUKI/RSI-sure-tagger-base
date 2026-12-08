#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
WORK_DIR=${RSI_ACOUSTIC_PROBE_DIR:-$ROOT/runs/openasr_rsi_v2/acoustic_probe}
failed=0
for model in ${RSI_ACOUSTIC_MODELS:-cpu vad brouhaha dnsmos aed dass recrir}; do
  if bash "$ROOT/pipeline/run_openasr_acoustic_model.sh" "$model" \
      --work-dir "$WORK_DIR" --block 0 --batch-size 6 --cpu-workers 4 \
      > "$WORK_DIR/$model.log" 2>&1; then
    echo "ACOUSTIC_SMOKE_OK $model"
  else
    echo "ACOUSTIC_SMOKE_FAILED $model" >&2
    failed=1
  fi
done
exit "$failed"
