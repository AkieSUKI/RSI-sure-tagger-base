#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export CONFIG=pipeline/configs/ordinary_rsi_dev74k_fulltest_16dcu_epoch225_450.json
export NUM_TASK=4
exec bash pipeline/submit_ordinary_rsi_32dcu_vc.sh "$@"
