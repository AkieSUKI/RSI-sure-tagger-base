#!/usr/bin/env bash
set -euo pipefail

# Backward-compatible name.  The old implementation mixed two initialization
# lines and selected the first improving parameter.  Delegate to the OpenASR
# v1 runner, which freezes one Train/ROVER manifest and evaluates
# all four candidates for every expert before accepting a checkpoint.
ROOT="${ROOT:-/workspace/rsi}"
exec bash "$ROOT/pipeline/run_openasr_rsi_3_dcu.sh" "$@"
