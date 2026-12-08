#!/usr/bin/env bash
set -euo pipefail
# Canonical queue entry point for the OpenASR five-expert RSI protocol.
# The JSON config freezes all paths, model identities, and the registered
# lambda route; this wrapper only selects the config and invokes the runner.
ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CONFIG="${CONFIG:-$ROOT/runs/openasr_rsi_v2/config/openasr_rsi_lambda07.json}"
[[ -f "$CONFIG" ]] || { echo "missing RSI config: $CONFIG" >&2; exit 2; }
cd "$ROOT"
export PYTHONPATH="$ROOT/pipeline:$ROOT/runtime/rsi_cpu_py311${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export OPENBLAS_NUM_THREADS=1
# This task owns the requested GPUs, so run model actions in-process on the
# visible device lanes. Set RSI_EXECUTION_MODE=remote only for a CPU-only
# coordinator that is intentionally allowed to submit child GPU jobs.
export RSI_EXECUTION_MODE="${RSI_EXECUTION_MODE:-local}"
exec python3 "$ROOT/pipeline/run_openasr_rsi_v1.py" --config "$CONFIG" "$@"
