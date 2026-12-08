#!/usr/bin/env bash
set -euo pipefail

# Run the registered selection routes on one frozen candidate decode.  The
# quality baseline and Q-MMR alpha=1 are followed by Hybrid-MMR alpha=.5/.0.
CANDIDATES="${CANDIDATES:?set CANDIDATES to one frozen five-expert candidate decode}"
RELIABILITY="${RELIABILITY:?set RELIABILITY to basis=official_dev_gt JSON}"
OUTPUT_ROOT="${OUTPUT_ROOT:?set OUTPUT_ROOT for route artifacts}"
ASSIGNMENTS="${ASSIGNMENTS:?set ASSIGNMENTS to the frozen train cluster assignment manifest}"
TARGET_EMBEDDINGS="${TARGET_EMBEDDINGS:-}"
PER_CLUSTER="${PER_CLUSTER:-300}"
TAU="${TAU:-1.0}"
SEED="${SEED:-20261118}"

[[ -n "$TARGET_EMBEDDINGS" ]] || {
  echo "TARGET_EMBEDDINGS is required to run the complete registered route comparison" >&2
  exit 2
}

run_selector() {
  local output="$1" method="$2" lambda="$3" alpha="$4"
  args=(--candidates "$CANDIDATES" --reliability "$RELIABILITY" --output-dir "$output" --method "$method" --lambda "$lambda" --alpha "$alpha" --tau "$TAU" --per-cluster "$PER_CLUSTER" --seed "$SEED")
  args+=(--assignments "$ASSIGNMENTS")
  if [[ "$method" == "hybrid_mmr" ]]; then
    [[ -n "$TARGET_EMBEDDINGS" ]] || { echo "TARGET_EMBEDDINGS is required for Hybrid-MMR" >&2; exit 2; }
    args+=(--target-embeddings "$TARGET_EMBEDDINGS")
  fi
  python3 "$(dirname "${BASH_SOURCE[0]}")/select_rsi_train.py" "${args[@]}"
}

run_selector "$OUTPUT_ROOT/quality_top" quality_top 1.0 1.0
run_selector "$OUTPUT_ROOT/q_mmr_lambda_0.7" q_mmr 0.7 1.0
run_selector "$OUTPUT_ROOT/hybrid_mmr_alpha_0.5" hybrid_mmr 0.7 0.5
run_selector "$OUTPUT_ROOT/hybrid_mmr_alpha_0.0" hybrid_mmr 0.7 0.0
