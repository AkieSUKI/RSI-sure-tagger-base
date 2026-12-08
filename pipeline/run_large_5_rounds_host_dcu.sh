#!/usr/bin/env bash
set -euo pipefail

# Historical launcher name.  Use the OpenASR v1 local DCU wrapper so it shares
# the frozen Dev=Audit manifest and five-expert runner.
ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
exec bash "$ROOT/pipeline/run_openasr_rsi_3_host.sh" "$@"
