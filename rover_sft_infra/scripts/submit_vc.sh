#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)
export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
exec python3 -m rover_sft_infra submit-vc --config "${1:?usage: submit_vc.sh CONFIG [OPTIONS]}" "${@:2}"
