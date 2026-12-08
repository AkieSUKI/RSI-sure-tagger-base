#!/usr/bin/env bash
set -euo pipefail
entry="$(cd "$(dirname "$0")" && pwd)"
args=("$@")
run=""
for ((i=0; i<${#args[@]}; i++)); do
  if [[ ${args[i]} == --run ]]; then run="${args[i+1]}"; break; fi
done
[[ -d "$run/runtime/sonar_py310" ]] || { echo "Missing SONAR runtime under $run" >&2; exit 2; }
export PYTHONPATH="$run/runtime/sonar_py310:$entry:$entry/../../pipeline"
export LD_LIBRARY_PATH="$run/runtime/sonar_native:$run/runtime/sonar_py310/lib:$run/runtime/sonar_py310/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=6
exec /usr/bin/python3 -u "$entry/sonar_score.py" "$@"
