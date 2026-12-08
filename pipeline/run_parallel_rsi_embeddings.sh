#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export RSI_RUNTIME_SITE=/hpc_stor01/home/tao.liu01/english_curation/runtime/qwen-hf/lib/python3.11/site-packages
export PYTHONPATH="$ROOT/pipeline:$ROOT/../dataset/test/rover_v1/code/vendor_py"
exec python3 -u -c 'import os,sys,site,runpy; p=os.environ["RSI_RUNTIME_SITE"]; site.addsitedir(p); sys.path.insert(0,p); sys.argv=sys.argv[1:]; runpy.run_path(sys.argv[0],run_name="__main__")' "$ROOT/pipeline/parallel_rsi_embeddings.py" "$@"
