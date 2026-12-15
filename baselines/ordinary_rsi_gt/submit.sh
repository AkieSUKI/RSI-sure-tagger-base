#!/usr/bin/env bash
set -euo pipefail
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
dry=0
companion=0
filtered=0
for arg in "$@"; do
  case $arg in --dry-run) dry=1;; --companion) companion=1;; --speaker-filtered) filtered=1;; *) echo 'Usage: submit.sh [--speaker-filtered] [--companion] [--dry-run]' >&2; exit 2;; esac
done

cd "$(dirname "${BASH_SOURCE[0]}")/../.."
repo_host=$(pwd -P)
repo=/hpc_stor01/home/huifei.wang_sx/RSI-sure-tagger-base
config=pipeline/configs/ordinary_rsi_dev74k_fulltest_16dcu_epoch225_450.json
controller=baselines/ordinary_rsi_gt/primary.py
run_root="$repo/runs/ordinary_rsi_gt_20261210"

if (( filtered )); then
  run_root="$repo/runs/ordinary_rsi_gt_speaker_filtered_20261210"
  python3 baselines/ordinary_rsi_gt/filtered_launch_gate.py "$run_root"
else
# The original fixed December 10 selection must match the live pool.
python3 - "$config" <<'PY'
import json, sys
from pathlib import Path
cfg = json.loads(Path(sys.argv[1]).read_text())
pool = json.loads(Path(cfg["candidate_receipt"]).read_text())
data = json.loads(Path("runs/ordinary_rsi_gt_20261210/data/receipt.json").read_text())
# selection is <ordinary route>/rounds/iteration_01/selection/train.jsonl.
contract = Path(data["selection"]).parents[3] / "run_contract.json"
frozen = json.loads(contract.read_text())["inputs"]["train_candidates"]
if pool["artifacts"]["candidates"]["sha256"] != frozen:
    sys.exit("当前训练候选池已变更。此启动器绑定旧版 3,600 条训练清单；请从当前池重新选样、生成官方标签清单，并在新运行目录从 Base 开训。")
PY
fi

# VC supplies ranks 0..7 to the shared launcher; K100 nodes have four DCUs.
if (( companion )); then
  n=${NUM_TASK:-1}; g=${GPUS_PER_NODE:-1}
  [[ $n =~ ^([1-9]|[12][0-9]|3[0-2])$ && $g =~ ^[12]$ ]] && (( n*g <= 32 )) || {
    echo 'Companion: 1..32 tasks, 1..2 DCUs per task, total up to 32.' >&2; exit 2; }
else
  n=${NUM_TASK:-8}; g=${GPUS_PER_NODE:-4}
  [[ $n =~ ^[1-8]$ && $g =~ ^[1-4]$ ]] || { echo 'Primary: NUM_TASK=1..8, GPUS_PER_NODE=1..4.' >&2; exit 2; }
fi
w=${WORKERS_PER_GPU:-2}
[[ $w =~ ^[12]$ ]] || { echo 'Expected WORKERS_PER_GPU=1..2.' >&2; exit 2; }
[[ -f $config && -f pipeline/run_ordinary_rsi_32dcu_vc.sh ]] || { echo 'Missing ordinary RSI launcher/config' >&2; exit 2; }
if (( ! dry && ! companion )) && [[ ! -f $controller ]]; then
  echo "Missing baseline controller: $controller" >&2
  exit 2
fi
nonce=$(python3 -c 'import uuid; print(uuid.uuid4().hex)')
if (( companion )); then
  attempt=${FLEET_ATTEMPT:?--companion needs the exact primary FLEET_ATTEMPT}
else
  attempt=${FLEET_ATTEMPT:-$nonce}
fi
[[ $attempt =~ ^[[:alnum:]_-]+$ ]] || { echo 'Invalid FLEET_ATTEMPT' >&2; exit 2; }
if (( companion )); then
  wait_sec=${JOIN_TIMEOUT:-300}
  [[ $wait_sec =~ ^[1-9][0-9]{0,4}$ ]] || { echo 'Invalid JOIN_TIMEOUT' >&2; exit 2; }
  job=${JOB:-gt-aux-${nonce:0:10}}
  printf -v command 'cd %q && env RSI_FLEET_ROOT=%q FLEET_ATTEMPT=%q GPUS_PER_NODE=%q WORKERS_PER_GPU=%q COMPANION_ID=%q JOIN_TIMEOUT=%q bash baselines/ordinary_rsi_gt/companion.sh' \
    "$repo" "$run_root" "$attempt" "$g" "$w" "$nonce" "$wait_sec"
else
  job=${JOB:-ordinary-rsi-gt-${attempt:0:10}}
  printf -v command 'cd %q && env CONFIG=%q RSI_FLEET_ROOT=%q FLEET_ATTEMPT=%q GPUS_PER_NODE=%q WORKERS_PER_GPU=%q bash pipeline/run_ordinary_rsi_32dcu_vc.sh %q' \
    "$repo" "$repo/$config" "$run_root" "$attempt" "$g" "$w" "$controller"
fi

if (( filtered )); then
  # Recheck the immutable CPU-preflight receipt inside each newly scheduled pod
  # and select the same fresh run everywhere, including controller children.
  printf -v prefix 'cd %q && python3 baselines/ordinary_rsi_gt/filtered_launch_gate.py %q && export RSI_GT_RUN_ROOT=%q && ' "$repo" "$run_root" "$run_root"
  command="$prefix$command"
fi

args=(vc submit --type pytorch --partition pdgpu-k100 --project english-curation
  --image docker.v2.aispeech.com/hpc/jupyterlab-pytorch-rccl:2.7.1-ubuntu22.04-dtk26.04-py3.11-devel
  --job "$job" --num-task "$n" --gpu-per-task "$g" --cpu-per-task "$((8*g))" --mem-per-task "$((48*g))G"
  --enable-rdma 0 --dir "$repo" --volume "$repo_host:$repo"
  --volume "$repo_host:/aistor$repo"
  --volume /aistor/hpc_stor01/home/tao.liu01:/aistor/hpc_stor01/home/tao.liu01:ro
  --volume /aistor/hpc_stor01/home/tao.liu01:/hpc_stor01/home/tao.liu01:ro
  --volume /aistor/hpc_stor01/home/jiaqi.guo:/hpc_stor01/home/jiaqi.guo:ro
  --volume /aistor/hpc_stor01/project/ezkws:/hpc_stor01/project/ezkws:ro
  --volume /aistor/hpc_stor08/ds/aispeech/g001:/hpc_stor08/ds/aispeech/g001:ro
  --volume /aistor/hpc_stor01/home/huifei.wang_sx/dataset:/aistor/hpc_stor01/home/huifei.wang_sx/dataset:ro
  --volume /aistor/hpc_stor01/home/huifei.wang_sx/dataset:/hpc_stor01/home/huifei.wang_sx/dataset:ro
  --nopassenv --cmd "$command")
if (( companion )); then
  # Each peer can work alone. Do not wait for the entire requested fleet to fit.
  args+=(--min-task 1)
fi
if (( dry )); then
  printf '%q ' "${args[@]}"
  printf '\n'
else
  exec "${args[@]}"
fi
