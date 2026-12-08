"""VC pod entrypoint: release early allocations; run one torchrun per expert under the gang guard."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import runpy
import site
import socket
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(data))
    temp.replace(path)


def node_rank():
    host = socket.gethostname()
    suffix_rank = 0 if host.endswith("-master-0") else 1 if host.endswith("-worker-0") else None
    rank = int(os.environ["RANK"]) if "RANK" in os.environ else suffix_rank
    if rank not in (0, 1) or (suffix_rank is not None and suffix_rank != rank):
        raise RuntimeError(f"invalid VC node rank {rank}, host={host}")
    return rank


def nodes(args):
    from formal_physical import nodes_from_receipt
    receipt=args.attempt/'submission.json'
    if not receipt.is_file():
        return 2  # Existing launcher invocations use the original 2 x 4 layout.
    count=nodes_from_receipt(json.loads(receipt.read_text()))
    if count==1 and not (args.run/'formal_protocol.json').is_file():
        raise RuntimeError('a single-node request must reference a formal protocol')
    return count


def rank_worker(args):
    from rsi_rounds import MODELS, RUNTIMES

    model_root = Path(os.environ.get("TAO_ROOT", "/hpc_stor01/home/tao.liu01/english_curation"))
    runtime = model_root / "runtime" / RUNTIMES[args.expert] / "lib/python3.11/site-packages"
    if not runtime.is_dir():
        raise FileNotFoundError(runtime)
    site.addsitedir(str(runtime))
    sys.path.insert(0, str(runtime))
    local = int(os.environ["LOCAL_RANK"])
    rank = int(os.environ["RANK"])
    if int(os.environ["WORLD_SIZE"]) != 4*nodes(args) or not 0 <= local < 4 or rank != args.node * 4 + local:
        raise RuntimeError(f"incorrect 2x4 rank map: rank={rank} local={local} node={args.node}")
    os.environ.update(
        RSI_RUNTIME_SITE=str(runtime), RSI_PHASE_FILE=str(args.phase_dir / f"rank{local}.json")
    )
    import torch

    if not torch.version.hip or torch.cuda.device_count() != 4:
        raise RuntimeError("expected precisely four allocated HIP devices per task")
    torch.cuda.set_device(local)
    if nodes(args)==1:
        from qwen3_dev_gpu_monitor import hip_pci
        pci=hip_pci(4)
        if not pci or len(set(pci))!=4:
            raise RuntimeError('single-node training cannot identify its four physical devices')
        atomic(args.attempt/'physical'/args.expert/f'rank{rank}.json',
               dict(node=0,rank=rank,local_rank=local,pci=pci[local],host=socket.gethostname(),
                    device=torch.cuda.get_device_name(local),hip=torch.version.hip))
    sys.argv = [
        str(HERE / "gang_train.py"),
        "--run",
        str(args.run),
        "--round",
        str(args.round),
        "--expert",
        args.expert,
        "--phase-dir",
        str(args.phase_dir),
        "--physical-cards",str(4*nodes(args)),
    ]
    runpy.run_path(sys.argv[0], run_name="__main__")


def run_all(args, rank):
    from expert_boundary import finish_expert, start_expert, TRAIN_ORDER
    from rsi_rounds import MODELS

    phase_dir = Path(os.environ["RSI_GANG_PHASE_DIR"])
    phase_dir.mkdir(parents=True, exist_ok=True)
    node_count=nodes(args)
    master_addr = "127.0.0.1" if node_count==1 else os.environ["MASTER_ADDR"]
    master_port = int(os.environ.get("MASTER_PORT", "23456"))
    env = dict(
        os.environ,
        PYTHONUNBUFFERED="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="3",
    )
    env["PYTHONPATH"] = os.pathsep.join(
        map(
            str,
            [
                ROOT / "pipeline",
                ROOT / "experiments/decode_v2",
                HERE,
                HERE / "vendor_runtime",
                ROOT / "runtime/rsi_cpu_py311",
                ROOT.parent / "dataset/test/rover_v1/code/vendor_py",
            ],
        )
    )
    receipt = args.attempt/'submission.json'
    finished = json.loads(receipt.read_text()).get('verified_complete', {}) if receipt.exists() else {}
    prefetch = {}
    if receipt.exists():
        from concurrent.futures import ThreadPoolExecutor
        from hf_stage import EXPERTS as staged_experts, log as log_stage, stage_model as stage_hf
        from hojo_stage import stage_model as stage_hojo

        model_dir = Path(os.environ.get("TAO_ROOT", "/hpc_stor01/home/tao.liu01/english_curation")) / "models"
        # One sequential reader per node. Import and compute on the preceding expert
        # proceed while subsequent multi-gigabyte weight bundles become local.
        pool = ThreadPoolExecutor(max_workers=1)
        for candidate in TRAIN_ORDER:
            if candidate in finished:
                continue
            source = model_dir / MODELS[candidate]
            if candidate in staged_experts:
                prefetch[candidate] = pool.submit(stage_hf, candidate, source)
            elif candidate == "hojo_asr_v1":
                prefetch[candidate] = pool.submit(stage_hojo, source, log_stage)
        pool.shutdown(wait=False)
    for i, expert in enumerate(TRAIN_ORDER):
        launch = start_expert(phase_dir, i, expert)
        if expert in finished:
            atomic(launch.directory(phase_dir)/'skipped.json',
                   dict(reason='prior verified worker completion', expert=expert, complete_sha256=finished[expert]))
            finish_expert(phase_dir, launch)
            continue
        # The HF workers acquire the same cache lock after their normal torch launch,
        # so the CPU import/rendezvous can overlap I/O. Propagate prefetch errors here
        # only when it has already finished.
        if expert in prefetch and prefetch[expert].done():
            prefetch[expert].result()
        port = master_port + i if master_port + i <= 65535 else master_port - i
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "torch.distributed.run",
            f"--nnodes={node_count}",
            "--nproc_per_node=4",
            f"--node_rank={rank}",
            f"--master_addr={master_addr}",
            f"--master_port={port}",
            # argparse otherwise expands worker options such as --node and --run
            # against torchrun's own options, even after the script name.
            "--",
            str(HERE / "gang_node.py"),
            "--rank-worker",
            "--node",
            str(rank),
            "--expert",
            expert,
            "--phase-dir",
            str(launch.directory(phase_dir)),
            "--run",
            str(args.run),
            "--round",
            str(args.round),
            "--attempt",
            str(args.attempt),
        ]
        subprocess.run(cmd, check=True, env=env)
        finish_expert(phase_dir, launch)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--round", type=int, choices=(1, 2), required=True)
    p.add_argument("--attempt", type=Path, required=True)
    p.add_argument("--workers", action="store_true")
    p.add_argument("--rank-worker", action="store_true")
    p.add_argument("--node", type=int)
    p.add_argument("--expert")
    p.add_argument("--phase-dir", type=Path)
    args = p.parse_args()
    if args.rank_worker:
        rank_worker(args)
        return
    if nodes(args)==1:
        rank=int(os.environ.get("RANK","0"))
        if rank!=0: raise ValueError("single-node training requires VC node rank zero")
    else:
        rank=node_rank()
    if args.workers:
        run_all(args, rank)
        return
    out = args.attempt / f"node{rank}"
    marker = args.run / f"round{args.round}" / "prepared.json"
    # One irrevocable readiness decision shared by both pods, including when the second starts much later.
    lock = args.attempt / "readiness.lock"
    import fcntl

    with lock.open("a") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX)
        snapshot = args.attempt / "readiness.json"
        if not snapshot.exists():
            atomic(snapshot, dict(ready=marker.is_file(), utc=time.time(), observed_by=rank))
        ready = json.loads(snapshot.read_text())["ready"]
    if not ready:
        atomic(
            out / "early.json",
            dict(
                round=args.round,
                node=rank,
                host=socket.gethostname(),
                utc=time.time(),
                reason="round preparation was incomplete when allocation started",
            ),
        )
        return
    atomic(
        out / "started.json", dict(round=args.round, node=rank, host=socket.gethostname(), utc=time.time())
    )
    cli = [
        sys.executable,
        "-u",
        str(HERE / "gang_guard.py"),
        "--out",
        str(args.attempt / "gpu"),
        "--node-rank",
        str(rank),
        "--",
        sys.executable,
        "-u",
        str(HERE / "gang_node.py"),
        "--workers",
        "--run",
        str(args.run),
        "--round",
        str(args.round),
        "--attempt",
        str(args.attempt),
    ]
    with (out / "worker.log").open("a") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
    os.execv(sys.executable, cli)


if __name__ == "__main__":
    main()
