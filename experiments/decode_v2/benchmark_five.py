#!/usr/bin/env python3
"""Run a fresh single-device comparison for one RSI expert on a frozen manifest."""
import argparse
from collections import Counter
import fcntl
import json
import math
import os
from pathlib import Path
import runpy
import shutil
import site
import socket
import sys
import threading
import time
from unittest.mock import patch

import benchmark_canary as harness

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PREP = ROOT / "runs/openasr_rsi_upstream_train_v1/preparation"
CONTRACT = PREP.parent / "routes/lambda07_filtered_dev/run_contract.json"
RUNTIMES = {
    "qwen3_asr_1_7b_hf": "qwen-hf", "ark_asr_3b": "ark", "parakeet_tdt_0_6b_v2": "parakeet",
    "canary_qwen_2_5b": "canary", "hojo_asr_v1": "hojo",
}
NATIVE = ROOT / "pipeline/rsi_expert_worker.py"
QWEN_OLD = PREP / "qwen_batched_worker.py"
V2 = HERE / "rsi_expert_worker_batched.py"


def worker(side, argv):
    expert = argv[argv.index("--expert") + 1]
    tao = Path(os.environ.get("TAO_ROOT", "/hpc_stor01/home/tao.liu01/english_curation"))
    packages = str(tao / "runtime" / RUNTIMES[expert] / "lib/python3.11/site-packages")
    sys.path[:0] = [str(HERE), str(ROOT / "pipeline"), str(ROOT.parent / "dataset/test/rover_v1/code/vendor_py")]
    os.environ["RSI_RUNTIME_SITE"] = packages
    site.addsitedir(packages)
    sys.path.insert(0, packages)
    import rsi_audio
    import torch

    if torch.cuda.device_count() != 1 or not torch.version.hip:
        raise RuntimeError("benchmark requires exactly one visible HIP device")
    device = torch.cuda.get_device_properties(0)
    print(json.dumps(dict(event="benchmark_device", name=device.name, hip=torch.version.hip,
                          torch=torch.__version__, hostname=socket.gethostname(),
                          uuid=str(getattr(device, "uuid", "")),
                          pci_bus_id=str(getattr(device, "pci_bus_id", "")))), flush=True)
    read_wave = rsi_audio.read_wave
    lock = threading.Lock()
    started = False

    def measured_read(row):
        nonlocal started
        if not started:
            with lock:
                if not started:
                    started = True
                    print(json.dumps(dict(event="benchmark_first_read", monotonic=time.monotonic())), flush=True)
        return read_wave(row)

    rsi_audio.read_wave = measured_read
    old = QWEN_OLD if os.environ.get("RSI_BENCH_USE_OLD_QWEN") == "1" else NATIVE
    script = V2 if side == "v2" else old
    sys.argv = [str(script), *argv]
    runpy.run_path(str(script), run_name="__main__")


def configuration(argv=None):
    from rsi_expert_worker_batched import DEFAULT_BATCHES
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--expert", choices=sorted(RUNTIMES), required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--contract", type=Path, default=CONTRACT)
    p.add_argument("--adapter", type=Path, help="adapter.pt for both sides, default: contract adapter or base")
    p.add_argument("--model", type=Path, help="override the model directory in the contract")
    p.add_argument("--seed", type=int)
    p.add_argument("--expected-rows", type=int, default=1000)
    p.add_argument("--expected-manifest-sha", "--manifest-sha256", dest="expected_sha")
    p.add_argument("--side", choices=["both", "native", "v2"], default="both")
    p.add_argument("--baseline", choices=["native", "canonical", "contract"], default="contract",
                   help="native/canonical: original single-item worker; contract: active route (Qwen batched)")
    p.add_argument("--batch-size", type=int)
    p.add_argument("--window-rows", type=int)
    p.add_argument("--prep-workers", type=int, default=4)
    p.add_argument("--period", type=float, default=1.0)
    p.add_argument("--check-only", "--dry-run", action="store_true", help="validate inputs on CPU and print the plan")
    a = p.parse_args(argv)
    if a.batch_size is None:
        a.batch_size = DEFAULT_BATCHES[a.expert]
    if a.window_rows is None:
        a.window_rows = 4 * a.batch_size
    if min(a.expected_rows, a.window_rows, a.prep_workers, a.batch_size, a.period) <= 0 or not math.isfinite(a.period):
        p.error("row counts, batching options and period must be positive and finite")
    a.manifest = a.manifest.resolve(strict=True)
    a.contract = a.contract.resolve(strict=True)
    a.output_dir = a.output_dir.resolve()
    return a


def prepare(args):
    contract = json.loads(args.contract.read_bytes())
    source = contract["config"]["experts"][args.expert]
    model = args.model or ROOT / source["model"]
    adapter = args.adapter or source.get("adapter")
    if adapter:
        adapter = (ROOT / adapter).resolve(strict=True) if not args.adapter else Path(adapter).resolve(strict=True)
        if not adapter.is_file():
            raise ValueError(f"adapter is not a file: {adapter}")
    model = model.resolve(strict=True)
    if not model.is_dir():
        raise ValueError(f"missing model directory: {model}")
    rows = list(harness.read_rows(args.manifest))
    if len(rows) != args.expected_rows or len({r["sample_id"] for r in rows}) != len(rows):
        raise ValueError("manifest row count or ID uniqueness mismatch")
    durations = [float(r["duration_sec"]) for r in rows]
    if any(not math.isfinite(x) or x <= 0 for x in durations):
        raise ValueError("invalid audio duration")
    manifest_sha = harness.digest(args.manifest)
    if args.expected_sha and args.expected_sha != manifest_sha:
        raise ValueError("unexpected manifest digest")
    old = NATIVE
    if args.baseline == "contract":
        old_command = source["decode"][:2]
        if old_command == ["bash", "runs/openasr_rsi_upstream_train_v1/preparation/qwen_batched_worker.sh"] and args.expert == "qwen3_asr_1_7b_hf":
            old = QWEN_OLD
        elif old_command != ["bash", "pipeline/run_rsi_expert.sh"]:
            raise ValueError(f"unsupported old decoder in contract: {old_command}")
    inputs = dict(expert=args.expert, runtime=RUNTIMES[args.expert], model=str(model), adapter=str(adapter or ""),
                  seed=args.seed if args.seed is not None else contract["config"]["seed"],
                  base_expected_sha256=None if args.model else contract["models"][args.expert],
                  adapter_sha256=harness.digest(adapter) if adapter else None,
                  manifest=str(args.manifest), manifest_sha256=manifest_sha,
                  rows=len(rows), audio_seconds=sum(durations), datasets=dict(Counter(r.get("dataset") for r in rows)),
                  contract_sha256=harness.digest(args.contract), native_worker=str(old), v2_worker=str(V2),
                  native_worker_sha256=harness.digest(old), v2_worker_sha256=harness.digest(V2),
                  batch_size=args.batch_size, window_rows=args.window_rows, prep_workers=args.prep_workers,
                  period_seconds=args.period, benchmark_sha256=harness.digest(Path(__file__)),
                  timing_harness_sha256=harness.digest(harness.__file__),
                  timing_interval="first native read_wave call after model loading to decode_complete output")
    return rows, inputs


def launch_side(side, args, rows, inputs, smi):
    # The frozen Canary launcher uses these two module globals only to construct
    # its child command. Each harness process handles a single expert serially.
    # Its sampling, timers, receipt validation and JSON formats are shared as-is.
    env = {"RSI_BENCH_USE_OLD_QWEN": "1" if Path(inputs["native_worker"]) == QWEN_OLD else "0"}
    with patch.multiple(harness, EXPERT=args.expert, __file__=__file__), patch.dict(os.environ, env):
        metrics = harness.launch(side, args, rows, inputs["audio_seconds"], inputs, smi)
    expected = dict(expert=args.expert, adapter_sha256=inputs["adapter_sha256"],
                    manifest_sha256=inputs["manifest_sha256"], seed=inputs["seed"])
    if inputs["base_expected_sha256"]:
        expected["base_sha256"] = inputs["base_expected_sha256"]
    if any(metrics["binding"].get(k) != v for k, v in expected.items()):
        raise ValueError(f"{side} output binding differs from benchmark inputs")
    return metrics


def main(argv=None):
    args = configuration(argv)
    rows, inputs = prepare(args)
    if args.check_only:
        print(json.dumps(inputs, indent=2))
        return
    sides = ("v2", "native") if args.side == "both" else (args.side,)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    with (out / "benchmark.lock").open("a") as claim:
        fcntl.flock(claim, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for side in sides:
            if any(out.glob(side + ".*")):
                raise FileExistsError(f"{side} has previous artifacts in {out}; use a fresh directory")
        settings = out / "benchmark.inputs.json"
        if settings.exists() and json.loads(settings.read_bytes()) != inputs:
            raise ValueError("previous side used different benchmark inputs")
        harness.write_json(settings, inputs)
        try:
            smi = next((exe for name in ("rocm-smi", "hy-smi") if (exe := shutil.which(name))
                        and harness.sample(exe)["percent"] is not None), None)
            if smi is None:
                raise RuntimeError("single-device GPU utilization unavailable")
            metrics = {side: launch_side(side, args, rows, inputs, smi) for side in sides}
            if len(sides) == 2:
                native, v2 = metrics["native"], metrics["v2"]
                if native["device"] != v2["device"] or native["binding"] != v2["binding"]:
                    raise ValueError("native and v2 used different devices, inputs or adapters")
                comparison = harness.compare(args.manifest, out / "native.jsonl.gz", out / "v2.jsonl.gz")
                result = dict(inputs=inputs, metrics=metrics, comparison=comparison,
                              decode_speedup=native["timing"]["decode_seconds"] / v2["timing"]["decode_seconds"],
                              end_to_end_speedup=native["timing"]["end_to_end_seconds"] / v2["timing"]["end_to_end_seconds"])
                harness.write_json(out / "result.json", result)
            harness.write_json(out / "progress.json", dict(phase="complete", rows=len(rows), sides=sides))
        except BaseException as exc:
            progress = out / "progress.json"
            state = json.loads(progress.read_bytes()) if progress.exists() else {}
            harness.write_json(progress, {**state, "phase": "failed", "error": str(exc)})
            raise


if __name__ == "__main__":
    if sys.argv[1:2] == ["--worker"]:
        worker(sys.argv[2], sys.argv[3:])
    else:
        main()
