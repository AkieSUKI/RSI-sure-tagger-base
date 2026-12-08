"""Small RPC bridge so a Python 3.10 RSI job can reuse the CPU PyTorch 3.11 runtime."""

from __future__ import annotations
import atexit
import json
import hashlib
import shutil
import os
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
RUNTIME = Path(os.environ.get("RSI_ROVER_RUN", ROOT / "runs" / "rover_read_rsi_20261202")) / "runtime"
PYTHON = os.environ.get("RSI_TABLE_PYTHON", "/hpc_stor01/home/tao.liu01/envs/mt-py311/bin/python")
WORKER = Path(__file__).with_name("advanced_models.py")
ENV = {
    **os.environ,
    "PYTHONPATH": str(RUNTIME / "advanced_py311"),
    "OMP_NUM_THREADS": "4",
    "OPENBLAS_NUM_THREADS": "1",
}
WORKERS = {}
PRED = {}


def train_advanced(x, y, weights, validation, mode, out, seed):
    import numpy as np

    with tempfile.TemporaryDirectory(dir=out) as tmp:
        matrix = Path(tmp) / "matrix.npz"
        np.savez(
            matrix,
            x=np.array(x, dtype=np.float32),
            y=np.array(y, dtype=np.float32),
            w=np.array(weights),
            validation=np.array(validation, dtype=np.float32),
        )
        result = []
        for kind in ("tabm", "tabiclv2"):
            request = Path(tmp) / "request.json"
            response = Path(tmp) / "response.json"
            req = dict(
                matrix=str(matrix.resolve()),
                seed=seed,
                prefix=str((Path(out) / f"{mode}_{kind}").resolve()),
                kind=kind,
            )
            request.write_text(json.dumps(req))
            # Replay only identical train/validation numbers, objective, weights, software and seed.
            fingerprint = hashlib.sha256(WORKER.read_bytes() + str(seed).encode() + kind.encode())
            for name in ("x", "y", "w", "validation"):
                with np.load(matrix) as packed:
                    arr = packed[name]
                fingerprint.update(str((arr.dtype.str, arr.shape)).encode())
                fingerprint.update(arr.tobytes())
            cache = RUNTIME / "model_cache" / fingerprint.hexdigest()
            suffix = ".pt" if kind == "tabm" else ".npz"
            dest_model = Path(req["prefix"]).with_suffix(suffix)
            if (cache / "predictions.json").is_file():
                shutil.copyfile(cache / ("model" + suffix), dest_model)
                obj = dict(
                    model={"kind": kind, "path": str(dest_model)},
                    predictions=json.loads((cache / "predictions.json").read_text()),
                )
                (Path(out) / f"{mode}_{kind}.log").write_text(
                    "Reused exact matching inputs and model from " + str(cache) + "\n"
                )
            else:
                with (Path(out) / f"{mode}_{kind}.log").open("w") as logs:
                    subprocess.run(
                        [PYTHON, "-u", str(WORKER), "fit", str(request), str(response)],
                        check=True,
                        env=ENV,
                        stdout=logs,
                        stderr=subprocess.STDOUT,
                    )
                obj = json.loads(response.read_text())
                cache.parent.mkdir(exist_ok=True, parents=True)
                with tempfile.TemporaryDirectory(dir=cache.parent) as cache_tmp:
                    stage = Path(cache_tmp) / "bundle"
                    stage.mkdir()
                    shutil.copyfile(dest_model, stage / ("model" + suffix))
                    (stage / "predictions.json").write_text(json.dumps(obj["predictions"]))
                    try:
                        stage.rename(cache)
                    except OSError:
                        if not (cache / "predictions.json").is_file():
                            raise
            model = obj["model"]
            model["sha256"] = hashlib.sha256(Path(model["path"]).read_bytes()).hexdigest()
            for vals, score in zip(validation, obj["predictions"]):
                PRED[(model["path"], tuple(vals))] = score
            result.append(model)
        return result


def prefetch(model, x):
    key = model["path"]
    missing = list(dict.fromkeys(tuple(v) for v in x if (key, tuple(v)) not in PRED))
    if missing:
        proc = WORKERS.get(key)
        if proc is None or proc.poll() is not None:
            if (
                model.get("sha256")
                and hashlib.sha256(Path(key).read_bytes()).hexdigest() != model["sha256"]
            ):
                raise ValueError(f"Frozen model data changed: {key}")
            proc = subprocess.Popen(
                [PYTHON, "-u", str(WORKER), "predict"],
                env=ENV,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                text=True,
            )
            WORKERS[key] = proc
        proc.stdin.write(json.dumps(dict(model=model, x=missing)) + "\n")
        proc.stdin.flush()
        response = proc.stdout.readline()
        if not response:
            raise RuntimeError(f"CPU predictor for {model['kind']} exited with code {proc.poll()}")
        scores = json.loads(response)
        if len(scores) != len(missing):
            raise ValueError("partial batch from model predictor")
        for row, score in zip(missing, scores):
            PRED[(key, row)] = score


def prediction(model, x):
    key = (model["path"], tuple(x))
    if key not in PRED:
        prefetch(model, [x])
    return PRED[key]


def predictor_peak_rss_kib(policy):
    """Read the live CPU model worker's process high-water RSS on Linux."""
    model = policy.get("model", {})
    process = WORKERS.get(model.get("path"))
    if process is None:
        return None
    try:
        for line in Path(f"/proc/{process.pid}/status").read_text().splitlines():
            if line.startswith("VmHWM:"):
                return int(line.split()[1])
    except OSError:
        pass
    return None


@atexit.register
def close():
    for proc in WORKERS.values():
        if proc.poll() is None:
            proc.stdin.close()
            proc.wait()
