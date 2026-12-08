"""Submit or reconcile a two-task, eight-K100 allocation for one RSI round."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import uuid

from queue_status import CANCELED, FINISHED, QueueUnavailable, lookup_receipts
from vc_stage import EXPERT_IMAGE, ROOT

HERE = ROOT / "experiments" / "rover_read_rsi"
KNOWN_SETTINGS = {
    "RSI_TRAIN_BATCH",
    "RSI_TRAIN_MICROBATCH",
    "RSI_DECODE_BATCH",
    "RSI_DECODE_PREFETCH",
    "RSI_DECODE_READERS",
}


def atomic(path, value):
    temp = path.with_suffix(f".{os.getpid()}.tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def make_command(run, iteration, out, label, settings, formal_physical_cards=8):
    if formal_physical_cards not in (4,8) or (formal_physical_cards==4 and not (run/"formal_protocol.json").is_file()):
        raise ValueError("four-card execution is an explicit formal training option")
    env = ["env", "PYTHONDONTWRITEBYTECODE=1", "PYTHONUNBUFFERED=1"]
    for key, value in sorted(settings.items()):
        if key not in KNOWN_SETTINGS or not str(value).isdigit() or int(value) < 1:
            raise ValueError(f"invalid gang setting {key}={value}")
        env.append(f"{key}={int(value)}")
    command = (
        "export LD_LIBRARY_PATH=/opt/dtk/.hyhal/rocm_smi/lib:${LD_LIBRARY_PATH:-}; exec "
        + shlex.join(
            [
                *env,
                "python3",
                "-u",
                str(HERE / "gang_node.py"),
                "--run",
                str(run),
                "--round",
                str(iteration),
                "--attempt",
                str(out),
            ]
        )
    )
    args = [
        "vc",
        "submit",
        "--type",
        "pytorch",
        "--project",
        "english-curation",
        "--partition",
        "pdgpu-k100",
        "--image",
        EXPERT_IMAGE,
        "--job",
        label,
        "--num-task",
        str(formal_physical_cards//4),
        "--gpu-per-task",
        "4",
        "--cpu-per-task",
        "32",
        "--mem-per-task",
        "256G",
        "--enable-rdma",
        "0" if formal_physical_cards==4 else "1",
        "--dir",
        str(ROOT),
    ]
    for path, mode in (
        (ROOT, ""),
        (ROOT.parent / "dataset/test/rover_v1/code", ":ro"),
        (Path("/hpc_stor01/home/tao.liu01"), ":ro"),
    ):
        for dest in (str(path), "/aistor" + str(path)):
            args += ["--volume", f"/aistor{path}:{dest}{mode}"]
    return [*args, "--nopassenv", "--cmd", command]


def reconcile(path, record):
    age = (datetime.now(timezone.utc) - datetime.fromisoformat(record["utc"])).days
    try:
        proc = subprocess.run(
            ["vc", "list", "-p", "pdgpu-k100", "--show-all", "--days", str(max(7, age + 2))],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (subprocess.TimeoutExpired, OSError) as exc:
        raise QueueUnavailable(str(exc)) from exc
    if proc.returncode or proc.stderr.strip():
        raise QueueUnavailable(f"vc list unavailable: {proc.stderr[-350:]}")
    columns = None
    matches = []
    for line in proc.stdout.splitlines():
        if not line.strip() or set(line.strip()) <= {"-", "+"}:
            continue
        fields = [c.strip() for c in line.split("|")]
        if columns is None:
            names = [v.casefold() for v in fields]
            if not {"name", "jobdesc"} <= set(names):
                raise QueueUnavailable("VC did not return job descriptions")
            columns = names.index("name"), names.index("jobdesc")
            continue
        if len(fields) <= max(columns) or not fields[columns[0]].startswith("job-"):
            raise QueueUnavailable("incomplete VC table during submission reconciliation")
        if fields[columns[1]] == record["label"]:
            matches.append(fields[columns[0]])
    if columns is None or len(matches) != 1:
        raise QueueUnavailable(
            f"submission {record['label']} has {len(matches)} visible matches; retain intent and retry lookup"
        )
    record.update(job=matches[0], phase="confirmed", reconciled=True)
    atomic(path, record)
    return path


def verified_resume(run, iteration):
    """Freeze confirmed expert completions once on the submitting host."""
    from rsi_rounds import EXPERTS, read_json, sha, rows
    dest = run/f'round{iteration}'
    manifest = dest/'prepared.json'
    if not manifest.is_file():
        return {}
    prepared = read_json(manifest)
    saved = {}
    for expert in EXPERTS:
        folder = dest/'experts'/expert
        complete = folder/'complete.json'
        if not complete.is_file():
            continue
        receipt = read_json(complete)
        training = read_json(folder/'training.json')
        decision = read_json(folder/'decision.json')
        binding = receipt['binding']
        if (binding != training['binding'] or binding['iteration'] != iteration or binding['expert'] != expert
                or binding['train_sha256'] != prepared['train_sha256'] or receipt['world_size'] not in ((4,8) if (run/'formal_protocol.json').is_file() else (8,))
                or training['adapter_sha256'] != sha(folder/'adapter.pt') or receipt['decision'] != decision):
            raise RuntimeError(f'Cannot verify an expert resume artifact: {folder}')
        sets = [('validation', 'validation')]
        if receipt['refresh']:
            sets.append(('refresh_audio', 'refresh'))
        for manifest_name, predictions in sets:
            required = {r['sample_id'] for r in rows(dest/f'{manifest_name}.jsonl')}
            available = {r['sample_id'] for r in rows(folder/f'{predictions}_predictions.jsonl')}
            if required != available:
                raise RuntimeError(f'Incomplete {predictions} for {expert}')
        saved[expert] = sha(complete)
    return saved


def submit(run, iteration, *, retry_from=None, settings=None, formal_physical_cards=None, retry_cause=None):
    if iteration not in (1, 2):
        raise ValueError("round must be 1 or 2")
    run = Path(run).absolute()
    if str(run).startswith("/aistor/hpc_stor01/"):
        run = Path(str(run).removeprefix("/aistor"))
    queue = run / "queue"
    queue.mkdir(parents=True, exist_ok=True)
    formal=(run/"formal_protocol.json").is_file()
    with ExitStack() as locks:
        # The same lock covers manual evidence/training requests and the controller for this run.
        if formal:
            shared=locks.enter_context((queue/".evidence-submit.lock").open("a"))
            fcntl.flock(shared,fcntl.LOCK_EX)
        lock=locks.enter_context((queue/f".gang-r{iteration}.lock").open("a"))
        fcntl.flock(lock,fcntl.LOCK_EX)
        receipts = sorted(
            queue.glob(f"gang-r{iteration}-*/submission.json"),
            key=lambda p: json.loads(p.read_text())["utc"],
        )
        if receipts:
            path = receipts[-1]
            record = json.loads(path.read_text())
            if not record.get("job"):
                reconcile(path, record)
            if retry_from is None or record["job"] != retry_from:
                return path
            if not (run / f"round{iteration}" / "prepared.json").is_file():
                raise RuntimeError("round not ready to requeue")
            state = lookup_receipts([path]).get(retry_from)
            if state not in FINISHED or state in CANCELED:
                raise RuntimeError(f"gang may not be requeued: {retry_from} state={state!r}")
        elif retry_from:
            raise RuntimeError("no previous submission matching retry request")
        if formal:
            from formal_evidence_request import require_released
            require_released(queue.glob("*/submission.json"))
        nonce = uuid.uuid4().hex[:10]
        label = f"rr-gang-r{iteration}-{nonce}"
        out = queue / f"gang-r{iteration}-{nonce}"
        settings = dict(settings or {})
        if formal_physical_cards is None:
            formal_physical_cards=record.get('formal_physical_cards',8) if receipts else 8
        args = make_command(run, iteration, out, label, settings,formal_physical_cards)
        out.mkdir()
        path = out / "submission.json"
        record = dict(
            stage="gang",
            round=iteration,
            job=None,
            utc=datetime.now(timezone.utc).isoformat(),
            label=label,
            phase="submitting",
            retry_from=retry_from,
            settings=settings,
            argv=args,
            verified_complete=verified_resume(run, iteration),
            nodes=formal_physical_cards//4,
            gpus_per_node=4,
        )
        if formal:
            from utilization_window import read_threshold
            record["min_stable_utilization_pct"]=read_threshold(run)
            if retry_cause:
                record["retry_cause"]=retry_cause
        if formal_physical_cards==4:
            record["formal_physical_cards"]=4
        atomic(path, record)
        try:
            proc = subprocess.run(args, capture_output=True, text=True, timeout=180)
        except (subprocess.TimeoutExpired, OSError) as exc:
            record.update(phase="uncertain", error=str(exc))
            atomic(path, record)
            return reconcile(path, record)
        ids = set(re.findall(r"\bjob-\d+-[a-z0-9-]+", proc.stdout + "\n" + proc.stderr))
        record.update(returncode=proc.returncode, stdout=proc.stdout, stderr=proc.stderr)
        if len(ids) == 1 and proc.returncode == 0:
            record.update(job=ids.pop(), phase="confirmed")
            atomic(path, record)
            return path
        record["phase"] = "uncertain"
        atomic(path, record)
        return reconcile(path, record)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, default=ROOT / "runs/rover_read_rsi_20261202")
    p.add_argument("--round", type=int, choices=(1, 2), required=True)
    p.add_argument("--retry-from")
    p.add_argument("--formal-physical-cards",type=int,choices=(4,8),default=None)
    p.add_argument("--settings", type=json.loads, default={})
    a = p.parse_args()
    result = submit(a.run, a.round, retry_from=a.retry_from, settings=a.settings,formal_physical_cards=a.formal_physical_cards)
    print(result, flush=True)
    print(result.read_text(), flush=True)
