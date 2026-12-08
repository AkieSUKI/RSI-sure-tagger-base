"""Observe VC by exact ID, including the submission date. Supervise existing expert jobs."""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

from rsi_rounds import EXPERTS

ACTIVE = {"waiting", "pending", "running", "creating", "scheduling", "starting", "restarting", "completing"}
FINISHED = {"completed", "succeeded", "failed", "terminated", "aborted", "error", "evicted", "preempted"}
CANCELED = {"canceled", "cancelled", "deleted"}
POLL = 40
MISSING_LIMIT = 5


class QueueUnavailable(RuntimeError):
    """No valid VC table was available. No action may be inferred from this result."""


def read(path):
    return json.loads(Path(path).read_text())


def _snapshot(receipts):
    metadata = [read(p) for p in receipts]
    if not metadata:
        return {}
    if any(not record.get("job") for record in metadata):
        raise RuntimeError("submission has no confirmed job ID; reconcile it before retrying")
    ids = {r["job"] for r in metadata}
    dates = [datetime.fromisoformat(r["utc"].replace("Z", "+00:00")) for r in metadata]
    if any(d.tzinfo is None for d in dates):
        raise ValueError("submission timestamp must include its timezone")
    age = (datetime.now(timezone.utc) - min(dates)).days
    days = max(7, age + 2)
    command = ["vc", "list", "-p", "pdgpu-k100", "--show-all", "--days", str(days)]
    try:
        proc = subprocess.run(command, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise QueueUnavailable(str(exc)) from exc
    if proc.returncode or proc.stderr.strip():
        raise QueueUnavailable(f"vc list failed ({proc.returncode}): {proc.stderr[-500:]}")
    table = {}
    header = None
    for line in proc.stdout.splitlines():
        if not line.strip() or set(line.strip()) <= {"-", "+"}:
            continue
        fields = [v.strip() for v in line.split("|")]
        if header is None:
            columns = [v.casefold() for v in fields]
            if not {"name", "status", "reason"} <= set(columns):
                raise QueueUnavailable(f"invalid VC table header: {line[:200]}")
            header = {k: columns.index(k) for k in ("name", "status", "reason")}
            continue
        if len(fields) <= max(header.values()) or not fields[header["name"]].startswith("job-"):
            raise QueueUnavailable(f"incomplete VC table row: {line[:200]}")
        job = fields[header["name"]]
        if job in ids:
            value = fields[header["status"]].casefold()
            if not value or job in table:
                raise QueueUnavailable(f"ambiguous status for {job}")
            table[job] = (value, fields[header["reason"]])
    if header is None:
        raise QueueUnavailable("vc list returned no job table")
    return table


def lookup_receipts(receipts):
    """Return lowercase states present in a valid listing. Missing IDs are absent."""
    return {job: value[0] for job, value in _snapshot(receipts).items()}


def _guard_ok(complete, summary):
    if not complete.exists() or not summary.exists():
        return False
    info = read(summary)
    return info.get("worker_returncode") == 0 and info.get("stop_reason", "missing field") is None


def _system_interruption(state, reason):
    normalized = re.sub(r"[^a-z0-9]", "", reason.casefold())
    # A bare Terminated may be a user kill. Only an explicit scheduler reason permits replay.
    return state not in CANCELED and (
        state in {"evicted", "preempted"}
        or normalized
        in {
            "preempted",
            "podpreempted",
            "jobpreempted",
            "evicted",
            "podevicted",
            "nodepreemption",
            "nodelost",
            "nodenotready",
            "nodeshutdown",
            "nodeshutdownbycloudprovider",
            "k8ssubmiterror",
            "nodefailure",
            "nodelostcontact",
        }
        or reason.strip() in {"系统抢占", "节点故障"}
    )


def _system_retry(run, iteration, expert, receipt, attempts):
    if len(attempts) >= 3:
        raise RuntimeError(f"{expert}: reached retry budget after system interruption")
    args = [
        sys.executable,
        str(Path(__file__).with_name("vc_stage.py")),
        "expert",
        "--run",
        str(run),
        "--round",
        str(iteration),
        "--expert",
        expert,
    ]
    original = read(receipt)["argv"]
    command = original[original.index("--cmd") + 1]
    # Carry forward tuned settings, so an adapter partially written before preemption
    # keeps its training contract. The trusted scheduler wrapper used shlex.join.
    override_flags = {
        "RSI_TRAIN_BATCH": "--batch",
        "RSI_DECODE_BATCH": "--decode-batch",
        "RSI_DECODE_READERS": "--decode-workers",
        "RSI_DECODE_PREFETCH": "--prefetch",
    }
    options = {}
    for token in shlex.split(command):
        key, _, value = token.partition("=")
        if key in override_flags and value.isdigit():
            options[override_flags[key]] = value
    trained = Path(run) / f"round{iteration}" / "experts" / expert / "training.json"
    if trained.exists():
        options["--batch"] = str(read(trained)["binding"]["train_batch"])
    for flag, value in options.items():
        args.extend([flag, value])
    # The controller holds the run lock. O_EXCL also prevents ambiguous replay across restarts.
    marker = receipt.parent / "system_retry_intent.json"
    try:
        with marker.open("x") as f:
            json.dump({"job": read(receipt)["job"], "command": args}, f)
    except FileExistsError as exc:
        raise RuntimeError(
            f"{expert}: prior retry submission outcome needs reconciliation: {marker}"
        ) from exc
    subprocess.run(args, check=True)


def wait_experts(run, iteration, *, status=None):
    """Wait for the latest submission for each expert and its matching guard receipt."""
    run = Path(run)
    directory = run / f"round{iteration}" / "experts"
    misses, terminal_ticks = Counter(), Counter()
    failures = 0
    while True:
        attempts, pending = {}, {}
        for expert in EXPERTS:
            attempts[expert] = sorted(
                (run / "queue").glob(f"expert-r{iteration}-{expert}-*/submission.json"),
                key=lambda p: (read(p)["utc"], p.name),
            )
            if not attempts[expert]:
                raise RuntimeError(f"no submission receipt for {expert} in round {iteration}")
            receipt = attempts[expert][-1]
            info = read(receipt)
            if info.get("expert") != expert or info.get("round") != iteration or not info.get("job"):
                raise RuntimeError(f"invalid submission receipt: {receipt}")
            complete = directory / expert / "complete.json"
            summary = receipt.parent / "gpu" / "summary.json"
            try:
                if _guard_ok(complete, summary):
                    continue
            except (OSError, json.JSONDecodeError):
                # The guard writes its summary as the worker exits; allow a short flush.
                pass
            pending[expert] = (receipt, info["job"], complete, summary)
        if not pending:
            return
        # Include older attempts to detect a still-active duplicate before any automatic retry.
        try:
            table = _snapshot([p for e in pending for p in attempts[e]])
        except QueueUnavailable as exc:
            failures += 1
            if status:
                status("expert_queue_unavailable", round=iteration, error=str(exc), failures=failures)
            time.sleep(min(90, 5 * (2 ** min(failures, 5))))
            continue
        failures = 0
        display = {}
        for expert, (receipt, job, complete, summary) in pending.items():
            state, reason = table.get(job, ("missing", ""))
            display[expert] = [job, state, reason]
            if state in CANCELED:
                raise RuntimeError(f"{expert}: job {job} was {state}; submission retained")
            if state in ACTIVE:
                misses[job] = terminal_ticks[job] = 0
                continue
            if state not in FINISHED:
                misses[job] += 1
                if misses[job] >= MISSING_LIMIT:
                    raise RuntimeError(
                        f"{expert}: {job} {state} in {MISSING_LIMIT} valid VC listings; reconcile original ID"
                    )
                continue
            misses[job] = 0
            terminal_ticks[job] += 1
            if terminal_ticks[job] < 3:
                continue
            if _guard_ok(complete, summary):
                continue
            if complete.exists():
                # Re-running an already-complete worker would generate a false guard receipt.
                raise RuntimeError(
                    f"{expert}: completion exists without successful hardware guard: {summary}"
                )
            earlier = [read(p)["job"] for p in attempts[expert][:-1]]
            if any(table.get(j, ("missing", ""))[0] not in FINISHED | CANCELED for j in earlier):
                raise RuntimeError(f"{expert}: prior submission has no confirmed terminal status")
            if _system_interruption(state, reason):
                _system_retry(run, iteration, expert, receipt, attempts[expert])
                continue
            if summary.exists():
                from recover_expert import retry

                if retry(run, iteration, expert):
                    continue
            raise RuntimeError(f"{expert}: {job} ended {state} ({reason}); see {receipt.parent}")
        if status:
            status("expert_jobs", round=iteration, jobs=display)
        time.sleep(POLL)
