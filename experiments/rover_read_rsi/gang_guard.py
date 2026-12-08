"""Record every allocated physical GPU and propagate a single-card failure to both nodes."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
import os
import select
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]/"pipeline"))
from qwen3_dev_gpu_monitor import get_mapping, measure, pci_id, phase
from utilization_window import RunThreshold, UtilizationWindow
from expert_boundary import latest_launch, TRAIN_ORDER

INTERVAL = 5
WARMUP = 20
MAX_LOAD_SECONDS = 360
# Hojo loads a 12 GiB checkpoint per node before the first GPU operation.
LARGE_MODEL_LOAD_SECONDS = {"hojo_asr_v1": 900}
WINDOW = 120
ACTIVE_PHASES = {"train", "decode", "read", "sonar", "validation", "refresh"}
CARDS = 4


def utc():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, obj):
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2)+"\n")
    os.replace(tmp,path)


def notify_abort(root, rank, reason):
    """The first node to notice a failure owns the immutable shared abort reason."""
    tmp = root/f".abort.node{rank}.{os.getpid()}.tmp"
    tmp.write_text(json.dumps(dict(node_rank=rank, utc=utc(), reason=reason)))
    try:
        os.link(tmp,root/"abort.json")
    except FileExistsError:
        pass
    finally:
        tmp.unlink(missing_ok=True)


class Card:
    def __init__(self, node, local, pci):
        self.node, self.local, self.pci = node, local, pci
        self.active_at = None
        self.launch = None
        self.window = UtilizationWindow(seconds=WINDOW, interval=INTERVAL)
        self.samples = self.stable_samples = self.missing = self.windows = 0
        self.stable_sum = 0.
        self.min_mean = None
        self.below = 0
        self.below_50 = 0
        self.threshold = 50.

    def start_launch(self, launch):
        if self.launch == launch:
            return
        self.launch = launch
        self.active_at = None
        self.window = UtilizationWindow(seconds=WINDOW, interval=INTERVAL)

    def update(self, tick, stage, measurement, threshold=50.):
        self.threshold = threshold
        if measurement.get("pci") != self.pci:
            raise ValueError(f"Hardware address changed for node {self.node} local rank {self.local}")
        value = measurement.get("util_pct")
        if value is not None and (not math.isfinite(value) or not 0 <= value <= 100):
            value = None
        self.samples += 1
        if self.active_at is None and stage in ACTIVE_PHASES:
            self.active_at = tick
        stable = self.active_at is not None and tick - self.active_at >= WARMUP
        row = dict(node_rank=self.node,local_rank=self.local,global_rank=self.node*CARDS+self.local,
                   phase=stage,stable=stable,pci=self.pci,source=measurement.get("source"),util_pct=value,
                   min_stable_utilization_pct=threshold)
        if self.launch is not None:
            age = tick-self.launch.monotonic_s
            row.update(expert=self.launch.expert, expert_index=self.launch.index,
                       expert_launch_id=self.launch.launch_id, expert_elapsed_s=age)

        row["monitor_phase"] = ("stable" if stable else "warmup" if self.active_at is not None
                                else "expert_load" if self.launch is not None else "startup")
        if self.launch is not None and self.active_at is None:
            limit = LARGE_MODEL_LOAD_SECONDS.get(self.launch.expert, MAX_LOAD_SECONDS)
            row["model_load_limit_s"] = limit
            if age > limit:
                detail = "six minutes" if limit == MAX_LOAD_SECONDS else f"{limit} seconds"
                return row, f"expert did not enter compute within {detail} of launch"
        if not stable:
            return row, None
        self.stable_samples += 1
        self.missing += value is None
        self.stable_sum += value or 0.
        fields, error = self.window.observe(tick, value,threshold)
        row.update(fields)
        if fields:
            self.windows += 1
        mean = fields.get("rolling_120s_mean")
        if mean is not None:
            self.min_mean = mean if self.min_mean is None else min(self.min_mean,mean)
            self.below_50 += mean < 50
            self.below += mean < threshold
        return row, error

    def summary(self):
        measured=self.stable_samples-self.missing
        if self.below:
            evidence="below_50" if self.threshold==50 else "below_threshold"
        elif self.missing:
            evidence="incomplete_counters"
        elif not self.windows or self.min_mean is None:
            evidence="no_full_120s_window"
        else:
            evidence="observed"
        return dict(local_rank=self.local,global_rank=self.node*CARDS+self.local,pci=self.pci,
                    samples=self.samples,stable_samples=self.stable_samples,missing=self.missing,
                    stable_mean_pct=self.stable_sum/measured if measured else None,
                    full_window_count=self.windows,min_120s_mean_pct=self.min_mean,
                    windows_below_threshold=self.below,windows_below_50=self.below_50,
                    min_stable_utilization_pct=self.threshold,evidence=evidence)


def descendants(root_pid):
    """Torch elastic rank processes can have their own session and process group."""
    todo = [root_pid]
    tree = {}
    while todo:
        pid = todo.pop()
        if pid in tree:
            continue
        try:
            handle = os.pidfd_open(pid)
        except ProcessLookupError:
            continue
        tree[pid] = handle
        try:
            for thread in (Path("/proc")/str(pid)/"task").iterdir():
                try:
                    todo.extend(map(int,(thread/"children").read_text().split()))
                except FileNotFoundError:
                    continue
        except FileNotFoundError:
            continue
    return tree


def stop_group(proc):
    if proc is None:
        return None
    if proc.poll() is not None:
        return proc.returncode
    tree = descendants(proc.pid)
    try:
        try:
            os.killpg(proc.pid,signal.SIGTERM)
        except ProcessLookupError:
            pass
        waiting = select.poll()
        for handle in tree.values():
            try:
                signal.pidfd_send_signal(handle,signal.SIGTERM)
                waiting.register(handle,select.POLLIN)
            except ProcessLookupError:
                pass
        active = set(tree.values())
        deadline = time.monotonic() + 8
        while active and time.monotonic() < deadline:
            ready = waiting.poll(max(1, int((deadline-time.monotonic())*1000)))
            for handle,_ in ready:
                active.discard(handle)
                waiting.unregister(handle)
        for handle in active:
            try:
                signal.pidfd_send_signal(handle,signal.SIGKILL)
            except ProcessLookupError:
                pass
    finally:
        for handle in tree.values():
            os.close(handle)
    return proc.wait(timeout=9)


def supervise(root,node,command,*,mapping_fn=get_mapping,measure_fn=measure,allocated=CARDS):
    if not 1<=allocated<=CARDS or (allocated!=CARDS and node!=0):
        raise ValueError("partial-node evidence must fit on node zero")
    policy=RunThreshold(root)
    root.mkdir(parents=True,exist_ok=True)
    folder=root/f"node{node}"
    folder.mkdir(exist_ok=False)
    phases=folder/"phases"
    phases.mkdir()
    started_utc=utc()
    host=socket.gethostname()
    start=time.monotonic()
    abort=root/"abort.json"
    proc=None
    reason=None
    mapping_source=None
    cards=[]
    launch=None
    signals=[]
    originals={}
    for sig in (signal.SIGTERM,signal.SIGINT):
        originals[sig]=signal.signal(sig,lambda n,_:signals.append(n))
    try:
        policy.poll(utc())
        mapping,mapping_source=mapping_fn(allocated)
        if len(mapping)!=allocated or not all(pci_id(str(p)) for p in mapping) or len(set(mapping))!=allocated:
            raise RuntimeError(f"could not map all allocated physical GPUs: {mapping_source}")
        cards=[Card(node,r,pci) for r,pci in enumerate(mapping)]
        smi=[x for x in (shutil.which("hy-smi"),"/opt/hyhal/bin/hy-smi",shutil.which("rocm-smi"))
             if x and os.access(x,os.X_OK)]
        if not abort.exists():
            env=dict(os.environ,RSI_GANG_PHASE_DIR=str(phases.absolute()),PYTHONUNBUFFERED="1")
            proc=subprocess.Popen(command,env=env,start_new_session=True)
        with (folder/"samples.jsonl").open("x",buffering=1) as stream:
            while True:
                tick=time.monotonic()
                if signals:
                    raise RuntimeError(f"received signal {signals[0]}")
                if abort.exists():
                    problem=json.loads(abort.read_text())
                    raise RuntimeError(f"shared abort from node {problem['node_rank']}: {problem['reason']}")
                if proc.poll() is not None:
                    if proc.returncode:
                        raise RuntimeError(f"node worker exited {proc.returncode}")
                    break
                threshold=policy.poll(utc())
                measurements, errors=measure_fn(mapping,smi)
                if len(measurements)!=len(cards):
                    raise RuntimeError("hardware counters do not cover four GPUs")
                next_launch=latest_launch(phases, TRAIN_ORDER, launch, start, tick)
                if next_launch != launch:
                    launch = next_launch
                    for card in cards:
                        card.start_launch(launch)
                current_phases = launch.directory(phases) if launch is not None else phases
                failures=[]
                for card,measurement in zip(cards,measurements):
                    stage=phase(current_phases/f"rank{card.local}.json")
                    row,error=card.update(tick,stage,measurement,threshold)
                    row.update(utc=utc(),host=host,mapping=mapping_source,elapsed_s=tick-start)
                    if errors:
                        row["errors"]=errors
                    if error:
                        row["guard_error"]=error
                    stream.write(json.dumps(row,allow_nan=False)+"\n")
                    if launch is None and card.active_at is None and tick-start>MAX_LOAD_SECONDS:
                        error="did not enter a compute phase within six minutes"
                    if error:
                        failures.append(f"rank {row['global_rank']} {card.pci}: {error}")
                if failures:
                    raise RuntimeError(", ".join(failures))
                try:
                    proc.wait(timeout=max(.1,INTERVAL-time.monotonic()+tick))
                except subprocess.TimeoutExpired:
                    pass
    except Exception as e:
        reason=str(e)
        notify_abort(root,node,reason)
    finally:
        code=stop_group(proc)
        for sig,handler in originals.items():
            signal.signal(sig,handler)
        summary=dict(node_rank=node,host=host,started_utc=started_utc,finished_utc=utc(),
                     seconds=time.monotonic()-start,mapping=mapping_source,worker_returncode=code,
                     stop_reason=reason,cards=[c.summary() for c in cards],interval_s=INTERVAL,
                     window_s=WINDOW,warmup_after_first_compute_s=WARMUP,
                     min_stable_utilization_pct=policy.current,threshold_history=policy.history)
        write_json(folder/"summary.json",summary)
    return 75 if reason is not None else code


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--node-rank",type=int,choices=(0,1),required=True)
    p.add_argument("command",nargs=argparse.REMAINDER)
    a=p.parse_args()
    command=a.command[1:] if a.command[:1]==["--"] else a.command
    if not command:
        p.error("expected a node worker command")
    sys.exit(supervise(a.out,a.node_rank,command))


if __name__=="__main__":
    main()
