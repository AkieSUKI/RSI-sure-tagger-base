"""Supervise one real worker on its allocated DCU and retain hardware utilization samples."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'pipeline'))
from qwen3_dev_gpu_monitor import get_mapping, measure, phase
from utilization_window import RunThreshold, UtilizationWindow

def now():
    return datetime.now(timezone.utc).isoformat()

class ReadCompletion:
    """Only count outputs atomically replaced by this specific worker's staged command."""
    def __init__(self, command):
        paths = []
        if "--input" in command:
            for value in command[command.index("--input")+1:]:
                if value.startswith("--"):
                    break
                paths.append(Path(value).with_suffix(".read.jsonl"))
        self.original = {p: self.signature(p) for p in paths}

    @staticmethod
    def signature(path):
        try:
            stat = path.stat()
            return (stat.st_ino, stat.st_mtime_ns, stat.st_size)
        except FileNotFoundError:
            return None

    def finished(self):
        return bool(self.original) and all(
            (now := self.signature(p)) is not None and now[2] > 0 and now != before
            for p,before in self.original.items()
        )


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path,required=True)
    p.add_argument('command', nargs=argparse.REMAINDER)
    args=p.parse_args()
    cmd=args.command
    if cmd[:1]==['--']:
        cmd=cmd[1:]
    completion = None
    if any(Path(arg).name == "read_score.py" for arg in cmd):
        from read_publish import skip_published_read, stage_gpu_command
        cmd = stage_gpu_command(cmd, args.out)
        if skip_published_read(args.out):
            return
        completion = ReadCompletion(cmd)
    if not cmd:
        p.error('expected a worker command')
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    policy=RunThreshold(out)
    policy.poll(now())
    state=out/'phase.json'
    mapping,source=get_mapping(1)
    if not all(mapping):
        raise RuntimeError(f'unable to identify allocated DCU: {source}')
    smi=[x for x in (shutil.which('hy-smi'),'/opt/hyhal/bin/hy-smi',shutil.which('rocm-smi')) if x and os.access(x,os.X_OK)]
    env=dict(os.environ,RSI_PHASE_FILE=str(state),PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1')
    started=time.monotonic()
    proc=subprocess.Popen(cmd,env=env,start_new_session=True)
    window=UtilizationWindow()
    teardown_at=None
    count=0
    total=0.
    missing=0
    below_threshold=0
    below_50=0
    stop_reason=None
    exit_code=None
    # Do not reset the rolling guard on train/decode or per-batch transitions.
    first_active=None
    last_phase=None
    last_change=started
    try:
        with (out/'samples.jsonl').open('x',buffering=1) as log:
            while proc.poll() is None:
                tick=time.monotonic()
                threshold=policy.poll(now())
                values,errors=measure(mapping,smi)
                v=values[0]['util_pct']
                phase_now=phase(state)
                if completion is not None and (teardown_at is not None or completion.finished()):
                    if teardown_at is None:
                        teardown_at = tick
                    phase_now = "read_teardown"
                if phase_now!=last_phase:
                    last_phase,last_change=phase_now,tick
                if first_active is None and phase_now in {'train','decode','read','sonar'}:
                    first_active=tick
                stable=first_active is not None and tick-first_active>=20 and teardown_at is None
                row=dict(utc=now(),elapsed_s=tick-started,stable=stable,phase=phase_now,
                         min_stable_utilization_pct=threshold,mapping=source,host=socket.gethostname(),**values[0])
                if errors:
                    row['errors']=errors
                if stable:
                    count+=1
                    total+=0 if v is None else v
                    missing+=v is None
                    fields, stop_reason = window.observe(tick,v,threshold)
                    mean=fields.get('rolling_120s_mean')
                    if mean is not None:
                        below_threshold+=mean<threshold
                        below_50+=mean<50
                    row.update(fields)
                    if stop_reason:
                        row["guard_error"] = stop_reason
                if teardown_at is not None:
                    row["read_outputs_complete"] = True
                    if tick-teardown_at > 60:
                        stop_reason = "READ worker did not exit within 60s of publishing all outputs"
                elif first_active is None and tick-started>360:
                    stop_reason='worker failed to enter compute phase within six minutes'
                log.write(json.dumps(row)+'\n')
                if stop_reason:
                    break
                try:
                    proc.wait(timeout=max(.1,5-time.monotonic()+tick))
                except subprocess.TimeoutExpired:
                    pass
    except Exception as exc:
        stop_reason=str(exc)
        raise
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid,signal.SIGTERM)
            try:
                proc.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL)
        exit_code=proc.wait()
        summary=dict(started_utc=datetime.fromtimestamp(time.time()-(time.monotonic()-started),timezone.utc).isoformat(),
                     finished_utc=now(),seconds=time.monotonic()-started,host=socket.gethostname(),pci=mapping[0],stable_samples=count,
                     missing=missing,stable_mean=total/(count-missing) if count>missing else None,
                     stop_reason=stop_reason,worker_returncode=exit_code,window_s=120,warmup_after_first_compute_s=20,
                     read_teardown_seconds=None if teardown_at is None else time.monotonic()-teardown_at,
                     min_stable_utilization_pct=policy.current,threshold_history=policy.history,
                     windows_below_threshold=below_threshold,windows_below_50=below_50)
        (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
        print(json.dumps(summary),flush=True)
    sys.exit(75 if stop_reason else exit_code)

if __name__=='__main__':
    main()
