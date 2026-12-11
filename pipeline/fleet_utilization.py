"""Sample the allocated HIP devices and admit extra decode work on persistently low cards."""
import argparse
from collections import deque
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import time

from fleet_queue import _atomic
from qwen3_dev_gpu_monitor import get_mapping, measure, pci_id
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'experiments/rover_read_rsi'))
from utilization_window import UtilizationWindow


INTERVAL = 5.
WINDOW = 120.
THRESHOLD = 50.
WARMUP = 20.

def read(path, default):
    try:
        return json.loads(path.read_bytes())
    except (ValueError, OSError):
        return default


def eligible_partner(queue, gpu, active):
    """A low, fresh window of the *current* singleton, with room for another same-size model."""
    if len(active) != 1 or not re.fullmatch(r'[a-zA-Z0-9_.-]{1,200}', gpu):
        return None
    expert, sep, _ = active[0].partition('-decode-')
    if not (expert and sep):
        return None
    state = read(queue/'utilization'/'latest'/(gpu+'.json'), {})
    # The workers and queue share a filesystem; compare the file mtime on its clock.
    p = queue/'utilization'/'latest'/(gpu+'.json')
    try:
        age = time.time()-p.stat().st_mtime
    except OSError:
        return None
    if (not -2 <= age <= 20 or state.get('active_jobs') != list(active)
            or state.get('status') != 'below_target'
            or not 0 < (state.get('peak_window_vram_pct') or 100) <= 35
            or not state.get('host_memory_headroom')):
        return None
    return expert


def memory_headroom():
    """Check the pod limit (not the host's RAM) before starting a second model."""
    root = Path('/sys/fs/cgroup')
    for limit, used in ((root/'memory.max', root/'memory.current'),
                        (root/'memory/memory.limit_in_bytes', root/'memory/memory.usage_in_bytes')):
        try:
            cap, now = int(limit.read_text().strip()), int(used.read_text().strip())
            if cap >= 1 << 60:  # unbounded node; cannot attribute memory to this pod
                continue
            return cap-now >= max(15*2**30, .40*cap)
        except (ValueError, OSError):
            pass
    return False


def vram(mapping, binaries):
    values = {}
    for bus in filter(None, mapping):
        root = Path('/sys/bus/pci/devices') / bus
        try:
            used = int((root/'mem_info_vram_used').read_text())
            total = int((root/'mem_info_vram_total').read_text())
            if 0 <= used <= total and total:
                values[bus] = 100 * used / total
        except (ValueError,OSError):
            pass
    if len(values) == len(mapping):
        return values
    for exe in binaries:
        try:
            raw = subprocess.check_output([exe,'--showbus','--showmeminfo','vram','--json'],
                                          text=True, stderr=subprocess.DEVNULL, timeout=4)
            items = json.loads(raw[raw.index('{'):raw.rindex('}')+1])
            for card in items.values():
                if not isinstance(card, dict):
                    continue
                fields = {k.lower(): v for k,v in card.items()}
                bus = pci_id(fields.get('pci bus'))
                if bus not in mapping or bus in values:
                    continue
                for unit in ('b','mib'):
                    total = float(fields.get(f'vram total memory ({unit})') or 0)
                    used = float(fields.get(f'vram total used memory ({unit})', -1))
                    if 0 <= used <= total and total:
                        values[bus] = 100 * used / total
                        break
            if len(values) == len(mapping):
                break
        except (OSError, ValueError, subprocess.SubprocessError):
            continue
    return values


class CardWindow:
    def __init__(self):
        self.jobs = None
        self.maxima = deque()
        self.low_since = None
        self.first_compute = None
        self.window = None

    def update(self, tick, jobs, utilization, memory):
        if jobs != self.jobs:
            self.jobs, self.first_compute, self.low_since = list(jobs), None, None
            self.maxima.clear()
            self.window = UtilizationWindow(WINDOW, INTERVAL)
        if jobs and self.first_compute is None and utilization is not None and utilization > 0:
            self.first_compute = tick
        fields = {}
        self.maxima.append((tick, memory))
        while self.maxima and self.maxima[0][0] < tick-WINDOW:
            self.maxima.popleft()
        peak = None if any(v is None for _,v in self.maxima) else max(v for _,v in self.maxima)
        if not jobs:
            status = 'idle'
        elif self.first_compute is None or tick-self.first_compute < WARMUP:
            status = 'startup' if utilization is not None else 'counter_missing'
        else:
            fields, error = self.window.observe(tick, utilization, THRESHOLD)
            rolling = fields.get('rolling_120s_mean')
            if error and rolling is None:
                status = 'incomplete'
            elif rolling is None:
                status = 'building_window'
            else:
                status = 'below_target' if rolling < THRESHOLD else 'at_target'
        if status == 'below_target' and self.low_since is None:
            self.low_since = tick
        elif status != 'below_target':
            self.low_since = None
        return dict(**fields, active_jobs=list(jobs), status=status, peak_window_vram_pct=peak,
                    consecutive_low_sec=tick-self.low_since if self.low_since is not None else 0.)


def monitor(queue, cards, prefix):
    if cards < 1 or not re.fullmatch(r'[a-zA-Z0-9_.-]{1,195}', prefix):
        raise ValueError('invalid card allocation')
    root = queue/'utilization'
    for folder in ('latest','samples'):
        (root/folder).mkdir(parents=True, exist_ok=True)
    mapping, method = get_mapping(cards)
    smi = list(dict.fromkeys(p for p in (shutil.which('hy-smi'),'/opt/hyhal/bin/hy-smi',shutil.which('rocm-smi'))
                             if p and os.access(p,os.X_OK)))
    windows = [CardWindow() for _ in mapping]
    host = socket.gethostname()
    with (root/'samples'/(prefix+'.jsonl')).open('a',buffering=1) as stream:
        while not (queue/'shutdown.flag').exists():
            tick = time.monotonic()
            sensors, errors = measure(mapping, smi)
            capacities = vram(mapping, smi)
            enough = memory_headroom()
            for i,(sensor,window) in enumerate(zip(sensors,windows)):
                key = prefix+str(i)
                active = read(root/'claims'/(key+'.json'), [])
                memory = capacities.get(sensor['pci'])
                state = window.update(tick,active,sensor['util_pct'],memory)
                row = dict(timestamp=time.time(),host=host,gpu_key=key,device=i,method=method,**sensor,
                           **state,vram_pct=memory,host_memory_headroom=enough)
                if errors:
                    row['sensor_errors'] = errors
                stream.write(json.dumps(row,allow_nan=False)+'\n')
                _atomic(root/'latest'/(key+'.json'),row)
            time.sleep(max(.01,INTERVAL-(time.monotonic()-tick)))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--queue', required=True, type=Path)
    p.add_argument('--cards', required=True, type=int)
    p.add_argument('--prefix', required=True)
    args=p.parse_args()
    monitor(args.queue,args.cards,args.prefix)
