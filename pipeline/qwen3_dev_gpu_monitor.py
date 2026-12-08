#!/usr/bin/env python3
"""Record physical GPU busy counters against local per-worker phases in a ROCm pod."""
import argparse
import ctypes
import ctypes.util
import datetime as dt
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import threading
import time


PCI = re.compile(r'(?:([0-9a-f]{4,8}):)?([0-9a-f]{2}:[0-9a-f]{2}\.[0-7])', re.I)


def pci_id(text):
    m = PCI.fullmatch(str(text).strip())
    return f'{int(m[1] or "0",16):04x}:{m[2].lower()}' if m else None


def hip_pci(cards):
    # Use HIP's own enumeration, honoring ROCR_VISIBLE_DEVICES and allocation masks.
    for library in (ctypes.util.find_library('amdhip64'), 'libamdhip64.so', 'libamdhip64.so.6',
                    'libamdhip64.so.5', '/opt/dtk/lib/libamdhip64.so'):
        if not library:
            continue
        try:
            hip = ctypes.CDLL(library)
            count = ctypes.c_int()
            if hip.hipGetDeviceCount(ctypes.byref(count)) != 0 or count.value != cards:
                continue
            mapping = []
            for device in range(cards):
                buf = ctypes.create_string_buffer(32)
                if hip.hipDeviceGetPCIBusId(buf, len(buf), device) != 0:
                    break
                mapping.append(pci_id(buf.value.decode()))
            if len(set(mapping)) == len(mapping) == cards and None not in mapping:
                return mapping
        except (OSError, AttributeError, ValueError):
            continue
    return None


def get_mapping(cards, drm=Path('/sys/class/drm'), dev=Path('/dev/dri'),
                nodes=Path('/sys/class/kfd/kfd/topology/nodes')):
    mapping = hip_pci(cards)
    if mapping is not None:
        return mapping, 'hipDeviceGetPCIBusId'
    # For the fallback accept only a full, unmasked, unambiguous node allocation.
    if any(os.environ.get(k) not in (None, '', ','.join(map(str,range(cards)))) for k in
           ('ROCR_VISIBLE_DEVICES', 'HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES', 'GPU_DEVICE_ORDINAL')):
        return [None] * cards, 'unavailable: masked allocation, HIP PCI lookup failed'
    try:
        kfd = []
        for node in sorted(nodes.iterdir(), key=lambda p: int(p.name)):
            if not int((node / 'gpu_id').read_text()):
                continue
            props = dict(line.split() for line in (node / 'properties').read_text().splitlines())
            render = 'renderD' + props['drm_render_minor']
            loc = int(props['location_id'])
            pci = f'{int(props["domain"]):04x}:{loc>>8:02x}:{(loc>>3)&31:02x}.{loc&7}'
            if pci_id((drm / render / 'device').resolve().name) != pci or not (dev / render).exists():
                raise ValueError('render node not allocated or PCI mismatch')
            kfd.append(pci)
        # Ascending KFD agent and PCI orders must agree before using local indices.
        if len(set(kfd)) == len(kfd) == cards and kfd == sorted(kfd):
            return kfd, 'kfd_topology_order_verified_with_render_nodes_and_pci'
    except (OSError, KeyError, ValueError):
        pass
    return [None] * cards, 'unavailable: ambiguous KFD/DRM topology'


def percent(raw):
    try:
        value = float(str(raw).strip().removesuffix('%').strip())
    except (TypeError, ValueError):
        return None
    return value if 0 <= value <= 100 else None


def smi_reading(binary):
    proc = subprocess.run([binary, '--showuse', '--showbus', '--json'], capture_output=True,
                          text=True, timeout=4, check=True)
    raw = proc.stdout
    data = json.loads(raw[raw.index('{'):raw.rindex('}') + 1])
    rows = {}
    for card in data.values():
        if not isinstance(card, dict):
            continue
        bus = pci_id(card.get('PCI Bus'))
        for key, value in card.items():
            if bus and re.fullmatch(r'(?:GPU|DCU|HCU) (?:use|utilization)\s*\(%\)', key, re.I):
                if bus in rows:
                    raise ValueError('duplicate SMI PCI address')
                rows[bus] = percent(value)
    return rows


def measure(mapping, smi, busroot=Path('/sys/bus/pci/devices')):
    result = []
    for pci in mapping:
        value = None
        if pci:
            try:
                value = percent((busroot / pci / 'gpu_busy_percent').read_text())
            except OSError:
                pass
        result.append({'pci':pci, 'util_pct':value, 'source':'sysfs' if value is not None else None})
    errors = []
    for binary in smi:
        if all(row['util_pct'] is not None or not row['pci'] for row in result):
            break
        try:
            values = smi_reading(binary)
            for row in result:
                if row['util_pct'] is None and values.get(row['pci']) is not None:
                    row.update(util_pct=values[row['pci']], source=Path(binary).name)
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            errors.append(str(exc))
    return result, errors


def phase(state):
    try:
        text = state.read_text().strip()
        obj = json.loads(text) if text.startswith(('{','"')) else text
        value = obj.get('phase') if isinstance(obj, dict) else obj
        return value.lower() if isinstance(value, str) and value else 'unknown'
    except FileNotFoundError:
        return 'startup'
    except (OSError, ValueError):
        return 'unknown'


def write_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, allow_nan=False) + '\n')
    tmp.replace(path)


def stats(rows, limit):
    vals = [x for x in rows if x is not None]
    mean = sum(vals) / len(vals) if vals else None
    status = ('no_samples' if not rows else 'incomplete' if len(vals) != len(rows)
              else 'below_target' if mean < limit else 'at_target')
    return {'samples':len(rows), 'measured':len(vals), 'missing':len(rows)-len(vals),
            'mean_util_pct':mean, 'below_target_samples':sum(v < limit for v in vals), 'status':status}


def run(args):
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    stopped = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stopped.set())
    mapping, method = get_mapping(args.cards)
    vendors = [shutil.which('hy-smi'), '/opt/hyhal/bin/hy-smi', shutil.which('rocm-smi')]
    vendors = list(dict.fromkeys(p for p in vendors if p and os.access(p, os.X_OK)))
    phases = [args.state_dir / f'card{card}.json' for card in range(args.cards)]
    decode = [[] for _ in phases]
    window = [[] for _ in phases]
    full_low = [0] * args.cards
    full_unknown = [0] * args.cards
    host = socket.gethostname()
    start = begin = time.monotonic()
    sequence = 0
    min_window_decode = max(1, math.ceil(args.window / args.interval - 1e-9))
    def report(stream, now, partial):
        for card, rows in enumerate(window):
            if not rows:
                continue
            ds = stats([v for p,v in rows if p == 'decode'],args.min_util)
            is_full_decode = not partial and len(rows) >= min_window_decode and all(p=='decode' for p,_ in rows)
            if is_full_decode and ds['status']=='below_target':
                full_low[card] += 1
            if is_full_decode and ds['status']=='incomplete':
                full_unknown[card] += 1
            row = {'card':card, 'pci':mapping[card], 'start_elapsed_s':begin-start, 'end_elapsed_s':now-start,
                   'partial_window':partial, 'entire_window_decoding':is_full_decode,
                   'all':stats([v for _,v in rows],args.min_util), 'decode':ds}
            stream.write(json.dumps(row) + '\n')
            rows.clear()
        totals = []
        for card, values in enumerate(decode):
            totals.append(dict(card=card, pci=mapping[card], **stats(values,args.min_util),
                               full_decode_windows_below_target=full_low[card],
                               full_decode_windows_incomplete=full_unknown[card]))
        write_json(out/'summary.json', {'host':host,'mapping':method,'interval_s':args.interval,
                   'window_s':args.window,'min_util':args.min_util, 'cards':totals, 'samples_per_card':sequence})
    with (out/'samples.jsonl').open('x',buffering=1) as raw, (out/'windows.jsonl').open('x',buffering=1) as windows:
        while not stopped.is_set():
            tick = time.monotonic()
            if tick - begin >= args.window:
                report(windows,tick,False)
                begin = tick
            readings, errors = measure(mapping,vendors)
            utc = dt.datetime.now(dt.timezone.utc).isoformat()
            for card, row in enumerate(readings):
                p = phase(phases[card]); value = row['util_pct']
                row.update(card=card,phase=p,utc=utc,elapsed_s=tick-start,mapping=method,sequence=sequence,
                           below_target=(value < args.min_util if p=='decode' and value is not None else None))
                if errors:
                    row['sensor_errors'] = errors
                raw.write(json.dumps(row) + '\n')
                window[card].append((p,value))
                if p=='decode':
                    decode[card].append(value)
            sequence += 1
            if (args.stop_file and args.stop_file.exists()) or (args.max_samples and sequence>=args.max_samples):
                break
            stopped.wait(max(.01,args.interval-(time.monotonic()-tick)))
        report(windows,time.monotonic(),True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True, help='fresh pod-specific directory')
    parser.add_argument('--state-dir', type=Path, required=True, help='worker phase files cardN.json (JSON object with phase or plain phase text)')
    parser.add_argument('--cards', type=int, default=4)
    parser.add_argument('--interval', type=float, default=5)
    parser.add_argument('--window', type=float, default=60)
    parser.add_argument('--min-util', type=float, default=50)
    parser.add_argument('--stop-file', type=Path)
    parser.add_argument('--max-samples', type=int, default=0)
    args = parser.parse_args()
    if (args.cards < 1 or not 0 < args.interval <= args.window or not math.isfinite(args.window)
            or not 0 <= args.min_util <= 100 or args.max_samples < 0):
        parser.error('invalid cards/interval/window/min-util/max-samples')
    run(args)


if __name__ == '__main__':
    main()
