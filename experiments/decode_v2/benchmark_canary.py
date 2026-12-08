#!/usr/bin/env python3
"""Measure native and v2 Canary decoding on one reserved K100 and one frozen manifest."""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import socket
import statistics
import subprocess
import sys
import threading
import time

from compare_predictions import compare
from rsi_decode_checkpoint_batched import digest
from rsi_manifest_shards import read_rows

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
EXPERT = 'canary_qwen_2_5b'
PROBE = ROOT / 'runs/openasr_rsi_upstream_train_v1/preparation/throughput_probe/canary63_v1/inputs.json'


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def worker(side, argv):
    """Replicate the Canary wrapper's runtime and add a single common timestamp."""
    import site

    runtime = Path(os.getenv('TAO_ROOT', '/hpc_stor01/home/tao.liu01/english_curation'))
    packages = str(runtime / 'runtime/canary/lib/python3.11/site-packages')
    vendor = str(ROOT.parent / 'dataset/test/rover_v1/code/vendor_py')
    sys.path[:0] = [str(HERE), str(ROOT / 'pipeline'), vendor]
    os.environ['RSI_RUNTIME_SITE'] = packages
    site.addsitedir(packages)
    sys.path.insert(0, packages)

    import rsi_audio
    import torch
    if torch.cuda.device_count() != 1 or not torch.version.hip:
        raise RuntimeError(f'expected one HIP device, got {torch.cuda.device_count()}')
    device = torch.cuda.get_device_properties(0)
    print(json.dumps({'event': 'benchmark_device', 'name': device.name,
                      'hip': torch.version.hip, 'torch': torch.__version__}), flush=True)
    original = rsi_audio.read_wave
    once = threading.Lock()
    started = False

    def measured_read(row):
        nonlocal started
        if not started:
            with once:
                if not started:
                    started = True
                    print(json.dumps({'event': 'benchmark_first_read', 'monotonic': time.monotonic()}), flush=True)
        return original(row)

    rsi_audio.read_wave = measured_read
    if side == 'v2':
        import rsi_expert_worker_batched
        rsi_expert_worker_batched.main(argv)
    else:
        import rsi_expert_worker
        sys.argv = [rsi_expert_worker.__file__, *argv]
        rsi_expert_worker.main()


def sample(smi):
    begin = time.monotonic()
    value, raw = None, ''
    try:
        proc = subprocess.run([smi, '--showuse'], capture_output=True, text=True,
                              errors='replace', timeout=4)
        raw = proc.stdout + proc.stderr
        hits = re.findall(r'(?:HCU|GPU) use\s*\(%\):\s*([\d.]+)', raw, re.I)
        if proc.returncode == 0 and len(hits) == 1 and 0 <= float(hits[0]) <= 100:
            value = float(hits[0])
    except (OSError, subprocess.TimeoutExpired, ValueError) as exc:
        raw = str(exc)
    return {'monotonic': (begin + time.monotonic()) / 2, 'utc': datetime.now(timezone.utc).isoformat(),
            'percent': value, 'raw': raw}


def monitor(smi, path, done, readings, period):
    with path.open('x', buffering=1) as raw:
        while not done.is_set():
            tick = time.monotonic()
            row = sample(smi)
            raw.write(json.dumps(row) + '\n')
            readings.append((row['monotonic'], row['percent']))
            done.wait(max(0.05, period - (time.monotonic() - tick)))


def usage(readings, start, end):
    samples = [(t, pct) for t, pct in readings if start <= t <= end]
    valid = [pct for _, pct in samples if pct is not None]
    return {'samples': len(valid), 'missing_samples': len(samples) - len(valid),
            'duration_seconds': end - start,
            'mean_percent': statistics.fmean(valid) if valid else None,
            'median_percent': statistics.median(valid) if valid else None,
            'max_percent': max(valid, default=None)}


def launch(side, args, manifest_rows, audio_seconds, inputs, smi):
    out = args.output_dir
    target = out / (side + '.jsonl.gz')
    cmd = [sys.executable, '-u', str(Path(__file__).resolve()), '--worker', side, '--expert', EXPERT,
           '--action', 'decode', '--manifest', str(args.manifest), '--model', inputs['model'],
           '--adapter', inputs['adapter'], '--output', str(target), '--seed', str(inputs['seed'])]
    if side == 'v2':
        cmd.extend(['--batch-size', str(args.batch_size), '--prep-workers', str(args.prep_workers),
                    '--window-rows', str(args.window_rows), '--checkpoint-rows', '128'])
    env = dict(os.environ, OMP_NUM_THREADS='4', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
               RSI_DECODE_CHECKPOINT_ROWS='128', PYTHONUNBUFFERED='1')
    env.pop('RSI_DECODE_IDENTITY', None)
    progress = {'phase': 'starting', 'side': side, 'done': 0, 'total': len(manifest_rows)}
    write_json(out / 'progress.json', progress)
    print(json.dumps(progress), flush=True)

    stop = threading.Event()
    samples = []
    sampler = threading.Thread(target=monitor, args=(smi, out / (side + '.gpu.jsonl'),
                                                     stop, samples, args.period), daemon=True)
    sampler.start()
    first = complete = device = None
    ticks = []
    launched = time.monotonic()
    try:
        with (out / (side + '.log')).open('x', buffering=1) as log, \
                subprocess.Popen(cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                 errors='replace', env=env, bufsize=1) as proc:
            try:
                for line in proc.stdout:
                    tick = time.monotonic()
                    log.write(line)
                    if not line.startswith('{'):
                        continue
                    try:
                        item = json.loads(line)
                    except ValueError:
                        continue
                    event = item.get('event')
                    if event == 'benchmark_device':
                        device = item
                    elif event == 'benchmark_first_read':
                        first = item['monotonic']
                        progress.update(phase='decoding', startup_seconds=first-launched)
                        write_json(out / 'progress.json', progress)
                    elif event == 'decode_progress':
                        ticks.append({'rows': item['done'], 'monotonic': tick})
                        progress.update(done=item['done'], seconds_since_launch=tick-launched,
                                        rows_per_decode_second=item['done'] / (tick-first))
                        write_json(out / 'progress.json', progress)
                    elif event == 'decode_complete':
                        complete = tick
                if proc.wait() != 0:
                    raise RuntimeError(f'{side} failed (exit {proc.returncode}), see {side}.log')
            except BaseException:
                proc.kill()
                raise
        finished = time.monotonic()
    finally:
        stop.set()
        sampler.join()
    if first is None or complete is None or not device:
        raise ValueError(f'{side} missing model/device/complete markers')

    pred = list(read_rows(target))
    if [row['sample_id'] for row in pred] != [row['sample_id'] for row in manifest_rows]:
        raise ValueError(f'{side} output count or order mismatch')
    if any(not isinstance(row['prediction'], str) or row['status'] != ('ok' if row['prediction'] else 'empty')
           for row in pred):
        raise ValueError(f'{side} invalid prediction status')
    elapsed = complete-first
    timing = {'start_to_first_read_seconds': first-launched, 'decode_seconds': elapsed,
              'end_to_end_seconds': finished-launched, 'rows_per_decode_second': len(pred)/elapsed,
              'audio_seconds_per_decode_second': audio_seconds/elapsed,
              'decode_rtf': elapsed/audio_seconds}
    cp = target.with_name(target.name + '.checkpoint')
    receipt = json.loads((cp / 'complete.json').read_text())
    if receipt['rows'] != len(pred) or receipt['sha256'] != digest(target):
        raise ValueError(f'{side} invalid completion receipt')
    binding = json.loads((cp / 'binding.json').read_text())
    gpu = usage(samples, first, complete)
    result = {'side': side, 'device': device, 'command': cmd, 'timing': timing, 'decode_gpu': gpu,
              'end_to_end_gpu': usage(samples, launched, finished), 'checkpoints': ticks,
              'output_sha256': receipt['sha256'], 'statuses': dict(Counter(row['status'] for row in pred)),
              'binding': {k: binding[k] for k in ('expert','base_sha256','adapter_sha256','manifest_sha256','seed')}}
    write_json(out / (side + '.metrics.json'), result)
    if not gpu['samples']:
        raise RuntimeError(f'{side} has no valid GPU samples in decode interval')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--model', type=Path)
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--expected-rows', type=int, default=1000)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--prep-workers', type=int, default=4)
    parser.add_argument('--window-rows', type=int, default=64)
    parser.add_argument('--period', type=float, default=1)
    args = parser.parse_args()
    if min(args.expected_rows, args.batch_size, args.prep_workers, args.window_rows, args.period) <= 0:
        parser.error('expected rows, batching parameters and telemetry period must be positive')
    args.manifest = args.manifest.resolve(strict=True)
    out = args.output_dir = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    # A journal or prediction from an earlier run would bypass inference.
    # Claim one benchmark under this path, allowing external job/selection logs.
    with (out / 'benchmark.lock').open('x') as claim:
        claim.write(f'{socket.gethostname()} {os.getpid()}\n')
    try:
        for side in ('v2','native'):
            target = out / (side + '.jsonl.gz')
            if target.exists() or target.with_name(target.name + '.checkpoint').exists():
                raise FileExistsError(target)
        manifest_rows = list(read_rows(args.manifest))
        if len(manifest_rows) != args.expected_rows or len({r['sample_id'] for r in manifest_rows}) != len(manifest_rows):
            raise ValueError('manifest row count or ID uniqueness mismatch')
        audio_seconds = sum(float(r['duration_sec']) for r in manifest_rows)
        if audio_seconds <= 0:
            raise ValueError('nonpositive total audio duration')
        history = json.loads(PROBE.read_text())
        inputs = dict(model=str(args.model or history['model']), adapter=str(args.adapter or history['adapter']),
                      seed=history['seed'], manifest=str(args.manifest), manifest_sha256=digest(args.manifest),
                      audio_seconds=audio_seconds, rows=len(manifest_rows), hostname=socket.gethostname(),
                      datasets=dict(Counter(r.get('dataset','unknown') for r in manifest_rows)),
                      benchmark_sha256=digest(Path(__file__)), period_seconds=args.period,
                      timing_interval='first native read_wave call after model loading to decode_complete output',
                      order=['v2','native'])
        write_json(out / 'benchmark.inputs.json', inputs)
        smi = next((exe for name in ('rocm-smi','hy-smi') if (exe := shutil.which(name))
                    and sample(exe)['percent'] is not None), None)
        if smi is None:
            raise RuntimeError('no single-device utilization available from rocm-smi/hy-smi --showuse')
        metrics = {side: launch(side, args, manifest_rows, audio_seconds, inputs, smi) for side in inputs['order']}
        native, v2 = metrics['native'], metrics['v2']
        if native['binding'] != v2['binding'] or native['device'] != v2['device']:
            raise ValueError('native and v2 used different models, inputs or devices')
        if (not args.model and native['binding']['base_sha256'] != history['model_sha_from_existing_receipt']
                or not args.adapter and native['binding']['adapter_sha256'] != history['adapter_sha256']):
            raise ValueError('Canary model/adapter differs from historical inputs')
        comparison = compare(args.manifest, out/'native.jsonl.gz', out/'v2.jsonl.gz')
        result = {'inputs': inputs, 'metrics': metrics, 'comparison': comparison,
                  'decode_speedup': native['timing']['decode_seconds'] / v2['timing']['decode_seconds'],
                  'end_to_end_speedup': native['timing']['end_to_end_seconds'] / v2['timing']['end_to_end_seconds']}
        write_json(out / 'result.json', result)
        write_json(out / 'progress.json', {'phase':'complete','rows':len(manifest_rows),'result':str(out/'result.json')})
        print(json.dumps({'phase':'complete','decode_speedup':result['decode_speedup'],
                          'exact_matches':comparison['exact_matches']}), flush=True)
    except BaseException as error:
        state_path = out / 'progress.json'
        state = json.loads(state_path.read_text()) if state_path.exists() else {}
        write_json(state_path, {**state, 'phase':'failed','error':str(error)})
        raise


if __name__ == '__main__':
    if len(sys.argv) > 2 and sys.argv[1] == '--worker':
        worker(sys.argv[2], sys.argv[3:])
    else:
        main()
