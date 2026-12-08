"""Trusted shared-filesystem queue. Use a fresh queue and unique job IDs per run.

All nodes need the same shared paths, POSIX rename and advisory flock support.
A worker lost mid-command leaves a claim for manual inspection, not automatic retry.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time
from urllib.parse import quote, unquote


_HEARTBEAT_SEC = 10.0


def _atomic(path, value):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.tmp', mode='w',
                                     delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(value, stream)
            stream.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def _queue(path):
    root = Path(path).absolute()
    for name in ('pending', 'claimed', 'done', 'failed'):
        (root / name).mkdir(parents=True, exist_ok=True)
    return root


def _sequence(root):
    with (root / '.sequence.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = root / '.sequence'
        seq = int(path.read_text()) + 1 if path.exists() else 0
        _atomic(path, seq)
        return seq


def _tail(path):
    try:
        with open(path, 'rb') as stream:
            stream.seek(max(0, stream.seek(0, 2) - 4096))
            return stream.read().decode(errors='replace')
    except OSError as exc:
        return str(exc)


class FleetClient:
    def __init__(self, queue_dir):
        self.queue_dir = _queue(queue_dir)

    def submit_and_wait(self, job_id, command, env, log_path, append_log=False,
                        priority=10, poll_interval=0.5, stale_worker_sec: float = 180.0):
        if not job_id or Path(job_id).name != job_id or job_id == '..':
            raise ValueError('job_id must be a single filename component')
        if not 0 <= priority <= 99:
            raise ValueError('priority must be in 0..99')
        root = self.queue_dir
        payload = dict(job_id=job_id, command=list(command), cwd=os.getcwd(),
                       log_path=os.path.abspath(log_path), append_log=append_log,
                       env={k: v for k, v in env.items() if k not in
                            ('HIP_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES')})
        seq = _sequence(root)
        _atomic(root / 'pending' / f'{priority:02d}_{seq:08d}_{quote(job_id, safe="")}.json', payload)
        done = root / 'done' / f'{job_id}.json'
        failed = root / 'failed' / done.name
        claim = root / 'claimed' / done.name
        first_seen = None
        while True:
            if done.exists():
                return json.loads(done.read_text())
            if failed.exists():
                result = json.loads(failed.read_text())
                raise RuntimeError(f"{job_id}: returncode={result['returncode']} "
                                   f"{result.get('error', '')}\n{_tail(payload['log_path'])}")
            if (root / 'shutdown.flag').exists():
                raise RuntimeError(f'{job_id}: fleet shutdown while waiting')
            if (root / 'heartbeats').is_dir() and claim.exists():
                # Bound even the window between winning the rename and publishing ownership.
                if first_seen is None:
                    first_seen = time.monotonic()
                try:
                    owner = json.loads(claim.read_text()).get('worker_id')
                except FileNotFoundError:
                    continue  # Completed between polls.
                age = time.monotonic() - first_seen
                if owner is not None:
                    try:
                        hb = json.loads((root / 'heartbeats' / f'{owner}.json').read_text())
                        age = time.time() - hb['ts']
                    except FileNotFoundError:
                        pass
                if age > stale_worker_sec:
                    raise RuntimeError(f'{job_id}: stale worker heartbeat ({owner})')
            time.sleep(poll_interval)

    def signal_shutdown(self):
        _atomic(self.queue_dir / 'shutdown.flag', True)


def _heartbeat(root, worker_id, job_id=None):
    _atomic(root / 'heartbeats' / f'{worker_id}.json',
            dict(ts=time.time(), worker_id=worker_id, job_id=job_id))


def _execute(root, claim, worker_id, gpu_device):
    job = json.loads(claim.read_text())
    _heartbeat(root, worker_id, job['job_id'])
    job['worker_id'] = worker_id
    _atomic(claim, job)
    env = {**os.environ, **job['env'], 'HIP_VISIBLE_DEVICES': str(gpu_device),
           'PYTHONUNBUFFERED': '1'}
    env.pop('CUDA_VISIBLE_DEVICES', None)
    result = dict(job_id=job['job_id'], worker_id=worker_id)
    try:
        log = Path(job['log_path'])
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open('a' if job['append_log'] else 'w') as stream:
            with subprocess.Popen(job['command'], cwd=job['cwd'], env=env, stdout=stream,
                                  stderr=subprocess.STDOUT) as proc:
                while True:
                    try:
                        rc = proc.wait(timeout=_HEARTBEAT_SEC)
                        break
                    except subprocess.TimeoutExpired:
                        _heartbeat(root, worker_id, job['job_id'])
    except (OSError, ValueError) as exc:
        rc = 127
        result['error'] = str(exc)
    result['returncode'] = rc
    _atomic(root / ('failed' if rc else 'done') / (job['job_id'] + '.json'), result)
    claim.unlink()


def run_worker_loop(queue_dir, worker_id, gpu_device, poll_interval=0.5):
    root = _queue(queue_dir)
    (root / 'heartbeats').mkdir(exist_ok=True)
    next_beat = 0
    while True:
        if time.monotonic() >= next_beat:
            _heartbeat(root, worker_id)
            next_beat = time.monotonic() + _HEARTBEAT_SEC
        stopping = (root / 'shutdown.flag').exists()
        for path in sorted((root / 'pending').glob('*.json')):
            claim = root / 'claimed' / unquote(path.name.split('_', 2)[2])
            try:
                os.replace(path, claim)
            except FileNotFoundError:
                continue
            _execute(root, claim, worker_id, gpu_device)
            next_beat = 0
            break  # Rescan in case a higher-priority job has arrived.
        else:
            if stopping:
                return
            time.sleep(min(poll_interval, max(0, next_beat - time.monotonic())))


def _poll_gpus():
    errors = []
    for exe in dict.fromkeys(map(shutil.which, ('/opt/hyhal/bin/hy-smi', 'hy-smi', 'rocm-smi'))):
        if not exe:
            continue
        try:
            text = subprocess.check_output([exe, '--showuse', '--showmeminfo', 'vram', '--json'],
                                           stderr=subprocess.PIPE, text=True, timeout=10)
            cards = json.loads(text[text.index('{'):text.rindex('}') + 1])
            rows = []
            for card, data in cards.items():
                if not isinstance(data, dict):
                    continue
                util = next((v for k, v in data.items() if re.fullmatch(
                    r'(GPU|DCU|HCU) (use|utilization)\s*\(%\)', k, re.I)), None)
                if util is None:
                    continue
                fields = {k.lower(): v for k, v in data.items()}
                for unit in ('b', 'mib'):
                    used_key = f'vram total used memory ({unit})'
                    total_key = f'vram total memory ({unit})'
                    if used_key in fields and total_key in fields:
                        used, total = float(fields[used_key]), float(fields[total_key])
                        break
                else:
                    continue
                util = float(str(util).strip().rstrip('%'))
                if 0 <= util <= 100 and 0 <= used <= total and total > 0:
                    rows.append(dict(gpu=card, util_pct=util, vram_pct=100 * used / total))
            if rows:
                return rows
            errors.append(f'{exe}: no usable cards')
        except (OSError, ValueError, TypeError, KeyError, subprocess.SubprocessError) as exc:
            errors.append(f'{exe}: {exc}')
    raise ValueError('; '.join(errors) or 'no SMI executable found')


def run_gpu_monitor(output_jsonl, summary_json, interval_sec=30, stop_file=None, node_rank=0,
                    expected_cards=4):
    """Use separate output files per node. Means weight each valid GPU reading equally."""
    output, summary = Path(output_jsonl), Path(summary_json)
    for path in (output, summary):
        path.parent.mkdir(parents=True, exist_ok=True)
    totals = {key: [0, 0., 0.] for key in ('overall', 'steady_state')}
    start = time.monotonic()
    count = 0
    while not stop_file or not Path(stop_file).exists():
        elapsed = time.monotonic() - start
        sample = dict(timestamp=time.time(), elapsed_sec=elapsed, node_rank=node_rank, gpus=[])
        try:
            sample['gpus'] = _poll_gpus()
        except ValueError as exc:
            sample['error'] = str(exc)
        sample['expected_cards'] = expected_cards
        sample['missing_cards'] = max(0, expected_cards - len(sample['gpus']))
        with output.open('a') as stream:
            stream.write(json.dumps(sample) + '\n')
        count += bool(sample['gpus'])
        report = dict(node_rank=node_rank, sample_count=count, expected_cards=expected_cards,
                      missing_cards=sample['missing_cards'])
        for key, acc in totals.items():
            if key == 'overall' or elapsed >= 120:
                for row in sample['gpus']:
                    acc[0] += 1
                    acc[1] += row['util_pct']
                    acc[2] += row['vram_pct']
            n, util, vram = acc
            report[key] = dict(gpu_readings=n, mean_util_pct=util/n if n else None,
                               mean_vram_pct=vram/n if n else None)
        _atomic(summary, report)
        time.sleep(interval_sec)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='action', required=True)
    worker = subs.add_parser('worker')
    worker.add_argument('--queue-dir', required=True)
    worker.add_argument('--worker-id', required=True)
    worker.add_argument('--gpu-device', required=True)
    worker.add_argument('--poll-interval', type=float, default=0.5)
    monitor = subs.add_parser('monitor')
    monitor.add_argument('--output-jsonl', required=True)
    monitor.add_argument('--summary-json', required=True)
    monitor.add_argument('--interval-sec', type=float, default=30)
    monitor.add_argument('--expected-cards', type=int, default=4)
    monitor.add_argument('--stop-file')
    monitor.add_argument('--node-rank', type=int, default=0)
    subs.add_parser('shutdown').add_argument('--queue-dir', required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    if action == 'worker':
        run_worker_loop(**args)
    elif action == 'monitor':
        run_gpu_monitor(**args)
    else:
        FleetClient(**args).signal_shutdown()


if __name__ == '__main__':
    main()
