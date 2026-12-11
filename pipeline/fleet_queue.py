"""Trusted fleet queue (HTTP, or filesystem fallback). Use a fresh queue and unique job IDs per run.

All nodes need shared paths. The filesystem fallback also needs rename and flock.
HTTP is for a trusted cluster network; the shared directory grants command submission.
A worker lost mid-command leaves a claim for manual inspection, not automatic retry.
"""
import argparse
import fcntl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from urllib.request import build_opener, ProxyHandler, Request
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


class _FleetHandler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass  # Idle workers poll frequently.

    def handle_request(self):
        if not secrets.compare_digest(self.headers.get('Authorization', ''), self.server.auth):
            self.send_error(403)
            return
        try:
            data = json.loads(self.rfile.read(int(self.headers['Content-Length']))) if self.command == 'POST' else {}
            with self.server.lock:
                result = self.server.dispatch(self.command, self.path, data)
            body = json.dumps(result).encode()
        except (KeyError, TypeError, ValueError) as exc:
            self.send_error(400, str(exc))
            return
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    do_GET = do_POST = handle_request


def _pod_ipv4():
    try:
        host = socket.gethostbyname(socket.gethostname())
        if not host.startswith('127.') and host != '0.0.0.0':
            return host
    except OSError:
        pass
    # UDP connect selects a local interface without sending a packet.
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        sock.connect(('10.255.255.255', 1))
        host = sock.getsockname()[0]
    if host.startswith('127.') or host == '0.0.0.0':
        raise RuntimeError('No non-loopback pod IPv4 address available')
    return host


class FleetHTTPServer(ThreadingHTTPServer):
    request_queue_size = 128

    def __init__(self, queue_dir):
        self.root = Path(queue_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.pending = {}
        self.next_seq = 0
        self.active = {}
        self.claimed = {}
        self.done = {}
        self.failed = {}
        self.heartbeats = {}
        self.adaptive = os.environ.get('RSI_ADAPTIVE_DECODE') == '1'
        if self.adaptive:
            (self.root / 'utilization' / 'claims').mkdir(parents=True, exist_ok=True)
        self.stopping = False
        self.auth = 'Bearer ' + secrets.token_urlsafe(32)
        host = _pod_ipv4()
        super().__init__(('0.0.0.0', 0), _FleetHandler)
        try:
            _atomic(self.root / 'queue_auth.json', self.auth)
            with tempfile.NamedTemporaryFile(dir=self.root, mode='w', delete=False) as tmp:
                tmp.write(f'http://{host}:{self.server_port}\n')
            os.replace(tmp.name, self.root / 'queue_url.txt')
        except BaseException:
            self.server_close()
            raise

    def service_actions(self):
        # serve_forever calls this between polls; shutdown must run on another thread.
        if (self.root / 'shutdown.flag').exists():
            with self.lock:
                self.stopping = True
            threading.Thread(target=self.shutdown).start()

    def dispatch(self, method, path, data):
        # Called under lock. Never requeue a stale claim: its process may still run.
        if method == 'GET' and path.startswith('/status/'):
            jid = unquote(path[len('/status/'):])
            for state, results in [('done', self.done), ('failed', self.failed)]:
                if jid in results:
                    return dict(state=state, result=results[jid])
            if jid in self.claimed:
                worker = self.claimed[jid]['worker_id']
                return dict(state='claimed', worker_id=worker,
                            age=time.monotonic() - self.heartbeats[worker])
            if jid in self.pending:
                return dict(state='pending')
            raise KeyError(jid)
        if method == 'GET' and path == '/stats':
            return dict(pending=len(self.pending), claimed=len(self.claimed), done=len(self.done),
                        failed=len(self.failed), workers=len(self.heartbeats))
        if method != 'POST':
            raise ValueError('unknown endpoint')
        if path == '/shutdown':
            _atomic(self.root / 'shutdown.flag', True)
            self.stopping = True
            return {}
        if path == '/submit':
            jid = data['job_id']
            if self.stopping or any(jid in jobs for jobs in (self.pending, self.claimed, self.done, self.failed)):
                raise ValueError('queue stopped or duplicate job ID')
            data['seq'] = self.next_seq
            self.next_seq += 1
            data['exclusive'] = data['priority'] == 0
            self.pending[jid] = data
            return {}
        worker = data['worker_id']
        if path == '/claim':
            gpu = data['gpu_key']
            active = self.active.get(gpu, ())
            self.heartbeats[worker] = time.monotonic()
            job = None
            if (not self.stopping and len(active) < 2 and not any(self.claimed[j]['exclusive'] for j in active)
                    and not any(c['worker_id'] == worker for c in self.claimed.values())):
                eligible = (j for j in self.pending.values() if not active or not j['exclusive'])
                if self.adaptive and active:
                    from fleet_utilization import eligible_partner
                    # Let single decoders finish so waiting training gets exclusive cards.
                    expert = None if any(j['exclusive'] for j in self.pending.values()) else eligible_partner(self.root, gpu, active)
                    eligible = (j for j in eligible if expert and j['job_id'].startswith(expert+'-decode-'))
                job = min(eligible, key=lambda j: (j['priority'], j['seq']), default=None)
                if job:
                    jid = job['job_id']
                    del self.pending[jid]
                    self.claimed[jid] = dict(worker_id=worker, gpu_key=gpu, exclusive=job['exclusive'])
                    self.active.setdefault(gpu, []).append(jid)
                    if self.adaptive:
                        self.publish_claims(gpu)
            return dict(job=job, shutdown=self.stopping)
        jid = data['job_id']
        if self.claimed[jid]['worker_id'] != worker:
            raise ValueError('not the claim owner')
        if path == '/heartbeat':
            self.heartbeats[worker] = time.monotonic()
        elif path == '/finish':
            results = self.failed if data['returncode'] else self.done
            results[jid] = data
            gpu = self.claimed[jid]['gpu_key']
            self.active[gpu].remove(jid)
            if not self.active[gpu]:
                del self.active[gpu]
            del self.claimed[jid]
            if self.adaptive:
                self.publish_claims(gpu)
        else:
            raise ValueError('unknown endpoint')
        return {}


    def publish_claims(self, gpu):
        if not re.fullmatch(r'[a-zA-Z0-9_.-]{1,200}', gpu):
            raise ValueError('invalid GPU identity')
        _atomic(self.root/'utilization'/'claims'/(gpu+'.json'), self.active.get(gpu, []))


def _http_transport(root):
    try:
        url = (root / 'queue_url.txt').read_text().strip()
    except FileNotFoundError:
        return None
    auth = json.loads((root / 'queue_auth.json').read_text())
    opener = build_opener(ProxyHandler({}))

    def request(path, payload=None):
        body = None if payload is None else json.dumps(payload).encode()
        req = Request(url + path, body, headers={'Authorization': auth, 'Content-Type': 'application/json'})
        with opener.open(req, timeout=15) as response:
            return json.load(response)
    return request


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
        request = _http_transport(root)
        if request:
            request('/submit', dict(payload, priority=priority))
            while not (root / 'shutdown.flag').exists():
                status = request('/status/' + quote(job_id, safe=''))
                if status['state'] == 'done':
                    return status['result']
                if status['state'] == 'failed':
                    result = status['result']
                    raise RuntimeError(f"{job_id}: returncode={result['returncode']} "
                                       f"{result.get('error', '')}\n{_tail(payload['log_path'])}")
                if status['state'] == 'claimed' and status['age'] > stale_worker_sec:
                    raise RuntimeError(f"{job_id}: stale worker heartbeat ({status['worker_id']})")
                time.sleep(poll_interval)
            raise RuntimeError(f'{job_id}: fleet shutdown while waiting')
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
        flag = self.queue_dir / 'shutdown.flag'
        try:
            request = _http_transport(self.queue_dir)
            if request:
                request('/shutdown', {})
        except (OSError, ValueError):
            pass  # Already stopped or unreachable; the shared flag still signals peers.
        finally:
            _atomic(flag, True)


def _heartbeat(root, worker_id, job_id=None):
    _atomic(root / 'heartbeats' / f'{worker_id}.json',
            dict(ts=time.time(), worker_id=worker_id, job_id=job_id))


def _execute(root, claim, worker_id, gpu_device):
    job = json.loads(claim.read_text())
    _heartbeat(root, worker_id, job['job_id'])
    job['worker_id'] = worker_id
    _atomic(claim, job)
    result = _run_job(job, worker_id, gpu_device, lambda: _heartbeat(root, worker_id, job['job_id']))
    rc = result['returncode']
    _atomic(root / ('failed' if rc else 'done') / (job['job_id'] + '.json'), result)
    claim.unlink()


def _run_job(job, worker_id, gpu_device, heartbeat):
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
                        heartbeat()
    except (OSError, ValueError) as exc:
        rc = 127
        result['error'] = str(exc)
    result['returncode'] = rc
    return result


def run_worker_loop(queue_dir, worker_id, gpu_device, poll_interval=0.5, gpu_key=None):
    root = _queue(queue_dir)
    request = _http_transport(root)
    if request:
        identity = dict(worker_id=worker_id, gpu_key=gpu_key or f'{socket.gethostname()}:{gpu_device}')
        while not (root / 'shutdown.flag').exists():
            try:
                claim = request('/claim', identity)
                if claim['shutdown']:
                    break
                job = claim['job']
                if job is None:
                    time.sleep(poll_interval)
                    continue
                owner = dict(worker_id=worker_id, job_id=job['job_id'])
                result = _run_job(job, worker_id, gpu_device, lambda: request('/heartbeat', owner))
                request('/finish', result)
            except OSError:
                if not (root / 'shutdown.flag').exists():
                    raise
        return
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
    worker.add_argument('--gpu-key')
    subs.add_parser('server').add_argument('--queue-dir', required=True)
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
    elif action == 'server':
        with FleetHTTPServer(**args) as server:
            server.serve_forever()
    elif action == 'monitor':
        run_gpu_monitor(**args)
    else:
        FleetClient(**args).signal_shutdown()


if __name__ == '__main__':
    main()
