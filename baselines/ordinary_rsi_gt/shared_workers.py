"""Attach other VC jobs to one trusted RSI fleet using a private shared mailbox per worker."""
import argparse
import contextlib
import errno
import fcntl
import json
import os
from pathlib import Path
import re
import signal
import sys
import threading
import time
from urllib.parse import quote
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'pipeline'))
from fleet_queue import _atomic, _http_transport, _run_job


def read(path):
    try:
        return json.loads(path.read_bytes())
    except FileNotFoundError:
        return None


def safe(text):
    if not isinstance(text, str) or not re.fullmatch(r'[a-zA-Z0-9_-][a-zA-Z0-9_.-]{0,199}', text):
        raise ValueError('invalid bridge identifier')
    return text


def read_pulse(path):
    try:
        return read(path) or {}
    except (json.JSONDecodeError, OSError) as exc:
        if isinstance(exc, OSError) and exc.errno not in (errno.ESTALE, errno.ENOENT, errno.EAGAIN):
            raise
        return {}


class Pulse:
    """A remote clock is never compared to our clock. First sight is not proof of life."""
    def __init__(self):
        self.seen = {}
        self.changed = None
        self.first_seen = time.monotonic()

    def observe(self, token, now):
        if token is None:
            return
        instance, seq = token
        previous = self.seen.get(instance)
        if previous is None or seq > previous:
            self.seen[instance] = seq
            if previous is not None:
                self.changed = now

    def live(self, now, lease):
        return self.changed is not None and now - self.changed <= lease

    def expired(self, now, lease):
        return now - (self.changed if self.changed is not None else self.first_seen) > lease


def layout(queue):
    if (queue/'ready.flag').read_text().strip() != queue.name:
        raise ValueError('fleet attempt mismatch')
    base = queue/'shared_workers_v1'
    base.mkdir(mode=0o700, exist_ok=True)
    if base.is_symlink() or (base.stat().st_mode & 0o077):
        raise ValueError('bridge directory must be private to this account')
    (base/'slots').mkdir(exist_ok=True)
    return base


def deliver(request, result):
    # The recorded /finish can also be recovered after an interrupted write or reply.
    status = request('/status/' + quote(result['job_id'], safe=''))
    if status['state'] in ('done', 'failed'):
        if status['result']['worker_id'] != result['worker_id']:
            raise RuntimeError('completion owner mismatch')
    elif status['state'] == 'claimed' and status['worker_id'] == result['worker_id']:
        request('/finish', result)
    else:
        raise RuntimeError('claim owner mismatch')


def relay(a):
    q = a.queue_dir
    b = layout(q)
    request = _http_transport(q)
    if request is None:
        raise ValueError('primary HTTP fleet not ready')
    with (b/'relay.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        request('/stats')
        # Only this process talks to the controller; peer IDs are namespaced per startup.
        upstream_beats = {}
        peer_pulses = {}
        generation, sequence = uuid.uuid4().hex, 0
        next_summary = 0.
        print(f'Relay ready: {b}', flush=True)
        while not (q/'shutdown.flag').exists():
            now = time.monotonic()
            stats = request('/stats')
            live = busy = 0
            drains = {p.name for p in (q/'drain').glob('*') if p.is_file()}
            for peer in (b/'slots').iterdir():
                reg = read(peer/'register.json')
                if not reg:
                    continue
                who = safe(reg['worker_id'])
                if peer.is_symlink() or who != peer.name or reg['attempt'] != q.name:
                    raise ValueError('incorrect worker registration')
                pulse = peer_pulses.setdefault(who, Pulse())
                reading = read_pulse(peer/'heartbeat.json')
                tick = reading.get('seq')
                now = time.monotonic()
                pulse.observe((who, tick) if isinstance(tick, int) else None, now)
                left = (peer/'left').exists()
                alive = pulse.live(now, a.lease) and not left
                live += int(alive)
                assignment = read(peer/'assignment.json')
                if assignment:
                    jid = safe(assignment['job_id'])
                    owner = dict(job_id=jid, worker_id=who)
                    receipt = peer/(jid+'.result.json')
                    result = read(receipt)
                    # A restart grants existing claims a recovery window, but never
                    # dispatches to an old slot until its sequence actually advances.
                    if not result and (left or pulse.expired(now, a.lease)):
                        result = dict(**owner, returncode=75, error='shared worker left or heartbeat expired')
                        _atomic(peer/(jid+'.cancel.json'), result)
                    if result:
                        if any(result.get(k) != v for k, v in owner.items()):
                            raise ValueError('result owner mismatch')
                        deliver(request, result)
                        _atomic(peer/(jid+'.reported.json'), result)
                        (peer/'assignment.json').unlink()
                        upstream_beats.pop(who, None)
                        print(f'finish {who} {jid}: {result["returncode"]}', flush=True)
                    elif now - upstream_beats.get(who, -1e10) >= min(a.lease/3, 4):
                        request('/heartbeat', owner)
                        upstream_beats[who] = now
                    busy += not bool(result)
                    continue
                if alive and reading.get('relay_online', False) and stats['pending'] > 0:
                    if reg['gpu_key'].startswith('aux_') and reg['gpu_key'].split('_')[1] in drains:
                        continue
                    response = request('/claim', dict(worker_id=who, gpu_key=safe(reg['gpu_key'])))
                    job = response.get('job')
                    if job:
                        jid = safe(job['job_id'])
                        _atomic(peer/'assignment.json', job)
                        stats['pending'] -= 1
                        busy += 1
                        print(f'assign {who} {jid}', flush=True)
            for token in drains:
                dest = q/'drain_ack'/safe(token)
                if not dest.is_file():
                    dest.parent.mkdir(exist_ok=True)
                    _atomic(dest, dict(attempt=q.name, generation=generation, timestamp=time.time()))
            if now >= next_summary:
                sequence += 1
                _atomic(b/'relay.json', dict(status='running', attempt=q.name, timestamp=time.time(),
                                             generation=generation, seq=sequence, lease_seconds=a.lease,
                                             registered_live=live, assigned=busy, fleet=stats, pid=os.getpid()))
                next_summary = now + min(a.lease/4, 4.)
            time.sleep(a.poll)
        _atomic(b/'relay.json', dict(status='stopped', attempt=q.name, timestamp=time.time()))


def worker(a):
    # No HTTP access (including no remote readiness probe) from this code path.
    q = a.queue_dir
    if (q/'shutdown.flag').exists():
        return
    b = layout(q)
    who = safe(safe(a.worker_id) + '_' + uuid.uuid4().hex[:12])
    gpu = safe(a.gpu_key)
    peer = b/'slots'/who
    peer.mkdir()
    beat = peer/'heartbeat.json'
    _atomic(peer/'register.json', dict(attempt=q.name, worker_id=who, gpu_key=gpu, device=a.gpu_device,
                                       host=os.uname().nodename, pid=os.getpid(), registered_at=time.time()))
    print(f'Registered {who}: {peer}', flush=True)
    child = None
    relay_clock = Pulse()
    boot = time.monotonic()
    sequence = 0
    next_beat = 0.
    last_state = None
    last_relay = None

    def observe():
        nonlocal sequence, next_beat, last_state, last_relay
        now = time.monotonic()
        info = read_pulse(b/'relay.json')
        if info.get('status') == 'running' and info.get('attempt') == q.name:
            # Timestamp is informational. The per-instance sequence guarantees real
            # progress even when the remote wall clock jumps or NFS repeats an old read.
            token = (info.get('generation', str(info.get('pid'))), info.get('seq', info.get('timestamp')))
            if isinstance(token[1], (float, int)):
                relay_clock.observe(token, now)
            last_relay = info.get('timestamp')
        online = relay_clock.live(now, a.lease)
        if now >= next_beat or last_state != online:
            sequence += 1
            _atomic(beat, dict(seq=sequence, relay_online=online, relay_timestamp_observed=last_relay))
            if last_state != online:
                print(f'{who}: relay {"online" if online else "waiting"}', flush=True)
            last_state = online
            next_beat = now + min(a.lease/4, 4.)
        return online

    try:
        while not (q/'shutdown.flag').exists():
            if not observe():
                # The initial deadline releases useless cards with a successful exit.
                # Once joined, an idle slot survives a stalled/restarting relay.
                if relay_clock.changed is None and time.monotonic() - boot > a.join_timeout:
                    print(f'{who}: initial join deadline expired', flush=True)
                    break
                time.sleep(a.poll)
                continue
            job = read(peer/'assignment.json')
            if not job:
                if (gpu.startswith('aux_') and (q/'drain_ack'/gpu.split('_')[1]).is_file()
                        and read(peer/'assignment.json') is None):
                    print(f'{who}: drained', flush=True)
                    break
                time.sleep(a.poll); continue
            jid = safe(job['job_id'])
            result = peer/(jid+'.result.json')
            if result.exists() or (peer/(jid+'.cancel.json')).exists():
                time.sleep(a.poll); continue
            # An exclusive start marker makes delivery at most once per fleet job, even after a retry.
            with (peer/(jid+'.started')).open('x'):
                pass
            parent_pid = os.getpid()
            child = os.fork()
            if child == 0:
                # Separate process group lets a lost lease clean up both the worker and its model command.
                os.setsid()
                def guard():
                    while True:
                        if os.getppid() != parent_pid:
                            os.killpg(os.getpid(), signal.SIGKILL)
                        time.sleep(a.poll)
                threading.Thread(target=guard, daemon=True).start()
                try:
                    # Parent monitors cancellation and the local monotonic lease.
                    outcome = _run_job(job, who, str(a.gpu_device), lambda: None)
                    _atomic(result, outcome)
                    os._exit(0)
                except BaseException as exc:
                    _atomic(result, dict(job_id=jid, worker_id=who, returncode=70, error=str(exc)))
                    os._exit(1)
            while not os.waitpid(child, os.WNOHANG)[0]:
                if not observe() or (q/'shutdown.flag').exists() or (peer/(jid+'.cancel.json')).exists():
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(child, signal.SIGKILL)
                time.sleep(min(a.poll+0.2, a.lease/3, 3.))
            child = None
            if not result.exists():
                _atomic(result, dict(job_id=jid, worker_id=who, returncode=75, error='worker child interrupted'))
    finally:
        if child is not None:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(child, signal.SIGKILL)
            with contextlib.suppress(ChildProcessError):
                os.waitpid(child, 0)
        (peer/'left').touch()


if __name__ == '__main__':
    os.umask(0o077)
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest='mode', required=True)
    primary, auxiliary = modes.add_parser('relay'), modes.add_parser('worker')
    for parser in (primary, auxiliary):
        parser.add_argument('--queue-dir', required=True, type=Path)
        parser.add_argument('--lease', type=float, default=110)
        parser.add_argument('--poll', type=float, default=1)
    auxiliary.add_argument('--gpu-device', required=True, type=int)
    auxiliary.add_argument('--worker-id', required=True)
    auxiliary.add_argument('--gpu-key', required=True)
    auxiliary.add_argument('--join-timeout', type=float, default=300)
    a = p.parse_args()
    if not (0 < a.poll < a.lease / 2 and 1 <= a.lease < 150):
        p.error('invalid polling interval/lease')
    if (a.queue_dir/'shutdown.flag').exists():
        sys.exit(0)
    (relay if a.mode == 'relay' else worker)(a)
