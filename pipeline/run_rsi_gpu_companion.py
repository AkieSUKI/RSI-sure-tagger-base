#!/usr/bin/env python3
"""Share one fleet GPU between resumable embeddings and acoustic preparation.

CPU reuse/index/mapping runs beside embedding inference. Once its worklists are
complete, stop that embedding process at its durable part checkpoint, use this
GPU for real missing acoustic models, and then resume claiming embedding ranges.
No queue jobs are submitted here.
"""
from __future__ import annotations

import argparse
import datetime
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from prepare_openasr_acoustic_reuse import atomic, lock, read

ROOT = Path(__file__).resolve().parents[1]


def timestamp():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def group_exists(pgid):
    try:
        os.killpg(pgid, 0)
        return True
    except ProcessLookupError:
        return False


def stop_group(process, grace_seconds=20):
    """Stop the entire owned session, including children after leader exit."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return process.wait()
    deadline = time.monotonic() + grace_seconds
    while group_exists(process.pid):
        process.poll()  # Reap the session leader if it has already exited.
        if time.monotonic() >= deadline:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            break
        time.sleep(min(0.1, max(0, deadline - time.monotonic())))
    return process.wait(timeout=10)


class Companion:
    def __init__(self, root=ROOT, poll_seconds=5, grace_seconds=20):
        self.root = Path(root).resolve()
        self.run = self.root / 'runs/openasr_rsi_v2'
        self.work = self.run / 'preparation'
        self.work.mkdir(parents=True, exist_ok=True)
        self.poll_seconds = poll_seconds
        self.grace_seconds = grace_seconds
        self.children = {}
        self.streams = {}
        self.state = dict(status='running', pid=os.getpid(), hostname=os.uname().nodename,
                          started_at=timestamp(), stages=[], children={})

    def update(self, stage, **values):
        self.state.update(stage=stage, updated_at=timestamp(), **values)
        atomic(self.work / 'companion_status.json', self.state)
        print(json.dumps(self.state), flush=True)

    def commands(self):
        pipeline = self.root / 'pipeline'
        return {
            'acoustic_cpu': [sys.executable, '-u', str(pipeline / 'run_openasr_acoustic_cpu_stages.py'), '--workers', '6'],
            'embedding_before_acoustic': ['bash', str(pipeline / 'run_parallel_rsi_embeddings.sh'), 'worker', '--cpu-workers', '6'],
            'acoustic_complete': [sys.executable, '-u', str(pipeline / 'complete_openasr_preparation.py'), '--phase', 'acoustic'],
            'embedding_after_acoustic': ['bash', str(pipeline / 'run_parallel_rsi_embeddings.sh'), 'worker', '--cpu-workers', '10'],
        }

    def start(self, name, argv):
        logfile = self.work / ('companion_' + name + '.log')
        stream = logfile.open('a')
        stream.write('\n# ' + timestamp() + ' ' + repr(argv) + '\n')
        stream.flush()
        env = dict(os.environ)
        if name in ('acoustic_cpu', 'acoustic_complete'):
            env.update(OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
        try:
            process = subprocess.Popen(argv, cwd=self.root, env=env, stdout=stream,
                                       stderr=subprocess.STDOUT, start_new_session=True)
        except BaseException:
            stream.close()
            raise
        self.children[name] = process
        self.streams[name] = stream
        self.state['children'][name] = dict(pid=process.pid, command=argv, log=str(logfile), status='running')
        self.update(name + '_started')
        return process

    def check(self, name):
        code = self.children[name].poll()
        if code not in (None, 0):
            self.state['children'][name].update(status='failed', exit_code=code)
            raise RuntimeError(f'{name} exited {code}; see {self.state["children"][name]["log"]}')
        return code

    def completed(self, name):
        if self.check(name) is None:
            raise RuntimeError(name + ' is still running')
        self.state['children'][name].update(status='completed', exit_code=0)
        self.state['stages'].append(dict(stage=name, completed_at=timestamp()))
        self.update(name + '_completed')

    def wait(self, name):
        while self.check(name) is None:
            self.update('waiting_' + name)
            time.sleep(self.poll_seconds)
        self.completed(name)

    def cleanup(self):
        errors = []
        for name, process in self.children.items():
            try:
                if process.poll() is None or group_exists(process.pid):
                    code = stop_group(process, self.grace_seconds)
                    if self.state['children'][name]['status'] == 'running':
                        self.state['children'][name].update(status='terminated_during_cleanup', exit_code=code)
            except BaseException as exc:
                errors.append(f'{name}: {exc!r}')
            finally:
                self.streams[name].close()
        if errors:
            self.state['cleanup_errors'] = errors

    def execute(self):
        commands = self.commands()
        self.start('acoustic_cpu', commands['acoustic_cpu'])
        embedding = self.start('embedding_before_acoustic', commands['embedding_before_acoustic'])
        while self.check('acoustic_cpu') is None:
            self.check('embedding_before_acoustic')
            self.update('cpu_and_embedding_running')
            time.sleep(self.poll_seconds)
        self.completed('acoustic_cpu')
        if read(self.run / 'acoustic/cpu_stages_status.json').get('status') != 'completed':
            raise RuntimeError('acoustic CPU process exited without a completed status')
        code = self.check('embedding_before_acoustic')
        if code is None:
            self.update('interrupting_embedding_for_acoustic')
            code = stop_group(embedding, self.grace_seconds)
            if code not in (0, -signal.SIGTERM, -signal.SIGKILL):
                self.state['children']['embedding_before_acoustic'].update(status='failed', exit_code=code)
                raise RuntimeError(f'embedding worker failed during handoff: exit {code}')
            self.state['children']['embedding_before_acoustic'].update(
                status='intentionally_interrupted', exit_code=code,
                reason='acoustic worklists ready; committed embedding parts retained')
            self.update('embedding_checkpoint_handoff')
        else:
            self.completed('embedding_before_acoustic')
        self.start('acoustic_complete', commands['acoustic_complete'])
        self.wait('acoustic_complete')
        status = read(self.work / 'controller_acoustic.json')
        if status.get('status') != 'completed':
            raise RuntimeError('acoustic controller exited without completed status')
        self.start('embedding_after_acoustic', commands['embedding_after_acoustic'])
        self.wait('embedding_after_acoustic')

    def run_locked(self):
        with lock(self.work / 'companion.lock'):
            self.update('starting')
            try:
                self.execute()
            except BaseException as exc:
                self.cleanup()
                self.update('failed', status='failed', error=repr(exc), ended_at=timestamp())
                raise
            else:
                self.cleanup()
                if self.state.get('cleanup_errors'):
                    self.update('failed', status='failed', error='failed to clean child groups', ended_at=timestamp())
                    raise RuntimeError('failed to clean child groups')
                self.update('completed', status='completed', ended_at=timestamp())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--poll-seconds', type=float, default=5)
    parser.add_argument('--terminate-grace-seconds', type=float, default=20)
    args = parser.parse_args()
    if not 0 < args.poll_seconds <= 60 or not 0 < args.terminate_grace_seconds <= 60:
        parser.error('poll and termination grace must be in (0, 60] seconds')
    companion = Companion(poll_seconds=args.poll_seconds, grace_seconds=args.terminate_grace_seconds)

    def terminated(signum, _):
        raise KeyboardInterrupt(f'companion received signal {signum}')

    signal.signal(signal.SIGTERM, terminated)
    signal.signal(signal.SIGINT, terminated)
    try:
        companion.run_locked()
    except BlockingIOError:
        parser.exit(2, 'another GPU companion owns this run; no work started\n')


if __name__ == '__main__':
    main()
