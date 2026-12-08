#!/usr/bin/env python3
"""Build the unchanged acoustic index locally and publish durable snapshots.

Only committed SQLite states are copied. A snapshot is first backed up on the
local disk, then streamed in large blocks to shared storage and atomically
published. The canonical completion receipt is published only after the final
database snapshot. No acoustic evidence or original index binding is changed.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import time
import uuid

import map_openasr_acoustic as indexer
from prepare_openasr_acoustic_reuse import atomic, lock, read
from rsi_data import digest

ROOT = Path(__file__).resolve().parents[1]
REAL_CONNECT = sqlite3.connect
DATABASE = 'reuse_index.sqlite3'
AUDIT = 'reuse_index.local_snapshot.json'
PENDING = 'reuse_index.local_snapshot.pending.json'


def sync_directory(path):
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def state_value(connection, key):
    row = connection.execute('SELECT value FROM state WHERE key=?', (key,)).fetchone()
    return json.loads(row[0]) if row else None


def verify_database(connection, binding, parts, thorough=False):
    if thorough and connection.execute('PRAGMA quick_check').fetchall() != [('ok',)]:
        raise ValueError('acoustic SQLite database integrity check failed')
    if state_value(connection, 'binding') != binding:
        raise ValueError('reuse index contract changed')
    progress = state_value(connection, 'progress')
    if progress is not None:
        for key in ('next_part', 'records_indexed', 'missing_hash', 'duplicates'):
            if not isinstance(progress.get(key), int) or progress[key] < 0:
                raise ValueError('invalid acoustic index checkpoint')
        if progress['next_part'] > parts or progress['duplicates'] > progress['records_indexed']:
            raise ValueError('acoustic index checkpoint exceeds its input')
        if progress.get('complete') and progress['next_part'] != parts:
            raise ValueError('premature acoustic index completion')
    return progress


def drain_canonical_wal(path):
    """The caller holds the permanent canonical writer lock."""
    if not path.exists():
        if any(Path(str(path) + suffix).exists() for suffix in ('-wal', '-shm')):
            raise ValueError('orphan canonical SQLite sidecar without database')
        return
    connection = REAL_CONNECT(path, timeout=5)
    try:
        row = connection.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()
        if row and row[0] != 0:
            raise RuntimeError('canonical SQLite still has an active reader/writer')
    finally:
        connection.close()
    for suffix in ('-wal', '-shm'):
        sidecar = Path(str(path) + suffix)
        if sidecar.exists():
            # Never replace a database underneath a surviving WAL/shared-memory
            # connection. SQLite normally removes these on the last close.
            raise RuntimeError('canonical SQLite sidecar remains active: ' + str(sidecar))


def recover_pending(work, binding):
    pending = work / PENDING
    if not pending.exists():
        return
    audit = read(pending)
    if audit['binding'] != binding:
        raise ValueError('pending acoustic snapshot belongs to another contract')
    name = audit['temporary']
    if Path(name).name != name or not name.startswith(DATABASE + '.') or not name.endswith('.snapshot.tmp'):
        raise ValueError('invalid pending snapshot filename')
    canonical = work / DATABASE
    current = digest(canonical) if canonical.exists() else None
    if current != audit['sha256']:
        if current != audit['previous_sha256']:
            raise ValueError('canonical index changed during interrupted snapshot publication')
        staged = work / name
        if not staged.exists() or digest(staged) != audit['sha256']:
            raise ValueError('pending acoustic snapshot is missing or corrupt')
        staged.replace(canonical)
        sync_directory(work)
    atomic(work / AUDIT, audit)
    sync_directory(work)
    pending.unlink()
    sync_directory(work)


def copy_snapshot(source, temporary):
    """One sequential pass computes the checksum while writing shared storage."""
    checksum = hashlib.sha256()
    with source.open('rb') as incoming, temporary.open('xb') as outgoing:
        for block in iter(lambda: incoming.read(8 << 20), b''):
            outgoing.write(block)
            checksum.update(block)
        outgoing.flush()
        os.fsync(outgoing.fileno())
    return checksum.hexdigest()


class SnapshotPublisher:
    def __init__(self, work, local, binding, parts, seconds, clock=time.monotonic, previous_sha256=None):
        self.work, self.local, self.binding, self.parts = work, local, binding, parts
        self.seconds, self.clock = seconds, clock
        self.last = clock()
        canonical = work / DATABASE
        self.previous_sha256 = previous_sha256
        if canonical.exists() and previous_sha256 is None:
            self.previous_sha256 = digest(canonical)

    def after_commit(self, connection):
        progress = state_value(connection, 'progress')
        if progress is None:
            return
        if progress.get('complete') or self.clock() - self.last >= self.seconds:
            self.publish(connection)
            self.last = self.clock()

    def publish(self, connection):
        if connection.in_transaction:
            raise RuntimeError('cannot snapshot an uncommitted acoustic transaction')
        progress = verify_database(connection, self.binding, self.parts)
        local_snapshot = self.local / ('snapshot-' + uuid.uuid4().hex + '.sqlite3')
        remote = self.work / (DATABASE + '.' + uuid.uuid4().hex + '.snapshot.tmp')
        destination = REAL_CONNECT(local_snapshot)
        try:
            connection.backup(destination)
            # Make this a self-contained database, with no WAL sidecar to copy.
            destination.execute('PRAGMA journal_mode=DELETE')
            if verify_database(destination, self.binding, self.parts) != progress:
                raise ValueError('snapshot checkpoint differs from committed source')
        finally:
            destination.close()
        try:
            checksum = copy_snapshot(local_snapshot, remote)
            audit = dict(version=1, binding=self.binding, progress=progress,
                         sha256=checksum, previous_sha256=self.previous_sha256,
                         bytes=remote.stat().st_size, temporary=remote.name,
                         driver_sha256=digest(Path(__file__)),
                         published_at=datetime.datetime.now(datetime.timezone.utc).isoformat())
            # Recover either side of the database/audit atomic publication on
            # restart. An interrupted copy never replaces the prior database.
            atomic(self.work / PENDING, audit)
            sync_directory(self.work)
            remote.replace(self.work / DATABASE)
            sync_directory(self.work)
            atomic(self.work / AUDIT, audit)
            sync_directory(self.work)
            (self.work / PENDING).unlink()
            sync_directory(self.work)
            self.previous_sha256 = checksum
            print(json.dumps(dict(event='acoustic_index_snapshot', **audit)), flush=True)
        finally:
            local_snapshot.unlink(missing_ok=True)
            # A fully staged pending snapshot is retained for restart recovery.
            if not (self.work / PENDING).exists():
                remote.unlink(missing_ok=True)


class SnapshotConnection(sqlite3.Connection):
    publisher = None

    def commit(self):
        super().commit()
        if self.publisher is not None:
            self.publisher.after_commit(self)


@contextlib.contextmanager
def snapshot_connections(publisher):
    """Preserve the original connect schema/PRAGMAs; intercept only commit."""
    original = indexer.connect

    def factory(*args, **kwargs):
        kwargs['factory'] = SnapshotConnection
        connection = REAL_CONNECT(*args, **kwargs)
        connection.publisher = publisher
        return connection

    def connect(*args, **kwargs):
        # The indexer is single threaded. Scope the module-level factory change
        # to construction; backup/publication always uses captured REAL_CONNECT.
        saved = sqlite3.connect
        sqlite3.connect = factory
        try:
            return original(*args, **kwargs)
        finally:
            sqlite3.connect = saved

    indexer.connect = connect
    try:
        yield
    finally:
        indexer.connect = original


def run(work_dir, snapshot_seconds=60, local_root=None, clock=time.monotonic):
    if snapshot_seconds < 60:
        raise ValueError('snapshot interval must be at least 60 seconds')
    work = Path(work_dir).resolve()
    plan = read(work / 'reuse_plan.json')
    binding = dict(plan_sha256=digest(work / 'reuse_plan.json'),
                   code_sha256=digest(Path(indexer.__file__)))
    parts = len(plan['selected_chunks'])
    with lock(work / 'reuse_index.lock'):
        canonical = work / DATABASE
        drain_canonical_wal(canonical)
        recover_pending(work, binding)
        audit_path = work / AUDIT
        if audit_path.exists():
            audit = read(audit_path)
            if audit['binding'] != binding or not canonical.exists():
                raise ValueError('durable acoustic snapshot checksum/binding changed')
        with tempfile.TemporaryDirectory(prefix='rsi-acoustic-index-', dir=local_root) as temporary:
            local = Path(temporary)
            (local / 'reuse_plan.json').symlink_to(work / 'reuse_plan.json')
            (local / 'reuse_parts').symlink_to(work / 'reuse_parts', target_is_directory=True)
            previous_sha256 = None
            if canonical.exists():
                # The canonical writer is locked and its WAL is fully drained.
                # Copy the closed database sequentially, then perform SQLite
                # integrity checks locally, avoiding remote page-at-a-time IO.
                previous_sha256 = copy_snapshot(canonical, local / DATABASE)
                if audit_path.exists() and read(audit_path)['sha256'] != previous_sha256:
                    raise ValueError('durable acoustic snapshot checksum/binding changed')
                source = REAL_CONNECT(local / DATABASE)
                try:
                    progress = verify_database(source, binding, parts, thorough=True)
                    if audit_path.exists() and read(audit_path)['progress'] != progress:
                        raise ValueError('durable acoustic snapshot checkpoint changed')
                finally:
                    source.close()
            publisher = SnapshotPublisher(work, local, binding, parts, snapshot_seconds, clock, previous_sha256)
            with snapshot_connections(publisher):
                indexer.index(argparse.Namespace(work_dir=local))
            done = read(local / 'reuse_index.done.json')
            audit = read(audit_path)
            if done != dict(binding, **audit['progress']) or not done.get('complete'):
                raise ValueError('final acoustic receipt differs from durable snapshot')
            atomic(work / 'reuse_index.done.json', done)
            sync_directory(work)
            return done


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work-dir', type=Path, default=ROOT / 'runs/openasr_rsi_v2/acoustic')
    parser.add_argument('--snapshot-seconds', type=float, default=60)
    parser.add_argument('--local-root', type=Path, default=Path('/tmp'))
    args = parser.parse_args()
    if args.snapshot_seconds < 60:
        parser.error('snapshot interval must be at least 60 seconds')
    run(args.work_dir, args.snapshot_seconds, args.local_root)


if __name__ == '__main__':
    main()
