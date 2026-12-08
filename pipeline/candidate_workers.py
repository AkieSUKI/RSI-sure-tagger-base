"""Bounded CPU shard preparation for the resumable candidate builder.

Workers never write the coordinator's SQLite database or public artifacts.
Each result is a private spool of pre-serialized rows and pre-hashed identity
keys; global deduplication still happens in source order in the coordinator.
"""
from __future__ import annotations

import collections
import concurrent.futures
import contextlib
import ctypes
import json
import multiprocessing
import os
from pathlib import Path
import pickle
import signal
import sqlite3
import tempfile

from rsi_data import (HASH_KEYS, IdentityIndex, digest, groups, identity_keys,
                      iter_rows, json_line, operational_candidate, source_paths)

_BANNED = {}


def initialize_worker(database, parent_pid):
    # spawn gives workers no inherited file locks or SQLite connection. On
    # Linux, also stop orphan workers if the coordinator is SIGKILLed.
    if os.name == 'posix':
        try:
            libc = ctypes.CDLL(None, use_errno=True)
            if libc.prctl(1, signal.SIGTERM, 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
                raise OSError(ctypes.get_errno(), 'prctl(PR_SET_PDEATHSIG)')
        except AttributeError:
            pass
        if os.getppid() != parent_pid:
            os.kill(os.getpid(), signal.SIGTERM)
    global _BANNED
    connection = sqlite3.connect(Path(database).resolve().as_uri() + '?mode=ro', uri=True)
    try:
        _BANNED = {(kind, bytes(key)): origin for kind, key, origin in connection.execute('SELECT kind,key,origin FROM banned')}
    finally:
        connection.close()


def dedup_keys(row):
    values = [('sample_id', str(row['sample_id'])),
              ('segment', json.dumps([sorted(source_paths(row)), row.get('start_sample_16k'),
                                      row.get('end_sample_16k')], separators=(',', ':')))]
    values += [('pcm', str(row[key])) for key in HASH_KEYS if row.get(key)]
    return [(kind, IdentityIndex.key(value)) for kind, value in values]


def prepare_shard(path_string, expected_hash, source_hash, max_duration, spool_path):
    path = Path(path_string)
    actual_hash = digest(path)
    if actual_hash != expected_hash:
        raise ValueError(f'official source shard changed: {path}')
    counts = collections.Counter()
    emitted = 0
    with open(spool_path, 'wb') as spool:
        for number, source in enumerate(iter_rows(path), 1):
            counts['source_rows_scanned'] += 1
            text = source.get('text')
            if not isinstance(text, str) or not text.strip():
                counts['excluded_empty_official_text'] += 1
                continue
            row = operational_candidate(source, path, actual_hash, source_hash, number)
            if row['duration_sec'] > max_duration:
                counts['excluded_over_max_duration'] += 1
                continue
            overlap = None
            for kind, value in identity_keys(source):
                origin = _BANNED.get((kind, IdentityIndex.key(value)))
                if origin is not None:
                    overlap = kind, origin
                    break
            if overlap:
                counts[f'excluded_{overlap[1]}_{overlap[0]}'] += 1
                continue
            annotation = {
                'sample_id': row['sample_id'], 'text': text, 'text_sha256': source.get('text_sha256'),
                'source_manifest': row['source_manifest'], 'source_manifest_sha256': actual_hash,
                'source_receipt_sha256': source_hash, 'source_record_index': number,
                'official_split': row['official_split'], 'role': 'provenance_only_never_RSI_training_target',
            }
            record = (json_line(row).encode(), json_line(annotation).encode(), dedup_keys(row), row['family'],
                      (int('cluster' not in row or 'distances' not in row),
                       int('embedding' not in row and 'audio_embedding' not in row), int(not groups(row))))
            pickle.dump(record, spool, protocol=pickle.HIGHEST_PROTOCOL)
            emitted += 1
    return {'path': str(path), 'spool': str(spool_path), 'counts': dict(counts),
            'rows': emitted, 'sha256': actual_hash, 'worker_pid': os.getpid()}


def read_spool(result):
    # Spools are internal files written solely by our spawned workers; they
    # are never accepted as caller-provided pickle input.
    with open(result['spool'], 'rb') as stream:
        for _ in range(result['rows']):
            yield pickle.load(stream)
        if stream.read(1):
            raise ValueError('worker spool contains extra records')


@contextlib.contextmanager
def parallel_shards(paths, hashes, start, source_hash, max_duration, workers, database, work):
    # At most workers+1 shards are submitted, regardless of total pool size.
    # A private directory prevents stale spools from another run being reused.
    with tempfile.TemporaryDirectory(prefix='workers-', dir=work) as directory:
        executor = concurrent.futures.ProcessPoolExecutor(
            max_workers=workers, mp_context=multiprocessing.get_context('spawn'),
            initializer=initialize_worker, initargs=(str(database), os.getpid()))
        pending = {}
        next_submit = start
        failed = True

        def submit():
            nonlocal next_submit
            if next_submit < len(paths):
                i = next_submit
                pending[i] = executor.submit(prepare_shard, str(paths[i]), hashes[i], source_hash,
                                             max_duration, str(Path(directory) / f'{i:06d}.pickle'))
                next_submit += 1

        def results():
            for i in range(start, len(paths)):
                result = pending.pop(i).result()
                yield i, result
                Path(result['spool']).unlink()
                submit()

        try:
            for _ in range(min(workers + 1, len(paths) - start)):
                submit()
            yield results()
            failed = False
        finally:
            if failed:
                # Python 3.10 lacks terminate_workers(); retain process handles
                # until shutdown so exceptions do not wait for whole shards.
                processes = list((getattr(executor, '_processes', None) or {}).values())
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                for process in processes:
                    process.join(timeout=2)
                    if process.is_alive():
                        process.kill()
            executor.shutdown(wait=True, cancel_futures=True)
