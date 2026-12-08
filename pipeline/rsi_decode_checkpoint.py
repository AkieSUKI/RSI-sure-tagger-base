"""Commit native ASR predictions in bounded, restartable compressed batches."""
from __future__ import annotations

import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path


def digest(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for data in iter(lambda: stream.read(8 << 20), b''):
            value.update(data)
    return value.hexdigest()


def atomic_json(path, value):
    temporary = path.with_name(path.name + '.tmp')
    with temporary.open('w') as stream:
        json.dump(value, stream, separators=(',', ':'), allow_nan=False)
        stream.write('\n'); stream.flush(); os.fsync(stream.fileno())
    temporary.replace(path)


def decode_resumable(rows, predict, output, binding, batch_rows=128, progress=None):
    """Resume only hash-verified committed rows under the identical contract.

    Each gzip member is independently committed before its journal entry.
    Interrupted data/journal tails are discarded; successfully committed
    predictions are never sent through the model again. ``predict`` receives
    one source row and returns its transcription string.
    """
    if batch_rows < 1:
        raise ValueError('decode checkpoint batch_rows must be positive')
    output = Path(output)
    directory = output.with_name(output.name + '.checkpoint')
    directory.mkdir(parents=True, exist_ok=True)
    binding = json.loads(json.dumps(binding, allow_nan=False))
    with (directory / 'lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        contract = directory / 'binding.json'
        if contract.exists():
            if json.loads(contract.read_text()) != binding:
                raise ValueError('decode checkpoint input/model/code contract changed')
        else:
            if output.exists() or (directory / 'predictions.partial').exists():
                raise ValueError('unbound existing decode output')
            atomic_json(contract, binding)
        completed = directory / 'complete.json'
        if completed.exists():
            receipt = json.loads(completed.read_text())
            if digest(output) != receipt['sha256']:
                raise ValueError('completed decode output changed')
            return receipt

        partial = directory / 'predictions.partial'
        # Publishing is a rename followed by the completion receipt. Recover
        # a crash between the two without repeating a single inference.
        data_path = output if output.exists() else partial
        journal = directory / 'commits.jsonl'
        committed_rows = committed_bytes = journal_bytes = 0
        checksum = hashlib.sha256()
        with data_path.open('a+b') as data:
            data.seek(0)
            if journal.exists():
                with journal.open('rb') as history:
                    for line in history:
                        if not line.endswith(b'\n'):
                            break
                        commit = json.loads(line)
                        if (commit['start_row'] != committed_rows or
                                commit['start_byte'] != committed_bytes or
                                commit['rows'] <= 0 or commit['bytes'] <= 0):
                            raise ValueError('decode checkpoint journal has a gap')
                        payload = data.read(commit['bytes'])
                        if len(payload) != commit['bytes'] or hashlib.sha256(payload).hexdigest() != commit['sha256']:
                            raise ValueError('committed decode predictions changed')
                        checksum.update(payload)
                        committed_rows += commit['rows']
                        committed_bytes += commit['bytes']
                        journal_bytes += len(line)
            data.seek(committed_bytes); data.truncate()
            with journal.open('a+b') as history:
                history.truncate(journal_bytes); history.seek(journal_bytes)
                pending = []
                def commit_pending():
                    nonlocal committed_rows, committed_bytes
                    if not pending:
                        return
                    raw = ''.join(json.dumps(row, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n'
                                  for row in pending).encode()
                    payload = gzip.compress(raw, compresslevel=1, mtime=0) if output.suffix == '.gz' else raw
                    data.write(payload); data.flush(); os.fsync(data.fileno())
                    receipt = dict(start_row=committed_rows, rows=len(pending), start_byte=committed_bytes,
                                   bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
                    history.write((json.dumps(receipt, separators=(',', ':')) + '\n').encode())
                    history.flush(); os.fsync(history.fileno())
                    checksum.update(payload)
                    committed_rows += len(pending); committed_bytes += len(payload)
                    pending.clear()
                seen = 0
                if progress:
                    progress({'event': 'decode_resume', 'committed_rows': committed_rows})
                for index, row in enumerate(rows):
                    seen = index + 1
                    if index < committed_rows:
                        continue
                    text = predict(row)
                    if not isinstance(text, str):
                        raise ValueError('native decoder must return a transcription string')
                    pending.append(dict(sample_id=row['sample_id'], prediction=text, status='ok' if text else 'empty'))
                    if len(pending) >= batch_rows:
                        commit_pending()
                    if progress and (index % 100 == 0 or index + 1 == committed_rows):
                        progress({'event': 'decode_progress', 'done': index + 1, 'committed_rows': committed_rows})
                if seen < committed_rows:
                    raise ValueError('decode manifest ends before the committed prediction prefix')
                commit_pending()
        if data_path != output:
            data_path.replace(output)
        receipt = dict(rows=committed_rows, bytes=committed_bytes, sha256=checksum.hexdigest())
        atomic_json(completed, receipt)
        return receipt
