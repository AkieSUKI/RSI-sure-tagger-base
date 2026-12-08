"""Read the completed acoustic index locally while publishing durable map parts."""
import contextlib
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile

from prepare_openasr_acoustic_reuse import lock


@contextlib.contextmanager
def mapping_workspace(work, scratch_root='/tmp'):
    work = Path(work).resolve()
    with tempfile.TemporaryDirectory(prefix='rsi-acoustic-map-', dir=scratch_root) as temporary:
        local = Path(temporary)
        with lock(work / 'reuse_index.lock'):
            receipt_bytes = (work / 'reuse_index.done.json').read_bytes()
            receipt = json.loads(receipt_bytes)
            if receipt.get('complete') is not True:
                raise ValueError('cannot cache an incomplete acoustic index')
            source = work / 'reuse_index.sqlite3'
            # A completed legacy writer may have left a WAL. Fold it into the
            # main file while holding the same exclusive producer lock.
            db = sqlite3.connect(source)
            try:
                checkpoint = db.execute('PRAGMA wal_checkpoint(TRUNCATE)').fetchone()
                if checkpoint[0]:
                    raise RuntimeError('acoustic index still has a busy writer')
            finally:
                db.close()
            checksum = hashlib.sha256()
            target = local / source.name
            with source.open('rb') as stream, target.open('wb') as out:
                for chunk in iter(lambda: stream.read(8 << 20), b''):
                    out.write(chunk)
                    checksum.update(chunk)
            copied = hashlib.sha256()
            with target.open('rb') as stream:
                for chunk in iter(lambda: stream.read(8 << 20), b''):
                    copied.update(chunk)
            if copied.digest() != checksum.digest():
                raise ValueError('node-local index cache checksum mismatch')
            db = sqlite3.connect(target.as_uri() + '?mode=ro', uri=True)
            try:
                progress = json.loads(db.execute("SELECT value FROM state WHERE key='progress'").fetchone()[0])
                binding = json.loads(db.execute("SELECT value FROM state WHERE key='binding'").fetchone()[0])
            finally:
                db.close()
            if any(receipt.get(key) != value for key, value in {**binding, **progress}.items()):
                raise ValueError('cached index disagrees with its completed receipt')
            if progress.get('complete') is not True:
                raise ValueError('cached index is not complete')
            (local / 'reuse_index.done.json').write_bytes(receipt_bytes)
        # Only the large read-only DB lives locally. Every map output and lock
        # remains in the shared canonical directory for crash-safe recovery.
        parts = work / 'candidate_parts'
        parts.mkdir(exist_ok=True)
        (local / 'candidate_parts').symlink_to(parts, target_is_directory=True)
        yield local
