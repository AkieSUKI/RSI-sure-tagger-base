import argparse
import contextlib
import gzip
import io
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
import zlib

import map_openasr_acoustic as indexer
import run_local_acoustic_index as local
from openasr_acoustic import compact_labels
from prepare_openasr_acoustic_reuse import atomic, read
from rsi_data import digest
from test_openasr_acoustic import labels


class AdvancingClock:
    def __init__(self):
        self.value = -61

    def __call__(self):
        self.value += 61
        return self.value


def fixture(work):
    work.mkdir()
    parts = work / 'reuse_parts'
    parts.mkdir()

    def evidence(key, source_row, rt60=.3):
        value = compact_labels(labels())
        value['pcm_float32_sha256'] = key * 64 if key else None
        value['tags']['room_acoustic']['rt60_sec'] = rt60
        value['source_row'] = source_row
        return value

    chunks = [[evidence('a', 1)], [evidence('a', 2, .9), evidence('b', 3)],
              [evidence('b', 4), evidence(None, 5)], [evidence('c', 6)]]
    atomic(work / 'reuse_plan.json', {'selected_chunks': [{} for _ in chunks]})
    for i, rows in enumerate(chunks):
        path = parts / f'{i:06d}.jsonl.gz'
        content = ''.join(json.dumps(row) + '\n' for row in rows).encode()
        path.write_bytes(gzip.compress(content, mtime=0))
        atomic(path.with_suffix('.done.json'), {'rows': len(rows), 'output_sha256': digest(path),
                                               'plan_sha256': digest(work / 'reuse_plan.json')})


def database_state(work):
    path = work / local.DATABASE
    connection = sqlite3.connect(path.resolve().as_uri() + '?mode=ro', uri=True)
    try:
        values = connection.execute('SELECT key,value FROM evidence ORDER BY key').fetchall()
        state = dict(connection.execute('SELECT key,value FROM state ORDER BY key').fetchall())
        return values, {key: json.loads(value) for key, value in state.items()}
    finally:
        connection.close()


class LocalAcousticIndexTests(unittest.TestCase):
    def run_local(self, work):
        with contextlib.redirect_stdout(io.StringIO()):
            return local.run(work, snapshot_seconds=60, clock=AdvancingClock())

    def interrupt_after_first_part(self, work):
        original = indexer.read

        def fail(path):
            if Path(path).name == '000001.jsonl.done.json':
                raise RuntimeError('injected input failure after durable first part')
            return original(path)

        with mock.patch.object(indexer, 'read', side_effect=fail):
            with self.assertRaisesRegex(RuntimeError, 'injected input failure'):
                self.run_local(work)

    def test_equal_to_legacy_with_duplicate_conflicts_and_missing_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            old, new = root / 'legacy', root / 'local'
            fixture(old)
            fixture(new)
            with contextlib.redirect_stdout(io.StringIO()):
                indexer.index(argparse.Namespace(work_dir=old))
            self.run_local(new)
            self.assertEqual(database_state(old), database_state(new))
            values, state = database_state(new)
            conflict = json.loads(zlib.decompress(values[0][1]))
            self.assertEqual(conflict['conflicting_models'], ['recrir'])
            self.assertIn('recrir', conflict['missing_models'])
            self.assertEqual(state['progress']['duplicates'], 2)
            self.assertEqual(state['progress']['missing_hash'], 1)
            self.assertEqual(read(old / 'reuse_index.done.json'), read(new / 'reuse_index.done.json'))
            self.assertEqual(read(new / local.AUDIT)['sha256'], digest(new / local.DATABASE))

    def test_resume_uses_committed_durable_intermediate(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary) / 'work'
            fixture(work)
            self.interrupt_after_first_part(work)
            self.assertEqual(database_state(work)[1]['progress']['next_part'], 1)
            self.assertFalse((work / 'reuse_index.done.json').exists())
            result = self.run_local(work)
            self.assertTrue(result['complete'])
            self.assertEqual(result['records_indexed'], 5)
            self.assertEqual(result['duplicates'], 2)
            self.assertEqual(len(database_state(work)[0]), 3)

    def test_backup_failure_keeps_previous_database_and_audit(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary) / 'work'
            fixture(work)
            self.interrupt_after_first_part(work)
            before = digest(work / local.DATABASE)
            audit = (work / local.AUDIT).read_bytes()
            with mock.patch.object(local.SnapshotConnection, 'backup', side_effect=RuntimeError('injected backup failure')):
                with self.assertRaisesRegex(RuntimeError, 'injected backup failure'):
                    self.run_local(work)
            self.assertEqual(digest(work / local.DATABASE), before)
            self.assertEqual((work / local.AUDIT).read_bytes(), audit)
            self.assertFalse((work / 'reuse_index.done.json').exists())
            self.assertTrue(self.run_local(work)['complete'])

    def test_recovers_crash_between_database_and_audit_publication(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary) / 'work'
            fixture(work)
            original = local.atomic

            def fail_audit(path, value):
                if Path(path).name == local.AUDIT:
                    raise RuntimeError('injected audit publication failure')
                return original(path, value)

            with mock.patch.object(local, 'atomic', side_effect=fail_audit):
                with self.assertRaisesRegex(RuntimeError, 'injected audit publication failure'):
                    self.run_local(work)
            self.assertTrue((work / local.PENDING).exists())
            self.assertFalse((work / 'reuse_index.done.json').exists())
            self.assertTrue(self.run_local(work)['complete'])
            self.assertFalse((work / local.PENDING).exists())
            self.assertEqual(read(work / local.AUDIT)['sha256'], digest(work / local.DATABASE))

    def test_final_backup_failure_never_publishes_completion_receipt(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary) / 'work'
            fixture(work)
            original = local.SnapshotConnection.backup

            def backup(connection, destination, *args, **kwargs):
                if local.state_value(connection, 'progress').get('complete'):
                    raise RuntimeError('injected final backup failure')
                return original(connection, destination, *args, **kwargs)

            with mock.patch.object(local.SnapshotConnection, 'backup', backup):
                with self.assertRaisesRegex(RuntimeError, 'injected final backup failure'):
                    self.run_local(work)
            self.assertFalse((work / 'reuse_index.done.json').exists())
            self.assertFalse(database_state(work)[1]['progress'].get('complete', False))
            self.assertTrue(self.run_local(work)['complete'])

    def test_valid_sqlite_tampering_is_rejected_by_snapshot_hash(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary) / 'work'
            fixture(work)
            self.interrupt_after_first_part(work)
            connection = sqlite3.connect(work / local.DATABASE)
            connection.execute('DELETE FROM evidence')
            connection.commit()
            connection.close()
            with self.assertRaisesRegex(ValueError, 'checksum/binding changed'):
                self.run_local(work)

    def test_legacy_binding_and_corrupted_database_are_rejected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            work = root / 'binding'
            fixture(work)
            connection = indexer.connect(work / local.DATABASE)
            connection.execute("INSERT INTO state VALUES('binding',?)", (json.dumps({'wrong': 'contract'}),))
            connection.commit()
            connection.close()
            with self.assertRaisesRegex(ValueError, 'contract changed'):
                self.run_local(work)
            broken = root / 'broken'
            fixture(broken)
            (broken / local.DATABASE).write_bytes(b'not a database')
            with self.assertRaises(sqlite3.DatabaseError):
                self.run_local(broken)

    def test_imports_committed_legacy_wal_after_abrupt_process_exit(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary) / 'work'
            fixture(work)
            program = '''
import gzip,json,os,sys
from pathlib import Path
import map_openasr_acoustic as m
from rsi_data import digest
w=Path(sys.argv[1]);db=m.connect(w/'reuse_index.sqlite3')
binding={'plan_sha256':digest(w/'reuse_plan.json'),'code_sha256':digest(Path(m.__file__))}
row=json.loads(gzip.open(w/'reuse_parts/000000.jsonl.gz','rt').read())
row['evidence_refs']=['0:'+str(row.pop('source_row'))]
db.execute('INSERT INTO evidence VALUES(?,?)',(bytes.fromhex(row['pcm_float32_sha256']),m.payload(row)))
db.execute('INSERT INTO state VALUES(?,?)',('binding',json.dumps(binding)))
db.execute('INSERT INTO state VALUES(?,?)',('progress',json.dumps({'next_part':1,'records_indexed':1,'missing_hash':0,'duplicates':0})))
db.commit()
os._exit(0)
'''
            subprocess.run([sys.executable, '-c', program, str(work)], check=True)
            self.assertTrue(Path(str(work / local.DATABASE) + '-wal').exists())
            result = self.run_local(work)
            self.assertEqual(result['records_indexed'], 5)
            self.assertEqual(result['duplicates'], 2)
            self.assertEqual(len(database_state(work)[0]), 3)


if __name__ == '__main__':
    unittest.main()
