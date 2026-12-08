import json
from pathlib import Path
import sqlite3
import tempfile
import unittest

from rsi_acoustic_map_cache import mapping_workspace


class AcousticMapCacheTests(unittest.TestCase):
    def test_cache_keeps_original_index_and_publishes_parts_on_shared_storage(self):
        with tempfile.TemporaryDirectory() as temporary:
            work = Path(temporary)
            db = sqlite3.connect(work / 'reuse_index.sqlite3')
            db.execute('CREATE TABLE state(key TEXT PRIMARY KEY,value TEXT)')
            binding = {'plan_sha256': 'plan', 'code_sha256': 'code'}
            progress = {'complete': True, 'next_part': 2, 'records_indexed': 3}
            for name, value in [('binding', binding), ('progress', progress)]:
                db.execute('INSERT INTO state VALUES(?,?)', (name, json.dumps(value)))
            db.commit()
            db.close()
            receipt = work / 'reuse_index.done.json'
            receipt.write_text(json.dumps({**binding, **progress}))
            with mapping_workspace(work) as local:
                self.assertNotEqual(local, work)
                self.assertEqual((local / 'reuse_index.sqlite3').read_bytes(), (work / 'reuse_index.sqlite3').read_bytes())
                self.assertEqual((local / 'reuse_index.done.json').read_bytes(), receipt.read_bytes())
                (local / 'candidate_parts/proof').write_text('durable')
            self.assertFalse(local.exists())
            self.assertEqual((work / 'candidate_parts/proof').read_text(), 'durable')
            receipt.write_text(json.dumps({**binding, **progress, 'records_indexed': 4}))
            with self.assertRaisesRegex(ValueError, 'disagrees'):
                with mapping_workspace(work):
                    pass


if __name__ == '__main__':
    unittest.main()
