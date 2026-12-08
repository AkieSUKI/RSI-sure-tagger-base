import tempfile
import unittest
from pathlib import Path
from rsi_data import IdentityIndex

class IdentityBatchTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.path=Path(self.tmp.name)/'index.sqlite3'
    def keys(self, name):
        return [('sample_id',IdentityIndex.key(name)),('pcm',IdentityIndex.key('pcm-'+name))]
    def test_legacy_and_batch_identities_survive_reopen(self):
        legacy=IdentityIndex(self.path)
        self.assertIsNone(legacy.remember_keys(self.keys('old')));legacy.close()
        parallel=IdentityIndex(self.path,commit_interval=0);parallel.enable_seen_cache()
        self.assertEqual(parallel.remember_keys(self.keys('old')),'sample_id')
        self.assertIsNone(parallel.remember_keys(self.keys('new')))
        parallel.flush_seen();parallel.db.commit();parallel.db.close()
        serial=IdentityIndex(self.path)
        for name in ('old','new'):self.assertEqual(serial.remember_keys(self.keys(name)),'sample_id')
        serial.close()
    def test_failed_row_does_not_reserve_another_identity(self):
        idx=IdentityIndex(self.path,commit_interval=0);idx.enable_seen_cache()
        idx.remember_keys(self.keys('one'))
        rejected=[self.keys('two')[0],self.keys('one')[1]]
        self.assertEqual(idx.remember_keys(rejected),'pcm')
        self.assertIsNone(idx.remember_keys(self.keys('two')))
        idx.close()
    def test_rollback_discards_flushed_batches_and_allows_replay(self):
        idx=IdentityIndex(self.path,commit_interval=0);idx.enable_seen_cache()
        idx.remember_keys(self.keys('committed'));idx.flush_seen();idx.db.commit()
        idx.db.execute('BEGIN IMMEDIATE');idx.remember_keys(self.keys('unfinished'));idx.flush_seen()
        idx.db.rollback();idx.db.close()
        resumed=IdentityIndex(self.path,commit_interval=0)
        self.assertEqual(resumed.remember_keys(self.keys('committed')),'sample_id')
        self.assertIsNone(resumed.remember_keys(self.keys('unfinished')))
        resumed.close()
    def test_corrupt_batch_is_rejected(self):
        idx=IdentityIndex(self.path)
        idx.db.execute('INSERT INTO seen_batches VALUES(?,?)',('sample_id',b'broken'));idx.db.commit();idx.db.close()
        with self.assertRaisesRegex(ValueError,'invalid checkpoint'):
            IdentityIndex(self.path)

if __name__=='__main__':unittest.main()
