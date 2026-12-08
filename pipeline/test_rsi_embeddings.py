import json,tempfile,unittest
from pathlib import Path
import numpy as np
from prepare_rsi_embeddings import encode_manifest,persist_part,fit_projection,unit_rows
from rsi_embeddings import iter_embedding_rows,vector_for,load_catalog,load_part
from run_openasr_candidates_cpu import write_json
class FakeEncoder:
    def encode(self,rows):
        a=np.zeros((len(rows),1024),dtype='f4')
        for i,row in enumerate(rows):a[i,int(row['sample_id'].split('-')[-1])]=1
        return a
class EmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup);self.root=Path(self.temp.name)
        self.manifest=self.root/'source.jsonl';self.manifest.write_text(''.join(json.dumps({'sample_id':f'id-{i}'})+'\n' for i in range(4)))
        self.binding={'scope':'unit','expected_rows':4,'input':'frozen-unit'}
        self.addCleanup(load_catalog.cache_clear);self.addCleanup(load_part.cache_clear)
    def test_complete_order_and_resume(self):
        out=self.root/'embeddings';first=encode_manifest(self.manifest,out,self.binding,FakeEncoder(),2,1)
        second=encode_manifest(self.manifest,out,self.binding,FakeEncoder(),2,1)
        self.assertEqual(first,second)
        rows=list(iter_embedding_rows(out/'catalog.json'))
        self.assertEqual([r['sample_id'] for r in rows],[f'id-{i}' for i in range(4)])
        self.assertEqual(np.argmax(vector_for(rows[-1])),3)
        with self.assertRaisesRegex(ValueError,'ID mismatch'):vector_for(dict(rows[0],sample_id='wrong'))
    def test_corruption_refused_on_resume(self):
        out=self.root/'embeddings';encode_manifest(self.manifest,out,self.binding,FakeEncoder(),2,1)
        (out/'part-000000.f16').write_bytes(b'broken')
        with self.assertRaisesRegex(ValueError,'changed'):encode_manifest(self.manifest,out,self.binding,FakeEncoder(),2,1)
    def test_changed_binding_refused(self):
        out=self.root/'embeddings';encode_manifest(self.manifest,out,self.binding,FakeEncoder(),2,1)
        with self.assertRaisesRegex(ValueError,'contract changed'):encode_manifest(self.manifest,out,dict(self.binding,input='changed'),FakeEncoder(),2,1)
    def test_failed_part_can_resume_without_duplicate_or_missing_ids(self):
        class FailsSecond(FakeEncoder):
            def encode(self,rows):
                if any(r['sample_id']=='id-2' for r in rows):raise RuntimeError('simulated interruption')
                return super().encode(rows)
        out=self.root/'embeddings'
        with self.assertRaisesRegex(RuntimeError,'interruption'):encode_manifest(self.manifest,out,self.binding,FailsSecond(),2,1)
        self.assertEqual(json.loads((out/'state.json').read_text())['rows'],2)
        self.assertFalse((out/'catalog.json').exists())
        encode_manifest(self.manifest,out,self.binding,FakeEncoder(),2,1)
        self.assertEqual([r['sample_id'] for r in iter_embedding_rows(out/'catalog.json')],[f'id-{i}' for i in range(4)])
    def test_zero_nonfinite_rejected(self):
        for a in (np.zeros((1,3)),np.array([[np.nan,1,1]])):
            with self.assertRaises(ValueError):unit_rows(a)
if __name__=='__main__':unittest.main()
