import gzip,json,tempfile,unittest
from pathlib import Path
import numpy as np
from prepare_reuse_only_training import pack,subset_parts
from rsi_data import digest
from rsi_embeddings import iter_embedding_rows,vector_for,load_catalog,load_part

class ReuseTrainingTests(unittest.TestCase):
    def tearDown(self):
        load_catalog.cache_clear();load_part.cache_clear()
    def test_lossless_archive_and_corruption_detection(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);source=root/'in';source.write_bytes(b'{"sample_id":"a"}\n'*100)
            dest=root/'out.gz';proof=pack(source,dest,digest(source))
            self.assertEqual(gzip.decompress(dest.read_bytes()),source.read_bytes())
            self.assertTrue(proof['verified_lossless'])
            dest.write_bytes(b'bad')
            with self.assertRaisesRegex(ValueError,'changed'):pack(source,dest,digest(source))
    def test_subset_reuses_whole_parts_and_copies_only_partial_parts(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);parts=[]
            for i,ids in enumerate((['a','b'],['c','d'])):
                vectors=root/f'{i}.f16';names=root/f'{i}.ids.gz'
                np.asarray([[1,i],[0,1]],dtype='<f2').tofile(vectors)
                names.write_bytes(gzip.compress(''.join(json.dumps(s)+'\n' for s in ids).encode()))
                parts.append(dict(start=i*2,rows=2,vectors=vectors.name,ids=names.name,
                                  vectors_sha256=digest(vectors),ids_sha256=digest(names)))
            catalog=root/'catalog.json';catalog.write_text(json.dumps(dict(format='rsi_audio_embeddings_v1',status='complete',
                         rows=4,dimension=2,dtype='<f2',parts=parts,binding={})))
            manifest=root/'subset.jsonl';manifest.write_text(''.join(json.dumps({'sample_id':sid})+'\n' for sid in ['a','b','d']))
            output=root/'out';result=subset_parts(catalog,np.array([0,1,3],dtype='<u8'),output,manifest,digest(manifest))
            self.assertEqual(result['rows'],3)
            self.assertEqual(Path(result['parts'][0]['vectors']),root/'0.f16')
            rows=list(iter_embedding_rows(output/'catalog.json'))
            self.assertEqual([r['sample_id'] for r in rows],['a','b','d'])
            np.testing.assert_array_equal(vector_for(rows[2]),[0,1])
            manifest.write_text('{"sample_id":"wrong"}\n')
            with self.assertRaisesRegex(ValueError,'IDs/order'):subset_parts(catalog,np.array([0],dtype='<u8'),root/'bad',manifest,digest(manifest))

if __name__=='__main__':unittest.main()
