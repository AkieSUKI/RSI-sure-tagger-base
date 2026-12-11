import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from prepare_pool import write_in_embedding_order, digest
from preselect import rank
from rsi_fusion import EXPERTS
from select_rsi_train import iter_jsonl


def save(path, item):
    path.write_text(json.dumps(item))


class TestPreselection(unittest.TestCase):
    def test_real_selector_resumes_and_hands_off_sources_without_text(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp); path=root/'rank.jsonl'; policy=root/'policy.json'
            records=[]
            for cluster in range(2):
                for i in range(3):
                    sid=f'c{cluster}-{i}'
                    records.append(dict(sample_id=sid, cluster=cluster, distances=[0.,1.][::1 if cluster==0 else -1],
                                        split='train', audio='/audio', duration_sec=1.+i, embedding=[float(i),1.],
                                        pcm_float32_sha256=hashlib.sha256(sid.encode()).hexdigest(),
                                        source_manifest='/corpus', merged_shard='/corpus', merged_line=1+cluster*3+i,
                                        source_manifest_sha256='b'*64, reference='sentinel GT',
                                        experts={e:'fresh upstream words' for e in EXPERTS}))
            path.write_text(''.join(json.dumps(row)+'\n' for row in records))
            weights={str(i):{e:0.8 for e in EXPERTS} for i in range(2)}
            save(policy,dict(weights=weights,basis='official_dev_gt'))
            opts=dict(workers=2,batch_size=2,seed=42,k=2,per_cluster=2,rows=6)
            args=(path,policy,root/'round',dict(ranking_sha256=digest(path)))
            picks=rank(*args,**opts)
            actual=list(iter_jsonl(picks))
            self.assertEqual([(x['cluster'],x['selection_rank']) for x in actual],[(0,1),(0,2),(1,1),(1,2)])
            self.assertTrue(all(x['merged_line'] and 'label' not in x and 'rover_proxy' not in x and
                                'reference' not in x and 'experts' not in x for x in actual))
            self.assertEqual(rank(*args,**opts),picks)
            weights['0'][EXPERTS[0]]=0.1
            save(policy,dict(weights=weights,basis='official_dev_gt'))
            with self.assertRaisesRegex(ValueError,'sealed'):
                rank(*args,**opts)

    def test_join_restores_embedding_order_and_rejects_duplicate_address(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            def part(name, keys):
                path=root/name
                with gzip.open(path, 'wt') as output:
                    for i,j in keys:
                        output.write(json.dumps(dict(embedding_ref=dict(part=i, offset=j)))+'\n')
                return path
            a=part('a.gz',[(3,0),(1,0)]); b=part('b.gz',[(1,2),(0,6)]); target=root/'rows.gz'
            write_in_embedding_order([a,b],target,4)
            self.assertEqual([(v['embedding_ref']['part'],v['embedding_ref']['offset']) for v in iter_jsonl(target)],
                             [(0,6),(1,0),(1,2),(3,0)])
            import sqlite3
            with self.assertRaises(sqlite3.IntegrityError):
                write_in_embedding_order([a,a],target,4)


if __name__=='__main__':
    unittest.main()
