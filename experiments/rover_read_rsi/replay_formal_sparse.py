"""Offline sparse/all-cached replay using only R1 reference input and genuine prior GPU outputs.

All writable databases, replay hardware fixtures, input copies and publications
live in a temporary directory. Never opens the blind split or submits a GPU job.
"""
import argparse
import json
from pathlib import Path
import shutil
import sqlite3
import tempfile
from types import SimpleNamespace
import numpy as np

import formal_evidence_gang as read
import formal_sonar as sonar
from formal_evidence_layout import cards, dimensions
from formal_evidence_control import verify_publication
from formal_evidence import read_cache
from read_score import audio_key, canonical, run_batch
from rsi_rounds import dump, sha, write_rows


def backup(a,b):
    with sqlite3.connect(a.resolve().as_uri()+'?mode=ro',uri=True) as src, sqlite3.connect(b) as dst:
        src.backup(dst)


def add_guard(out,original):
    guard=json.loads((original/'gpu/node0/summary.json').read_text())
    card=guard['cards'][0]
    guard['cards']=[card]
    guard['offline_fixture']=True
    dump(out/'gpu/node0/summary.json',guard)
    return guard['host'],card['pci']


def replay(official):
    data=official/'data'
    name='reference'
    r=json.loads((data/(name+'.jsonl')).open().readline())
    old={k:json.loads((data/(name+'.'+k+'.jsonl')).open().readline()) for k in ['read','sonar']}
    t=next(s for s in r['texts'].values() if s.strip())
    identity=sonar.binding(official)
    answer={}
    with tempfile.TemporaryDirectory(prefix='formal-score-replay-') as temp:
        root=Path(temp)
        (root/'read_cache').mkdir()
        (root/'read_assets').symlink_to(official/'read_assets',target_is_directory=True)
        (root/'evidence').mkdir()
        shutil.copyfile(official/'evidence/assets.json',root/'evidence/assets.json')
        read_dest=read_cache(root,'cuda')
        backup(read_cache(official,'cuda'),read_dest)
        sp=root/'sonar_portable'
        sp.mkdir()
        for n in ('models.json','cpu_parity.json','anchors.sqlite','features.sqlite'):
            (sp/n).symlink_to(official/'sonar_portable'/n)
        gpu_name='gpu-vectors-'+sonar.text_hash(identity)[:20]+'.sqlite'
        backup(official/'sonar_portable'/gpu_name,sp/gpu_name)
        for mode in ('sparse','cached'):
            for kind in ('read','sonar'):
                src=root/mode/kind/'source'
                src.mkdir(parents=True)
                write_rows(src/(name+'.jsonl'),[r])
                out=src.parent/'producer'
                out.mkdir()
                job='offline-replay' if mode=='sparse' else None
                if mode=='sparse':
                    if kind=='read':
                        with sqlite3.connect(read_dest) as db:
                            key=(audio_key(r),canonical(t))
                            orig,=db.execute('select v from scores where a=? and t=?',key).fetchone()
                            db.execute('delete from scores where a=? and t=?',key)
                    else:
                        key=sonar.cache_key('t',t)
                        with sqlite3.connect(sp/gpu_name) as db:
                            orig,=db.execute('select v from vectors where k=?',(key,)).fetchone()
                            db.execute('delete from vectors where k=?',(key,))
                make=read.plan_read if kind=='read' else sonar.prepare_gpu
                plan=make(root,src,[name],out)
                dump(out/'plan.json',plan)
                assert cards(plan)==int(mode=='sparse') and plan['new_pairs']==int(mode=='sparse'),plan
                claim=out/'submission.json'
                dump(claim,dict(job=job,phase='confirmed' if job else 'cache_only',round=2,stage='formal_'+kind))
                if job:
                    prior=next(p.parent for p in (official/'queue').glob('evidence-'+kind+'-r1-*/submission.json')
                               if json.loads(p.read_text()).get('job') and (p.parent/'gpu/node0/summary.json').is_file())
                    host,pci=add_guard(out,prior)
                    folder=out/'rank0'
                    if kind=='read':
                        with sqlite3.connect(folder/'scores.sqlite') as db:
                            db.execute('insert into scores values(?,?,?)',(*key,orig))
                            tasks=read.read_records(folder/'tasks.jsonl')
                            def never(): raise AssertionError('expected real GPU result from isolated replay cache')
                            rec=run_batch(tasks,SimpleNamespace(workers=1,batch_texts=12,token_budget=3500),db,never)
                            read.save_records(folder/'tasks.read.jsonl',rec)
                        dump(folder/'complete.json',dict(rank=0,precision='fp32',device='offline_fixture',host=host,pci=pci,
                             peak_gpu_allocated_bytes=1,tasks_sha256=sha(folder/'tasks.jsonl'),output_sha256=sha(folder/'tasks.read.jsonl')))
                    else:
                        requests=[json.loads(l) for l in (folder/'sonar_tasks.jsonl').open()]
                        assert [d['key'] for d in requests]==[key]
                        with sqlite3.connect(folder/'gpu.sqlite') as db:
                            db.execute('create table vectors(k text primary key,v blob not null)')
                            db.execute('insert into vectors values(?,?)',(key,orig))
                        # Use an actual R1 same-model parity readout in this temporary fixture.
                        ref=json.loads((prior/'rank0/sonar_complete.json').read_text())
                        dump(folder/'sonar_complete.json',dict(ref,rank=0,rows=1,metrics={'text':ref['metrics']['text']},
                            host=host,pci=pci,task_sha256=sha(folder/'sonar_tasks.jsonl'),output_sha256=sha(folder/'gpu.sqlite')))
                    assert read.guards_ok(out)
                if kind=='sonar':
                    sonar.publish_gpu(root,src,[name],out,2,job)
                elif job:
                    read.publish_read(root,src,[name],out,2,job)
                else:
                    read.publish_cached_read(root,src,[name],out,2,None)
                assert verify_publication(root,src,[name],2,kind,claim)['producer']==('gpu' if job else 'gpu_cache')
                observed=json.loads((src/(name+'.'+kind+'.jsonl')).read_text())
                assert observed==old[kind],(kind,observed,old[kind])
                answer[mode+'_'+kind]=dict(cards=cards(plan),new_items=plan['new_pairs'],matches_real_r1=True)
        # Prove the frozen old eight-rank layout remains readable and controlled.
        old_layout={}
        for kind in ('read','sonar'):
            prior=next(p.parent for p in (official/'queue').glob('evidence-'+kind+'-r1-*/submission.json')
                       if json.loads(p.read_text()).get('job') and (p.parent/'gpu/node0/summary.json').is_file())
            orig=json.loads((prior/'plan.json').read_text())
            assert dimensions(cards(orig))==(2,4) and read.guards_ok(prior)
            old_layout[kind]=cards(orig)
        answer['prior_allocation_verified']=old_layout
    return answer


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',required=True,type=Path)
    a=parser.parse_args()
    print(json.dumps(replay(a.run.resolve()),sort_keys=True,indent=2))
