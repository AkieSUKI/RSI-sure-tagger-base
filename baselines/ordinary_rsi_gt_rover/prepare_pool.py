"""Rebuild the ranking inputs from published train audio metadata and original corpus evidence.
No RSI prediction, route, selection, teacher sidecar, adapter or ROVER text is an input.
"""
import bisect
import concurrent.futures
from collections import Counter, defaultdict
import contextlib
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import sys
import tempfile
import time

ROOT=Path('/hpc_stor01/home/huifei.wang_sx/RSI-sure-tagger-base')
UP=ROOT/'runs/openasr_rsi_upstream_train_v1'
POOL=UP/'upstream_teachers/stratified_1m'
FULL=UP/'upstream_teachers'
SOURCES=Path('/aistor/hpc_stor01/home/tao.liu01/codes/asr/sure-tagger/workspace/runs/rover_full_training_20261031/source_tasks.json')
ACOUSTIC=ROOT/'runs/openasr_rsi_v2/acoustic/reuse_plan.json'
RUN=ROOT/'runs/ordinary_rsi_gt_rover_fresh_20261211'
STORE=RUN/'inputs/ranking'
sys.path.insert(0,str(ROOT/'pipeline'))
from rsi_data import digest
from rsi_fusion import EXPERTS

def check(v,msg):
    if not v: raise ValueError(msg)
def dump(v):
    return json.dumps(v,ensure_ascii=False,separators=(',',':'),allow_nan=False)+'\n'
def read(p):
    return json.loads(Path(p).read_bytes())
def atomic(p,data):
    tmp=p.with_name(p.name+'.tmp');tmp.write_text(dump(data));os.replace(tmp,p)
def records(p):
    with gzip.open(p,'rt') as f:yield from map(json.loads,f)

def progress(stage, **kwargs):
    print(dump(dict(stage=stage,utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**kwargs)).strip(),flush=True)

def pointers(out):
    import itertools
    m=read(POOL/'subset_receipt.json')
    files={'candidates':POOL/'train_candidates_1m.jsonl.gz','assignments':POOL/'train_assignments_1m.jsonl.gz'}
    for k,p in files.items(): check(m['artifacts'][k]['sha256']==digest(p),'filtered pool binding '+k)
    catalog=FULL/'embeddings/train/catalog.json'; cat=read(catalog);starts=[p['start'] for p in cat['parts']]
    full_assign=FULL/'train_assignments.jsonl.gz'
    pool_rows=iter(zip(records(files['candidates']),records(files['assignments']),strict=True))
    tasks=json.loads(SOURCES.read_bytes());chunks=read(ACOUSTIC)['selected_chunks']
    grouped=defaultdict(int)
    with contextlib.ExitStack() as stack:
        selected=next(pool_rows);writers={};seen=0;full_n=0
        for pos,row in enumerate(records(full_assign)):
            full_n+=1
            if full_n%1_000_000==0:progress('pointer_index',full_rows=full_n,selected_rows=seen)
            if selected is None or selected[0]['sample_id']!=row['sample_id']:continue
            a,b=selected;sid=a['sample_id'];pcm=a['pcm_float32_sha256']
            check(sid==b['sample_id'] and pcm==b['pcm_float32_sha256']==row['pcm_float32_sha256'],'pointer PCM: '+sid)
            # These are *acoustic* source addresses. We dereference the physical upstream
            # archive ourselves to read raw "asr"; its precomputed ROVER field is ignored.
            x=str(row['acoustic_evidence_refs'][0]); chunk_id,idx=map(int,x.split(':'));ch=chunks[chunk_id];tid=ch['task']
            check(ch['source_task_sha256']==tasks[tid]['task_sha256'] and any(lo<=idx-ch['source_row_start']<hi for lo,hi in ch['selected_ranges']),'acoustic lookup')
            part=bisect.bisect_right(starts,pos)-1;offset=pos-starts[part]
            check(0<=offset<cat['parts'][part]['rows'], 'embedding bounds')
            if tid not in writers: writers[tid]=stack.enter_context(gzip.open(out/f'ptr-{tid:06d}.jsonl.gz','wt',compresslevel=1))
            # No references/text at this stage. Preserve supervised shard keys (used only after selection).
            a.update(cluster=b['cluster'],distances=b['distances'],margin=b.get('margin'),support=b.get('support'),
                     embedding_ref={'catalog':str(catalog.resolve()),'part':part,'offset':offset})
            writers[tid].write(dump([idx,a]));grouped[tid]+=1;seen+=1
            selected=next(pool_rows,None)
        check(full_n==cat['rows'] and seen==m['rows']==960421 and selected is None,'full filtered pool or embedding coverage')
    rec=dict(rows=seen,manifest_sha256=m['artifacts']['candidates']['sha256'],assignments_sha256=m['artifacts']['assignments']['sha256'],
             source_tasks_sha256=digest(SOURCES),acoustic_locator_sha256=digest(ACOUSTIC),catalog_sha256=digest(catalog),
             full_acoustic_assignments_sha256=digest(full_assign),by_task=dict(sorted(grouped.items())))
    atomic(out/'pointers.json',rec);return rec

def direct_source(job):
    import tarfile
    task,tid,work=job
    ptr=defaultdict(list)
    for i,a in records(work/f'ptr-{tid:06d}.jsonl.gz'):ptr[i].append(a)
    final=work/f'raw-{tid:06d}.jsonl.gz';receipt=work/f'raw-{tid:06d}.json'
    ptr_hash=digest(work/f'ptr-{tid:06d}.jsonl.gz');producer=digest(Path(__file__))
    if receipt.exists():
        rr=read(receipt);check(digest(final)==rr['sha256'] and rr['task_sha256']==task['task_sha256']
                               and rr['pointer_sha256']==ptr_hash and rr['producer_sha256']==producer,
                               'source partition changed');return rr
    n=0;ix=0;tmp=final.with_name(final.name+'.tmp')
    with gzip.open(tmp,'wt',compresslevel=1) as w:
        def consume(f,size):
            nonlocal ix,n
            local=0
            for line in f:
                if not line.strip():continue
                if ix in ptr:
                    r=json.loads(line);asr=r.get('asr',{});st=r.get('asr_status',{})
                    pcm=(r.get('audio_source') or {}).get('pcm_float32_sha256') or (r.get('source') or {}).get('pcm_float32_sha256') or r.get('pcm_float32_sha256')
                    check(all(isinstance(asr.get(e),str) and st.get(e) in ('ok','empty') for e in EXPERTS),'upstream label completeness')
                    for a in ptr.pop(ix):
                        check(pcm==a['pcm_float32_sha256'],'upstream audio identity')
                        check(abs(float(r['duration_sec'])-a['duration_sec']) <= 0.01
                              and all(st[e]!='empty' or not asr[e].strip() for e in EXPERTS),'upstream span/status')
                        a.update(experts={e:asr[e] for e in EXPERTS},expert_status={e:st[e] for e in EXPERTS})
                        w.write(dump(a));n+=1
                ix+=1;local+=1
            check(local==size,'source member row coverage')
        for source in ([task] if task['kind']=='tar' else task['files']):
            p=Path(source['path']);check(p.stat().st_size==source['bytes'] and digest(p)==source['sha256'],'physical source changed '+str(p))
            if task['kind']=='tar':
                with tarfile.open(p,'r|',bufsize=1024*1024) as archive:
                    seen=set()
                    for member in archive:
                        if not (member.name.startswith('merged/') and member.name.endswith('.jsonl.gz')):continue
                        check(member.name not in seen and member.name in task['members'],'duplicate or unknown archive member');seen.add(member.name)
                        with archive.extractfile(member) as plain,gzip.GzipFile(fileobj=plain) as f:consume(f,task['members'][member.name])
                    check(seen==set(task['members']),'missing archive member')
            else:
                with gzip.open(p,'rb') as f:consume(f,source['records'])
    check(ix==task['records'] and not ptr,'source task coverage')
    os.replace(tmp,final);rec=dict(task=tid,rows=n,task_sha256=task['task_sha256'],pointer_sha256=ptr_hash,producer_sha256=producer,
                                   sha256=digest(final));atomic(receipt,rec);return rec


def source_binding():
    return {name:digest(path) for name,path in
            [('source_tasks_sha256',SOURCES),('acoustic_locator_sha256',ACOUSTIC),
             ('catalog_sha256',FULL/'embeddings/train/catalog.json'),
             ('full_acoustic_assignments_sha256',FULL/'train_assignments.jsonl.gz'),
             ('manifest_sha256',POOL/'train_candidates_1m.jsonl.gz'),
             ('assignments_sha256',POOL/'train_assignments_1m.jsonl.gz')]}


def write_in_embedding_order(parts, path, expected):
    """Spool once in local scratch, then emit in embedding order for both rounds.

    The standard selector verifies and maps whole embedding shards. Passing
    rows in source-task order would repeatedly load/rehash random 1 MB shards.
    """
    with tempfile.TemporaryDirectory(prefix='gt-rover-rank-') as tmp:
        db=sqlite3.connect(Path(tmp)/'order.sqlite')
        try:
            db.execute('PRAGMA journal_mode=OFF')
            db.execute('PRAGMA synchronous=OFF')
            db.execute('PRAGMA cache_size=-131072')
            db.execute('CREATE TABLE rows (part INTEGER, ix INTEGER, line BLOB, PRIMARY KEY(part,ix)) WITHOUT ROWID')
            def ordered_rows():
                for part in parts:
                    with gzip.open(part,'rb') as reader:
                        for line in reader:
                            address=json.loads(line)['embedding_ref']
                            yield address['part'],address['offset'],line
            db.executemany('INSERT INTO rows VALUES(?,?,?)',ordered_rows())
            check(db.total_changes==expected,'assembled ranking row count')
            db.commit()
            with path.open('wb') as dst, gzip.GzipFile(fileobj=dst,mode='wb',filename='',mtime=0,compresslevel=1) as out:
                for (line,) in db.execute('SELECT line FROM rows ORDER BY part,ix'):
                    out.write(line)
        finally:
            db.close()

def build(workers=8):
    STORE.mkdir(parents=True,exist_ok=True)
    with (STORE/'build.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        path=STORE/'original_asr_rank_only.jsonl.gz'; meta=STORE/'receipt.json'
        binding=source_binding()
        if meta.exists():
            r=read(meta);check(r['rows']==960421 and digest(path)==r['sha256']
                               and r['producer_sha256']==digest(Path(__file__))
                               and all(r['source_locator'].get(k)==v for k,v in binding.items()),
                               'ranking input coverage/provenance');return path
        work=STORE/'parts';work.mkdir(exist_ok=True)
        pointer_meta=read(work/'pointers.json') if (work/'pointers.json').exists() else pointers(work)
        check(all(pointer_meta.get(k)==v for k,v in binding.items()),'ranking pointer inputs changed')
        tasks=read(SOURCES); tids=sorted(map(int,pointer_meta['by_task']))
        start=time.monotonic();producer=digest(Path(__file__))
        progress('direct_source',tasks=len(tids),workers=workers,producer_sha256=producer)
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
            futures={pool.submit(direct_source,(tasks[t],t,work)):t for t in tids}
            res=[]; last=start; count=0
            for job in concurrent.futures.as_completed(futures):
                item=job.result();res.append(item);count+=item['rows']
                if time.monotonic()-last>=30 or len(res)==len(tids):
                    progress('direct_source',finished_tasks=len(res),tasks=len(tids),rows=count)
                    last=time.monotonic()
        res.sort(key=lambda item:item['task'])
        check(sum(r['rows'] for r in res)==960421,'source ASR final rows')
        temp=path.with_name(path.name+'.tmp')
        progress('restore_embedding_order',rows=960421)
        write_in_embedding_order((work/f'raw-{t:06d}.jsonl.gz' for t in tids),temp,960421)
        os.replace(temp,path);atomic(meta,dict(rows=960421,sha256=digest(path),producer_sha256=producer,purpose='input-corpus ASR for Q-MMR ranking only; fresh five-way decoding required after selection',source_task_receipts=res,source_locator=pointer_meta))
        progress('ranking_ready',rows=960421,source_and_assembly_seconds=round(time.monotonic()-start,2));return path
if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=8);args=p.parse_args()
    print(build(args.workers),flush=True)
