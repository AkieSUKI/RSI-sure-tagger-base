"""Verified FP32 SONAR GPU evidence and shared cache, isolated from CPU scoring."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
from rsi_rounds import dump, rows, sha, text_hash, write_rows
from sonar_score import cache_key
from fetch_sonar import ASSETS
from formal_evidence_layout import useful_cards, cards, dimensions

HERE=Path(__file__).absolute().parent
NAMES=('reference','router_train','router_validation','unlabeled')
AUDIO=('sample_id','audio','start_sample_16k','end_sample_16k','pcm_float32_sha256','duration_sec')


def collect(src,names):
    inputs={}
    todo={}
    for name in names:
        path=src/(name+'.jsonl')
        inputs[name]=sha(path)
        for r in rows(path):
            k=cache_key('a',r['pcm_float32_sha256'])
            todo[k]=dict(key=k,audio={s:r[s] for s in AUDIO})
            for t in r['texts'].values():
                if isinstance(t,str):
                    k=cache_key('t',t)
                    todo[k]=dict(key=k,text=t)
    return inputs,todo


def encode_inputs(run,request,dest):
    runtime=run/'runtime'
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1',
             PYTHONPATH=os.pathsep.join(map(str,[runtime/'sonar_py310',HERE,HERE.parents[1]/'pipeline'])),
             LD_LIBRARY_PATH=os.pathsep.join(map(str,[runtime/'sonar_native',runtime/'sonar_py310/lib',runtime/'sonar_py310/torch/lib'])))
    subprocess.run(['/usr/bin/python3','-u',str(HERE/'formal_sonar_pack.py'),'--run',str(run),'--request',str(request),'--dest',str(dest)],env=env,check=True)


def stage_inputs(run,src,names):
    path=run/'sonar_portable'
    path.mkdir(exist_ok=True)
    inputs,todo=collect(src,names)
    stamp=text_hash(inputs)
    request=path/('features-'+stamp+'.jsonl')
    dest=path/'features.sqlite'
    with (path/'features.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        receipt=request.with_suffix('.json')
        if receipt.exists() and dest.exists():
            return dest
        write_rows(request,todo.values())
        def coverage():
            if not dest.is_file(): return set()
            with sqlite3.connect(dest,timeout=90) as db:
                if not db.execute("select 1 from sqlite_master where name='inputs'").fetchone(): return set()
                return {k for k, in db.execute("""select k from inputs where n>0 and length(v)=
                    (case when substr(k,1,1)='t' then n*4 else n*320 end)""")}
        missing=set(todo)-coverage()
        if missing:
            delta=request.with_suffix('.new.jsonl')
            write_rows(delta,(todo[k] for k in sorted(missing)))
            try:
                encode_inputs(run,delta,dest)
            except subprocess.CalledProcessError as exc:
                # Some native wheel builds crash when unloading their global
                # registry. Never accept a partial write or other exit status.
                import signal
                if exc.returncode!=-signal.SIGSEGV or not coverage().issuperset(todo):
                    raise
                print('verified all committed official inputs after native shutdown signal',flush=True)
        keys=coverage()
        if not keys.issuperset(todo):
            raise ValueError('missing official SONAR features')
        dump(receipt,dict(inputs=inputs,required=len(todo),request_sha256=sha(request)))
    return dest


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument('--stage',required=True,type=Path)
    a=p.parse_args()
    run=a.stage.resolve()
    stage_inputs(run,run/'data',NAMES)


def binding(run):
    root=run/'sonar_portable'
    official=json.loads((root/'models.json').read_text())
    if official['official']['models']!={k:v[1] for k,v in ASSETS.items()}:
        raise ValueError('unrecognized official models')
    parity=json.loads((root/'cpu_parity.json').read_text())
    ident=dict(encoder_sha256=sha(HERE/'sonar_portable_encoder.py'),anchors_sha256=sha(root/'anchors.sqlite'),
               models_sha256=sha(root/'models.json'))
    if any(parity.get(k)!=v for k,v in ident.items()):
        raise ValueError('portable SONAR build requires new CPU parity')
    return dict(**ident,precision='fp32',device='cuda',frontend_sha256=sha(HERE/'formal_sonar_pack.py'),
                precision_check_sha256=sha(HERE/'sonar_portable_check.py'))


def dbopen(run,identity):
    p=run/'sonar_portable'/('gpu-vectors-'+text_hash(identity)[:20]+'.sqlite')
    db=sqlite3.connect(p,timeout=90)
    db.execute('create table if not exists vectors(k text primary key,v blob not null,job text not null)')
    return db


def prepare_gpu(run,src,names,out,max_cards=8):
    featuredb=stage_inputs(run,src,names)
    identity=binding(run)
    inputs,all_keys=collect(src,names)
    with dbopen(run,identity) as cache:
        done=set(k for k, in cache.execute('select k from vectors'))
    missing=set(all_keys)-done
    work={'a':[],'t':[]}
    if missing:
        with sqlite3.connect(featuredb.as_uri()+'?mode=ro',uri=True,timeout=90) as db:
            db.execute('begin')
            seen=set()
            # A text-only delta must not stream every cached audio blob. For
            # larger mixtures a sequential scan remains faster on shared storage.
            if len(missing)<256 or all(k.startswith('t') for k in missing):
                def requested_rows():
                    for k in missing:
                        rec=db.execute('select n,v from inputs where k=?',(k,)).fetchone()
                        if rec is not None: yield (k,*rec)
                features=requested_rows()
            else:
                features=db.execute('select k,n,v from inputs')
            for k,n,v in features:
                if k not in missing: continue
                if n<=0 or len(v)!=n*(320 if k[0]=='a' else 4):
                    raise ValueError('incomplete official frontend feature: '+k)
                work[k[0]].append(dict(key=k,n=n,sha256=hashlib.sha256(v).hexdigest()))
                seen.add(k)
            if seen!=missing: raise ValueError('missing official frontend features')
    width=useful_cards(len(missing),max_cards)
    shards=[[] for _ in range(width)]
    # Balance the two models independently so no rank waits for a long speech tail.
    for kind,items in work.items():
        loads=[0]*width
        for item in sorted(items,key=lambda r:(-r['n'],r['key'])):
            rank=min(range(width),key=lambda i:(loads[i],len(shards[i]),i))
            shards[rank].append(item)
            loads[rank]+=item['n']*(1+item['n']/1800) if kind=='a' else item['n']
    digests=[]
    for rank,part in enumerate(shards):
        folder=out/f'rank{rank}'
        folder.mkdir(parents=True,exist_ok=True)
        write_rows(folder/'sonar_tasks.jsonl',part)
        digests.append(sha(folder/'sonar_tasks.jsonl'))
    return dict(physical_cards=width,inputs=inputs,shards=[len(p) for p in shards],new_pairs=len(missing),required_vectors=len(all_keys),
                device='cuda',precision='fp32',cache_id=text_hash(identity),identity=identity,
                task_sha256=digests,new_vectors={k:len(v) for k,v in work.items()})


def check_plan(run,out):
    plan=json.loads((out/'plan.json').read_text())
    cards(plan)
    if plan['identity']!=binding(run) or plan['cache_id']!=text_hash(plan['identity']):
        raise ValueError('model/precision has changed after scheduling')
    return plan


def batches(items,speech):
    batch=[]
    budget,attention,capacity=(8500,2_400_000,32) if speech else (4096,1_400_000,192)
    for r in items:
        max_n=(batch[0] if batch else r)['n']
        # Budget for the post-stride speech sequence and for relative attention.
        if speech: max_n=(max_n+1)//2
        if batch and (len(batch)+1>capacity or (len(batch)+1)*max_n>budget or (len(batch)+1)*max_n**2>attention):
            yield batch
            batch=[]
        batch.append(r)
    if batch: yield batch


def prefetch_inputs(featuredb,blocks):
    """Read and verify the next real batch while HIP runs the current batch."""
    from concurrent.futures import ThreadPoolExecutor
    import threading
    local=threading.local()
    def read(block):
        if not hasattr(local,'db'):
            local.db=sqlite3.connect(featuredb.as_uri()+'?mode=ro',uri=True,timeout=90)
            local.db.execute('begin')
        inputs=[]
        for task in block:
            n,v=local.db.execute('select n,v from inputs where k=?',(task['key'],)).fetchone()
            if n!=task['n'] or hashlib.sha256(v).hexdigest()!=task['sha256']:
                raise ValueError('official frontend feature changed')
            inputs.append((n,v))
        return inputs
    with ThreadPoolExecutor(max_workers=1) as pool:
        todo=iter(blocks)
        batch=next(todo,None)
        if batch is None: return
        future=pool.submit(read,batch)
        for following in todo:
            result=future.result()
            future=pool.submit(read,following)
            yield batch,result
            batch=following
        yield batch,future.result()


def gpu_rank(run,src,names,out,rank):
    import torch
    import numpy as np
    from sonar_portable_encoder import Encoder
    from sonar_portable_check import compare
    if not torch.version.hip or torch.cuda.device_count()!=1:
        raise RuntimeError('exactly one HIP device required')
    torch.cuda.set_device(0)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    plan=check_plan(run,out)
    folder=out/f'rank{rank}'
    tasks=folder/'sonar_tasks.jsonl'
    if sha(tasks)!=plan['task_sha256'][rank]: raise ValueError('task hash mismatch')
    requests=[json.loads(line) for line in tasks.read_text().splitlines()]
    if len(requests)!=plan['shards'][rank]: raise ValueError('task count mismatch')
    root=run/'sonar_portable'
    import time
    import socket
    from qwen3_dev_gpu_monitor import hip_pci
    devices=hip_pci(1)
    if not devices or not devices[0]:
        raise RuntimeError('SONAR rank cannot identify HIP physical PCI address')
    start=time.monotonic()
    device_info=dict(host=socket.gethostname(),pci=devices[0],torch=str(torch.__version__),hip=torch.version.hip,device=torch.cuda.get_device_name(0),
                     gpu_total_bytes=torch.cuda.get_device_properties(0).total_memory)
    dump(folder/'sonar_started.json',dict(rank=rank,**device_info))
    anchors=root/'anchors.sqlite'
    metrics={}
    # Shared checkpoint page cache avoids 4 independent disk copies per node.
    # Validate checkpoint contents once per node per job in the node-local filesystem.
    import tempfile
    local=Path(tempfile.gettempdir())/('rover-sonar-'+plan['identity']['models_sha256'][:16])
    local.mkdir(exist_ok=True)
    needed={r['key'][0] for r in requests}
    models=json.loads((root/'models.json').read_text())['models']
    for tag,kind in [('a','speech'),('t','text')]:
        if tag not in needed: continue
        with (local/(kind+'.lock')).open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            marker=local/(out.name+'.'+kind+'.verified')
            if not marker.is_file():
                if sha(root/(kind+'.pt'))!=models[kind]['sha256']:
                    raise ValueError('portable model weight mismatch')
                marker.touch()
    with sqlite3.connect(folder/'gpu.sqlite') as db:
        db.execute('create table if not exists vectors(k text primary key,v blob not null)')
        for kind,tag in [('speech','a'),('text','t')]:
            items=[r for r in requests if r['key'][0]==tag]
            if not items: continue
            net=Encoder(root,kind,'cuda:0')
            phase=os.getenv('RSI_PHASE_FILE')
            if phase: dump(Path(phase),dict(phase='sonar'))
            metrics[kind]=compare(net,anchors)
            for idx,(block,inputs) in enumerate(prefetch_inputs(root/'features.sqlite',batches(items,tag=='a'))):
                vectors=net.encode(inputs)
                if vectors.shape!=(len(block),1024) or not np.isfinite(vectors).all() or not np.allclose(np.linalg.norm(vectors,axis=1),1.,atol=2e-5):
                    raise ValueError('invalid GPU embedding')
                with db: db.executemany('insert or replace into vectors values(?,?)',[(r['key'],v.tobytes()) for r,v in zip(block,vectors)])
                if idx%10==0: print('SONAR',kind,'batch',idx,'total written',db.execute('select count(*) from vectors').fetchone()[0],flush=True)
            del net
            torch.cuda.empty_cache()
        if {k for k, in db.execute('select k from vectors')}!={r['key'] for r in requests}:
            raise ValueError('rank coverage mismatch')
    dump(folder/'sonar_complete.json',dict(rank=rank,task_sha256=sha(tasks),cache_id=plan['cache_id'],
         output_sha256=sha(folder/'gpu.sqlite'),rows=len(requests),metrics=metrics,seconds=time.monotonic()-start,
         peak_gpu_allocated_bytes=torch.cuda.max_memory_allocated(0),**device_info))


def publish_gpu(run,src,names,out,iteration,job=None):
    import numpy as np
    from formal_evidence_gang import guards_ok
    from utilization_evidence import below_count, recorded
    plan=check_plan(run,out)
    submit=json.loads((out/'submission.json').read_text())
    if submit.get('job')!=job or submit['round']!=iteration or submit['stage']!='formal_sonar':
        raise ValueError('SONAR publication not bound to submitted job')
    if not plan['new_pairs'] and (job or submit['phase']!='cache_only'):
        raise ValueError('SONAR cache-only publication does not match request')
    if plan['new_pairs'] and (submit['phase']!='confirmed' or not job or not guards_ok(out)):
        raise ValueError('missing successful guard for SONAR GPU run')
    inputs,todo=collect(src,names)
    if inputs!=plan['inputs']: raise ValueError('source changed after SONAR scheduling')
    stage=out/'sonar_stage'
    stage.mkdir(exist_ok=True)
    published=src/'sonar_publication.json'
    with (src/'sonar_publication.lock').open('a') as lock, dbopen(run,plan['identity']) as cache:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if published.exists():
            receipt=json.loads(published.read_text())
            if receipt['round']!=iteration or set(receipt['splits'])!=set(names) or receipt.get('producer') not in {'gpu','gpu_cache'}:
                raise ValueError('unexpected existing SONAR publication')
            for name,entry in receipt['splits'].items():
                if entry['input_sha256']!=inputs[name] or entry['output_sha256']!=sha(src/(name+'.sonar.jsonl')):
                    raise ValueError('changed SONAR publication')
            return receipt
        monitor=[]
        if job:
            per=dimensions(cards(plan))[1]
            for rank,size in enumerate(plan['shards']):
                folder=out/f'rank{rank}'
                record=json.loads((folder/'sonar_complete.json').read_text())
                guard=json.loads((out/f'gpu/node{rank//per}/summary.json').read_text())
                card=guard['cards'][rank%per]
                if ((record.get('host'),record.get('pci'))!=(guard['host'],card['pci']) or
                    record['seconds']<=0 or (size and not 0<record['peak_gpu_allocated_bytes']<=record['gpu_total_bytes'])):
                    raise ValueError('SONAR rank hardware identity/cost differs from its guard')
                monitor.append(dict(rank=rank,host=guard['host'],pci=card['pci'],windows=card['full_window_count'],
                         min_120s_mean_pct=card['min_120s_mean_pct'],evidence=card['evidence'],
                         min_stable_utilization_pct=recorded(card),windows_below_threshold=below_count(card),
                         threshold_history=guard.get('threshold_history',[])))
                tasks=folder/'sonar_tasks.jsonl'
                p=folder/'gpu.sqlite'
                keys={json.loads(line)['key'] for line in tasks.read_text().splitlines()}
                if (record['rank']!=rank or record['cache_id']!=plan['cache_id'] or record['rows']!=size or
                    len(keys)!=size or sha(tasks)!=record['task_sha256'] or sha(tasks)!=plan['task_sha256'][rank] or
                    sha(p)!=record['output_sha256'] or not record.get('hip') or not record.get('device')):
                    raise ValueError('unverified SONAR GPU shard')
                if set(record['metrics'])!={'text' if k[0]=='t' else 'speech' for k in keys}:
                    raise ValueError('missing GPU parity measurements')
                with sqlite3.connect(p.as_uri()+'?mode=ro',uri=True) as shard:
                    actual=set()
                    for k,v in shard.execute('select k,v from vectors'):
                        vec=np.frombuffer(v,'<f4')
                        if k not in keys or vec.shape!=(1024,) or not np.isclose(np.linalg.norm(vec),1.,atol=2e-5):
                            raise ValueError('invalid SONAR GPU result')
                        cache.execute('insert or ignore into vectors values(?,?,?)',(k,v,job))
                        actual.add(k)
                    if actual!=keys: raise ValueError('missing SONAR GPU results')
        splits={}
        # Only GPU cache populated by guarded, verified jobs can reach this path.
        vectors={}
        if not cache.in_transaction: cache.execute('begin')
        for k in todo:
            page=cache.execute('select v from vectors where k=?',(k,)).fetchone()
            if not page: raise ValueError('incomplete GPU coverage: '+k)
            vectors[k]=np.frombuffer(page[0],'<f4')
        official=json.loads((run/'sonar_portable/models.json').read_text())['official']
        for n in names:
            records=rows(src/(n+'.jsonl'))
            scored=[]
            for r in records:
                audio=vectors[cache_key('a',r['pcm_float32_sha256'])]
                cosine={e:float(np.clip(np.dot(audio,vectors[cache_key('t',t)]),-1.,1.)) for e,t in r['texts'].items() if isinstance(t,str)}
                scored.append(dict(sample_id=r['sample_id'],texts_sha256=text_hash(r['texts']),sonar=cosine))
            filename=n+'.sonar.jsonl'
            write_rows(stage/filename,scored)
            splits[n]=dict(input_sha256=inputs[n],output_sha256=sha(stage/filename),rows=len(scored))
            dump(stage/(n+'.sonar.receipt.json'),dict(**official,examples=len(scored),device='cuda',precision='fp32',cache_id=plan['cache_id'],**splits[n]))
        cache.commit()
        import shutil
        for n in names:
            for suffix in ('.sonar.jsonl','.sonar.receipt.json'):
                dst=src/(n+suffix)
                tmp=src/(n+suffix+'.gpu-partial')
                shutil.copyfile(stage/dst.name,tmp)
                os.replace(tmp,dst)
        receipt=dict(round=iteration,producer='gpu' if job else 'gpu_cache',job=job,stage=str(stage),precision='fp32',
                     cache_id=plan['cache_id'],splits=splits,utilization=monitor,
                     all_cards_observed_above_threshold=bool(monitor) and all(c['windows']>0 and c['windows_below_threshold']==0 and c['min_120s_mean_pct'] is not None for c in monitor))
        dump(published,receipt)
        return receipt
