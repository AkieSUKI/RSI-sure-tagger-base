#!/usr/bin/env python3
"""Generate frozen audio embeddings for every target and candidate waveform.

Use Qwen's base audio encoder, valid-frame mean pooling, target-only PCA and
L2 normalization. No transcript or label is passed to the encoder. Each part
is committed with IDs, hashes, and an input byte offset for safe recovery.
"""
from __future__ import annotations
import argparse,concurrent.futures,datetime,gzip,hashlib,json,os,sys,time,uuid
from pathlib import Path
from rsi_data import digest,iter_rows
from run_openasr_candidates_cpu import write_json
from build_openasr_train_candidates import artifact_locks,sync_directory
from rsi_audio import read_wave
ROOT=Path(__file__).resolve().parents[1]

def atomic_bytes(path,data):
    tmp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    with tmp.open('wb') as f:f.write(data);f.flush();os.fsync(f.fileno())
    tmp.replace(path);sync_directory(path.parent)

def timestamp():return datetime.datetime.now(datetime.timezone.utc).isoformat()

def unit_rows(values):
    import numpy as np
    values=np.asarray(values,dtype=np.float32)
    norms=np.linalg.norm(values,axis=1,keepdims=True)
    if not np.isfinite(values).all() or not np.isfinite(norms).all() or (norms<=0).any():
        raise ValueError('invalid/zero audio embedding')
    return values/norms

class AudioEncoder:
    def __init__(self,path,batch_size,cpu_workers):
        import torch,numpy as np
        from safetensors import safe_open
        from transformers import AutoConfig,AutoProcessor
        from transformers.models.qwen3_asr.modeling_qwen3_asr import Qwen3ASREncoder
        if not torch.cuda.is_available() or not torch.version.hip:raise RuntimeError('allocated HIP GPU required')
        self.torch=torch;self.np=np;self.batch_size=batch_size
        torch.set_num_threads(4);torch.manual_seed(20261121)
        config=AutoConfig.from_pretrained(path,local_files_only=True).audio_config
        config._attn_implementation='sdpa'
        self.encoder=Qwen3ASREncoder(config)
        weights={}
        with safe_open(str(path/'model.safetensors'),framework='pt',device='cpu') as f:
            prefix='model.audio_tower.'
            for key in f.keys():
                if key.startswith(prefix):weights[key[len(prefix):]]=f.get_tensor(key)
        self.encoder.load_state_dict(weights,strict=True);del weights
        self.encoder=self.encoder.to(device='cuda',dtype=torch.bfloat16).eval()
        for p in self.encoder.parameters():p.requires_grad_(False)
        self.processor=AutoProcessor.from_pretrained(path,local_files_only=True).feature_extractor
        self.pool=concurrent.futures.ThreadPoolExecutor(max_workers=cpu_workers)
        self.attention_verified = False
    def encode(self,rows):
        torch,np=self.torch,self.np
        waves=list(self.pool.map(read_wave,rows))
        chunks=[]
        for owner,wave in enumerate(waves):
            if not np.isfinite(wave).all():raise ValueError('nonfinite waveform')
            for start in range(0,len(wave),480000):chunks.append((owner,wave[start:start+480000]))
        # Sorting changes only compute order. The output is restored by owner.
        chunks.sort(key=lambda x:len(x[1]));sums=np.zeros((len(rows),1024),np.float64);weights=np.zeros(len(rows),np.int64)
        for start in range(0,len(chunks),self.batch_size):
            batch=chunks[start:start+self.batch_size]
            features=self.processor([x[1] for x in batch],sampling_rate=16000,padding='longest',truncation=False,return_attention_mask=True,return_tensors='pt')
            mask=features['attention_mask'].to('cuda')
            data=features['input_features'].to(device='cuda',dtype=torch.bfloat16)
            with torch.inference_mode(),torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                if not self.attention_verified:
                    native=self.encoder(input_features=data,input_features_mask=mask).last_hidden_state.float()
                    from rsi_audio_attention import install
                    install(self.encoder)
                    batched=self.encoder(input_features=data,input_features_mask=mask).last_hidden_state.float()
                    similarity=torch.nn.functional.cosine_similarity(native,batched,dim=-1)
                    minimum=float(similarity.min())
                    check_lengths=self.encoder._post_cnn_length(mask.reshape(len(batch),-1,self.encoder.n_window*2).sum(-1)).sum(-1).tolist()
                    native_means=torch.stack([v.mean(0) for v in torch.split(native,check_lengths)])
                    batched_means=torch.stack([v.mean(0) for v in torch.split(batched,check_lengths)])
                    pooled_minimum=float(torch.nn.functional.cosine_similarity(native_means,batched_means,dim=-1).min())
                    # BF16 kernels change rounding when the GEMM batch shape
                    # changes. Validate the final pooled representation too;
                    # its cosine must differ by less than 1e-5.
                    if minimum < .999 or pooled_minimum < .99999:
                        raise ValueError(f'batched/native encoder equivalence failed: frames={minimum}, pooled={pooled_minimum}')
                    print(json.dumps(dict(event='attention_equivalence_passed',minimum_frame_cosine=minimum,minimum_pooled_cosine=pooled_minimum,max_abs_difference=float((native-batched).abs().max()),frames=len(native))),flush=True)
                    del native,batched
                    self.attention_verified=True
                output=self.encoder(input_features=data,input_features_mask=mask).last_hidden_state
                chunk_len=self.encoder.n_window*2
                lengths=self.encoder._post_cnn_length(mask.reshape(len(batch),-1,chunk_len).sum(-1)).sum(-1).tolist()
                if sum(lengths)!=len(output):raise ValueError('encoder packed-frame length mismatch')
                offset=0
                for (owner,_),length in zip(batch,lengths):
                    if length<=0:raise ValueError('empty encoded audio')
                    sums[owner]+=output[offset:offset+length].float().sum(0).cpu().numpy();weights[owner]+=length;offset+=length
        if (weights<=0).any():raise ValueError('audio row was not fully encoded')
        return unit_rows(sums/weights[:,None])
    def close(self):self.pool.shutdown(wait=True)

def persist_part(directory,number,start,ids,vectors,source_offset,source_sha):
    import numpy as np
    vectors=unit_rows(vectors).astype('<f2')
    if not np.isfinite(vectors).all():raise ValueError('float16 overflow')
    prefix=f'part-{number:06d}';binary=directory/(prefix+'.f16');names=directory/(prefix+'.ids.jsonl.gz')
    atomic_bytes(binary,vectors.tobytes())
    content=''.join(json.dumps(sid,ensure_ascii=False)+'\n' for sid in ids).encode()
    atomic_bytes(names,gzip.compress(content,compresslevel=1,mtime=0))
    return dict(start=start,rows=len(ids),vectors=binary.name,ids=names.name,
                vectors_sha256=digest(binary),ids_sha256=digest(names),source_offset=source_offset,source_slice_sha256=source_sha)

def validate_parts(directory,state,dimension):
    expected=0
    for p in state['parts']:
        if p['start']!=expected:raise ValueError('checkpoint row gap')
        for key in ('vectors','ids'):
            if digest(directory/p[key])!=p[key+'_sha256']:raise ValueError('committed embedding part changed')
        if (directory/p['vectors']).stat().st_size!=p['rows']*dimension*2:raise ValueError('part size mismatch')
        expected+=p['rows']
    if expected!=state['rows']:raise ValueError('embedding checkpoint coverage mismatch')

def encode_manifest(manifest,directory,binding,encoder,part_rows,read_rows_count,projection=None,max_rows=0):
    import numpy as np
    directory.mkdir(parents=True,exist_ok=True);state_path=directory/'state.json'
    dimension=1024 if projection is None else projection['components'].shape[0]
    if state_path.exists():
        state=json.loads(state_path.read_text())
        if state['binding']!=binding:raise ValueError('embedding resume input/model/code contract changed')
        validate_parts(directory,state,dimension)
    else:
        state=dict(binding=binding,rows=0,offset=0,parts=[]);write_json(state_path,state)
    catalog_path=directory/'catalog.json'
    if catalog_path.exists():return json.loads(catalog_path.read_text())
    started=time.monotonic();initial=state['rows']
    with manifest.open('rb') as source:
        source.seek(state['offset'])
        while True:
            part=[];vectors=[];source_hash=hashlib.sha256();eof=False
            while len(part)<part_rows:
                batch=[]
                for _ in range(min(read_rows_count,part_rows-len(part))):
                    if max_rows and state['rows']+len(part)+len(batch)>=max_rows:eof=True;break
                    line=source.readline()
                    if not line:eof=True;break
                    source_hash.update(line)
                    if line.strip():batch.append(json.loads(line))
                if not batch:break
                result=encoder.encode(batch)
                if projection is not None:result=unit_rows((result-projection['mean'])@projection['components'].T)
                vectors.append(result);part.extend(str(row['sample_id']) for row in batch)
            if part:
                result=persist_part(directory,len(state['parts']),state['rows'],part,np.concatenate(vectors),source.tell(),source_hash.hexdigest())
                state['parts'].append(result);state['rows']+=len(part);state['offset']=source.tell();write_json(state_path,state)
                elapsed=time.monotonic()-started
                print(json.dumps(dict(event='embedding_part_complete',scope=binding['scope'],rows=state['rows'],part=len(state['parts']),rows_per_second=round((state['rows']-initial)/max(elapsed,.001),3),at=timestamp())),flush=True)
            if eof:break
    expected=max_rows or binding['expected_rows']
    if state['rows']!=expected:raise ValueError(f'full embedding coverage mismatch {state["rows"]} != {expected}')
    catalog=dict(format='rsi_audio_embeddings_v1',status='complete',scope=binding['scope'],rows=state['rows'],dimension=int(dimension),dtype='<f2',parts=state['parts'],binding=binding,finished_at=timestamp())
    write_json(catalog_path,catalog);return catalog

def fit_projection(raw_dir,reference,dimension):
    import numpy as np
    from rsi_embeddings import iter_embedding_rows,vector_for
    path=raw_dir/'catalog.json';catalog=json.loads(path.read_text());target=reference/'projection.npz'
    identity=dict(raw_catalog_sha256=digest(path),dimension=dimension,fit_scope='full frozen target audio embeddings only; transductive; no labels/transcripts',method='centered PCA, no whitening, eigendecomposition of full target covariance',seed=20261121)
    receipt_path=reference/'projection.receipt.json'
    if receipt_path.exists():
        receipt=json.loads(receipt_path.read_text())
        if receipt['identity']!=identity or digest(target)!=receipt['sha256']:raise ValueError('frozen PCA projection changed')
    else:
        values=np.stack([vector_for(row) for row in iter_embedding_rows(path)]).astype(np.float64)
        mean=values.mean(0);values-=mean;cov=values.T@values/max(1,len(values)-1)
        eigenvalues,eigenvectors=np.linalg.eigh(cov);order=np.argsort(eigenvalues)[::-1][:dimension]
        components=eigenvectors[:,order].T
        # Resolve eigenvector sign deterministically.
        for vector in components:
            if vector[np.argmax(np.abs(vector))]<0:vector*=-1
        tmp=target.with_name('projection.tmp.npz');np.savez(tmp,mean=mean.astype('f4'),components=components.astype('f4'))
        with tmp.open('rb') as f:os.fsync(f.fileno())
        tmp.replace(target);sync_directory(reference)
        write_json(receipt_path,dict(identity=identity,sha256=digest(target),explained_variance_ratio=float(eigenvalues[order].sum()/eigenvalues.sum())))
    with np.load(target,allow_pickle=False) as data:return {key:data[key].copy() for key in ('mean','components')}

def project_targets(raw_dir,directory,projection,binding):
    import numpy as np
    from rsi_embeddings import load_catalog,load_part
    directory.mkdir(parents=True,exist_ok=True);catalog_path=directory/'catalog.json'
    if catalog_path.exists():
        catalog=json.loads(catalog_path.read_text())
        if catalog['binding']!=binding:raise ValueError('target embedding contract changed')
        return catalog
    raw_path,catalog=load_catalog(str(raw_dir/'catalog.json'));parts=[]
    for i,part in enumerate(catalog['parts']):
        values,ids=load_part(str(raw_path),i);projected=unit_rows((values.astype('f4')-projection['mean'])@projection['components'].T)
        parts.append(persist_part(directory,i,part['start'],ids,projected,part['source_offset'],part['source_slice_sha256']))
    result=dict(format='rsi_audio_embeddings_v1',status='complete',rows=catalog['rows'],dimension=len(projection['components']),dtype='<f2',parts=parts,binding=binding,finished_at=timestamp())
    write_json(catalog_path,result);return result

def target_prototypes(catalog_path,assignments,output):
    import itertools,numpy as np
    from rsi_embeddings import iter_embedding_rows,vector_for
    sums={};counts={}
    for row,assignment in itertools.zip_longest(iter_embedding_rows(catalog_path),iter_rows(assignments)):
        if row is None or assignment is None or row['sample_id']!=assignment['sample_id']:raise ValueError('target assignment/embedding ID mismatch')
        cluster=int(assignment['cluster']);v=vector_for(row)
        sums[cluster]=sums.get(cluster,np.zeros_like(v,dtype=np.float64))+v;counts[cluster]=counts.get(cluster,0)+1
    if set(sums)!=set(range(12)):raise ValueError('target prototype cluster coverage incomplete')
    rows=[dict(cluster=k,embedding=unit_rows(sums[k][None])[0].tolist(),target_rows=counts[k]) for k in range(12)]
    atomic_bytes(output,(''.join(json.dumps(row,separators=(',',':'))+'\n' for row in rows)).encode())
    write_json(output.with_suffix('.receipt.json'),dict(target_catalog_sha256=digest(catalog_path),assignments_sha256=digest(assignments),output_sha256=digest(output),clusters=12,rows=sum(counts.values())))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run-dir',type=Path,default=ROOT/'runs/openasr_rsi_v2');p.add_argument('--model',type=Path,default=Path('/hpc_stor01/home/tao.liu01/english_curation/models/Qwen3-ASR-1.7B-hf'));p.add_argument('--batch-size',type=int,default=8);p.add_argument('--cpu-workers',type=int,default=10);p.add_argument('--part-rows',type=int,default=2048);p.add_argument('--dimension',type=int,default=256);p.add_argument('--probe',type=int,default=0);a=p.parse_args()
    if not 1<=a.batch_size<=128 or not 1<=a.cpu_workers<=12 or not 1<=a.dimension<=1024:p.error('invalid batch/workers/dimension')
    run=a.run_dir.resolve();root=run/'embeddings';root.mkdir(parents=True,exist_ok=True)
    with artifact_locks([root/'build.lock']):
        code={name:digest(ROOT/'pipeline'/name) for name in ('prepare_rsi_embeddings.py','rsi_audio.py','rsi_embeddings.py','rsi_audio_attention.py')}
        model={name:digest(a.model/name) for name in ('model.safetensors','config.json','processor_config.json')}
        import inspect,torch,transformers
        from transformers.models.qwen3_asr import modeling_qwen3_asr,feature_extraction_qwen3_asr
        runtime={'torch':torch.__version__,'hip':torch.version.hip,'transformers':transformers.__version__,'modeling_sha256':digest(Path(inspect.getfile(modeling_qwen3_asr))),'feature_extraction_sha256':digest(Path(inspect.getfile(feature_extraction_qwen3_asr)))}
        common=dict(code=code,model=model,runtime=runtime,batch_size=a.batch_size,encoder='Qwen3-ASR-1.7B base model.audio_tower',pooling='valid-frame mean over complete 16k waveform; <=30s compute chunks; length-weighted aggregation; L2 normalization',storage='<f2',quantization='float16 after float32 L2 normalization',probe_rows=a.probe)
        target=ROOT/'runs/openasr_rsi_v1/data/test_all.jsonl';candidate=run/'input/train_candidates.jsonl'
        receipt=json.loads((run/'input/train_candidates.jsonl.receipt.json').read_text())
        target_binding=dict(common,scope='target',expected_rows=75443,manifest=str(target),manifest_sha256=digest(target))
        if a.probe:
            encoder=AudioEncoder(a.model,a.batch_size,a.cpu_workers)
            try:
                probe_dir=root/f'probe-{a.probe}';encode_manifest(target,probe_dir,target_binding,encoder,min(a.part_rows,a.probe),32,max_rows=a.probe)
            finally:encoder.close()
            return
        candidate_hash=digest(candidate)
        if candidate_hash!=receipt['output_sha256'] or not receipt['full_pool']:raise ValueError('candidate receipt mismatch')
        encoder=AudioEncoder(a.model,a.batch_size,a.cpu_workers)
        try:
            raw=root/'target_raw';encode_manifest(target,raw,target_binding,encoder,a.part_rows,32)
            projection=fit_projection(raw,root,a.dimension);projection_hash=digest(root/'projection.npz')
            target_binding=dict(target_binding,projection_sha256=projection_hash)
            target_dir=root/'target';project_targets(raw,target_dir,projection,target_binding)
            target_prototypes(target_dir/'catalog.json',run/'reference/test_assignments.jsonl',root/'target_prototypes.jsonl')
            train_binding=dict(common,scope='train',expected_rows=receipt['candidate_rows'],manifest=str(candidate),manifest_sha256=candidate_hash,projection_sha256=projection_hash,candidate_receipt_sha256=digest(run/'input/train_candidates.jsonl.receipt.json'))
            encode_manifest(candidate,root/'train',train_binding,encoder,a.part_rows,32,projection=projection)
            write_json(root/'COMPLETE.json',dict(status='complete',target_catalog_sha256=digest(target_dir/'catalog.json'),train_catalog_sha256=digest(root/'train/catalog.json'),target_rows=75443,train_rows=receipt['candidate_rows'],dimension=a.dimension,completed_at=timestamp()))
        finally:encoder.close()
if __name__=='__main__':main()
