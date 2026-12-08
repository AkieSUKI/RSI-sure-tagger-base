#!/usr/bin/env python3
"""Persistent three-HCU decode pool preserving exact original batch membership."""
from __future__ import annotations
import argparse
import hashlib
import json
import time
from pathlib import Path


def atomic(path,value):
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False))
    tmp.replace(path)


def batches_for(rows,batch_size,rank,world_size):
    ordered=sorted(enumerate(rows),key=lambda pair:pair[1]['duration_sec'])
    return [ordered[i:i+batch_size] for i in range(0,len(ordered),batch_size) if (i//batch_size)%world_size==rank]


def decode_parallel(rows,path,model,pool,batch_size=4,max_new_tokens=256,world_size=3):
    import torch
    pool=Path(pool);pool.mkdir(exist_ok=True)
    for rank in range(world_size):
        if not (pool/f'ready_{rank}.json').exists():raise RuntimeError(f'Decode worker {rank} is not ready')
    state={n:p.detach().cpu().clone() for n,p in model.named_parameters() if 'audio_tower.proj' in n}
    request={'rows':rows,'batch_size':batch_size,'max_new_tokens':max_new_tokens,'world_size':world_size}
    suffix=path.parent.name+'_'+path.stem
    job=None
    for old in sorted(pool.glob('*_'+suffix),reverse=True):
        if not (old/'request.json').exists() or list(old.glob('error_*.json')):
            continue
        if json.loads((old/'request.json').read_text()) != request:
            continue
        old_state=torch.load(old/'projection.pt',map_location='cpu',weights_only=True)
        if set(old_state)==set(state) and all(torch.equal(old_state[n],state[n]) for n in state):
            job=old
            print(json.dumps({'event':'parallel_decode_reuse','file':str(path),'job':str(job),
                'verification':'identical rows, batch settings and FP32 projection tensors'}),flush=True)
            break
    if job is None:
        job=pool/(time.strftime('%Y%m%dT%H%M%S')+'_'+str(time.time_ns())+'_'+suffix)
        job.mkdir()
        torch.save(state,job/'projection.pt')
        atomic(job/'request.json',request)
    started=time.monotonic();last_log=0
    while True:
        errors=list(job.glob('error_*.json'))
        if errors:raise RuntimeError('Parallel decode failed: '+errors[0].read_text())
        done=[rank for rank in range(world_size) if (job/f'output_{rank}.json').exists()]
        if len(done)==world_size:break
        if time.monotonic()-started>1800:raise TimeoutError('Parallel decode exceeded 30 minutes')
        if time.monotonic()-last_log>30:
            print(json.dumps({'event':'parallel_decode_wait','file':str(path),'workers_complete':done,
                'seconds':time.monotonic()-started,'job':str(job)}),flush=True)
            last_log=time.monotonic()
        time.sleep(2)
    result=[None]*len(rows)
    for rank in range(world_size):
        for item in json.loads((job/f'output_{rank}.json').read_text()):
            index=item.pop('index')
            if result[index] is not None or rows[index]['sample_id']!=item['sample_id']:raise ValueError('Parallel prediction identity mismatch')
            result[index]=item
    if any(r is None for r in result):raise ValueError('Incomplete parallel predictions')
    temp=path.with_suffix('.tmp')
    temp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in result));temp.replace(path)
    print(json.dumps({'event':'parallel_decode_complete','file':str(path),'samples':len(rows),
        'seconds':time.monotonic()-started}),flush=True)
    return result


def worker(args):
    import traceback
    import numpy as np
    import soundfile as sf
    import torch
    from qwen_asr import Qwen3ASRModel
    from dcu_attention import configure_attention
    torch.set_num_threads(8)
    if not torch.cuda.is_available() or not torch.version.hip:raise RuntimeError('Real HIP required')
    wrapper=Qwen3ASRModel.from_pretrained(args.model,dtype=torch.bfloat16,device_map='cuda:0',attn_implementation='sdpa')
    model,processor=wrapper.model,wrapper.processor
    attention=configure_attention(model,'sdpa')
    parameters=dict(model.named_parameters())
    for name,param in parameters.items():
        param.requires_grad_(False)
        if 'audio_tower.proj' in name:param.data=param.data.float()
    model.eval();processor.tokenizer.padding_side='left'
    args.pool.mkdir(exist_ok=True)
    atomic(args.pool/f'ready_{args.rank}.json',{'rank':args.rank,'attention':attention,'hip':torch.version.hip,
        'torch':torch.__version__,'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()})
    cache={}
    eos=model.generation_config.eos_token_id
    eos=[eos] if isinstance(eos,int) else list(eos or [])
    while not (args.pool/'STOP').exists():
        requests=sorted(args.pool.glob('*/request.json'))
        pending=[p for p in requests if not (p.parent/f'output_{args.rank}.json').exists() and not (p.parent/f'error_{args.rank}.json').exists()]
        if not pending:time.sleep(2);continue
        req=pending[0];job=req.parent;started=time.monotonic()
        try:
            data=json.loads(req.read_text())
            state=torch.load(job/'projection.pt',map_location='cpu',weights_only=True)
            for name,value in state.items():parameters[name].data.copy_(value.to('cuda'))
            results=[]
            batches=batches_for(data['rows'],data['batch_size'],args.rank,data['world_size'])
            for bi,batch in enumerate(batches):
                waves=[]
                for _,row in batch:
                    sid=row['sample_id']
                    if sid not in cache:
                        path=Path(row['audio'])
                        if not path.exists():path=args.pool.parent/'data/audio'/path.name
                        pcm,sr=sf.read(path,dtype='int16')
                        if sr!=16000 or pcm.ndim!=1 or abs(len(pcm)/sr-row['duration_sec'])>.025:raise ValueError('Audio geometry mismatch')
                        if hashlib.sha256(pcm.astype('<i2').tobytes()).hexdigest()!=row['verified_pcm16_sha256']:raise ValueError('PCM hash mismatch')
                        cache[sid]=pcm.astype(np.float32)/32768.0
                    waves.append(cache[sid])
                inputs=processor(text=[wrapper._build_text_prompt('','English') for _ in batch],audio=waves,return_tensors='pt',padding=True)
                inputs=inputs.to(model.device).to(torch.bfloat16)
                with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                    generated=model.generate(**inputs,do_sample=False,max_new_tokens=data['max_new_tokens'])
                ids=generated.sequences[:,inputs['input_ids'].shape[1]:]
                texts=processor.batch_decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
                for (index,row),tokens,text in zip(batch,ids.tolist(),texts):
                    end=next((j for j,t in enumerate(tokens) if t in eos),None)
                    count=end+1 if end is not None else len(tokens)
                    status='empty' if not text.strip() else ('truncated' if end is None and count>=data['max_new_tokens'] else 'ok')
                    results.append({'index':index,'sample_id':row['sample_id'],'cluster':row['cluster'],
                        'prediction':text.strip(),'status':status,'generated_tokens':count})
                del generated,inputs,ids
                if bi==0 or (bi+1)%5==0:print(json.dumps({'event':'pool_decode','rank':args.rank,'job':job.name,
                    'batches':bi+1,'total_batches':len(batches),'seconds':time.monotonic()-started}),flush=True)
            atomic(job/f'output_{args.rank}.json',results)
        except Exception:
            atomic(job/f'error_{args.rank}.json',{'error':traceback.format_exc()})
            raise
    print(json.dumps({'event':'worker_stopped','rank':args.rank}),flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',required=True);ap.add_argument('--pool',type=Path,required=True);ap.add_argument('--rank',type=int,required=True)
    worker(ap.parse_args())
