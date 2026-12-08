#!/usr/bin/env python3
"""Parallel cache of fixed audit predictions; never makes acceptance decisions.

Uses exactly the resident runner's precision, attention, sorting, and batches.
One resident auxiliary model saves reloading five times on a second free HCU.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import time
from pathlib import Path


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--model',required=True)
    ap.add_argument('--run',type=Path,required=True)
    ap.add_argument('--rounds',type=int,default=5)
    args=ap.parse_args()
    import numpy as np
    import soundfile as sf
    import torch
    from qwen_asr import Qwen3ASRModel
    from dcu_attention import configure_attention
    torch.set_num_threads(8)
    if not torch.cuda.is_available() or not torch.version.hip:raise RuntimeError('Real HIP device required')
    rows=[json.loads(l) for l in (args.run/'data/audit.jsonl').open() if l.strip()]
    wrapper=Qwen3ASRModel.from_pretrained(args.model,dtype=torch.bfloat16,device_map='cuda:0',attn_implementation='sdpa')
    model,processor=wrapper.model,wrapper.processor
    attention=configure_attention(model,'sdpa')
    parameters=dict(model.named_parameters())
    for name,param in parameters.items():
        param.requires_grad_(False)
        if 'audio_tower.proj' in name:param.data=param.data.float()
    model.eval();processor.tokenizer.padding_side='left'
    (args.run/'audit_worker_runtime.json').write_text(json.dumps({'attention':attention,'torch':torch.__version__,
        'hip':torch.version.hip,'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        'role':'audit prediction cache only; no model selection'},indent=2)+'\n')
    waves={}
    for row in rows:
        path=Path(row['audio'])
        if not path.exists():path=args.run/'data/audio'/path.name
        pcm,sr=sf.read(path,dtype='int16')
        if sr!=16000 or pcm.ndim!=1 or abs(len(pcm)/sr-row['duration_sec'])>.025:raise ValueError('Audio geometry differs')
        if hashlib.sha256(pcm.astype('<i2').tobytes()).hexdigest()!=row['verified_pcm16_sha256']:raise ValueError('PCM hash differs')
        waves[row['sample_id']]=pcm.astype(np.float32)/32768
    ordered=sorted(enumerate(rows),key=lambda x:x[1]['duration_sec'])
    eos=model.generation_config.eos_token_id
    eos=[eos] if isinstance(eos,int) else list(eos or [])
    for attempt in range(args.rounds+1):
        rd=args.run/('round_00_base' if attempt==0 else f'round_{attempt:02d}')
        path=rd/'audit_predictions.jsonl'
        if path.exists():continue
        if attempt:
            while not (rd/'trained.json').exists():
                if (args.run/'results.json').exists():return
                time.sleep(5)
            state=torch.load(rd/'adapter.pt',map_location='cpu',weights_only=True)
            for name,value in state.items():parameters[name].data.copy_(value.to('cuda'))
        rd.mkdir(exist_ok=True)
        result=[None]*len(rows);started=time.monotonic()
        for offset in range(0,len(ordered),4):
            batch=ordered[offset:offset+4]
            inputs=processor(text=[wrapper._build_text_prompt('','English') for _ in batch],
                audio=[waves[r['sample_id']] for _,r in batch],return_tensors='pt',padding=True)
            inputs=inputs.to(model.device).to(torch.bfloat16)
            with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
                generated=model.generate(**inputs,do_sample=False,max_new_tokens=256)
            ids=generated.sequences[:,inputs['input_ids'].shape[1]:]
            texts=processor.batch_decode(ids,skip_special_tokens=True,clean_up_tokenization_spaces=False)
            for (index,row),tokens,text in zip(batch,ids.tolist(),texts):
                end=next((j for j,t in enumerate(tokens) if t in eos),None)
                count=end+1 if end is not None else len(tokens)
                status='empty' if not text.strip() else ('truncated' if end is None and count>=256 else 'ok')
                result[index]={'sample_id':row['sample_id'],'cluster':row['cluster'],'prediction':text.strip(),
                    'status':status,'generated_tokens':count}
            del inputs,generated,ids
            if offset==0 or (offset//4+1)%10==0:
                print(json.dumps({'event':'audit_cache','attempt':attempt,'done':min(offset+4,len(rows)),
                    'total':len(rows),'seconds':time.monotonic()-started}),flush=True)
        tmp=path.with_suffix('.worker.tmp')
        tmp.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in result))
        # Both workers may finish a deterministic cache concurrently. Unique
        # temp paths avoid rename conflicts; the frozen identities are equal.
        if path.exists():
            old=[json.loads(l) for l in path.open() if l.strip()]
            if old!=result:raise RuntimeError('Parallel audit predictions disagree')
            tmp.unlink()
        else:tmp.replace(path)
        print(json.dumps({'event':'audit_cache_complete','attempt':attempt,'seconds':time.monotonic()-started}),flush=True)


if __name__=='__main__':main()
