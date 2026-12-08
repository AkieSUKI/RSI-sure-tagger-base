"""Stage the official SONAR front ends, FP32 checkpoint tensors, and reference vectors."""
import argparse
import fcntl
import json
import os
import sqlite3
from pathlib import Path

from rsi_rounds import dump, sha
from sonar_score import Scorer, cache_key, local_cards


def pack_models(run, output):
    import torch
    from fetch_sonar import ASSETS
    output.mkdir(parents=True,exist_ok=True)
    with (output/'export.lock').open('a') as handle:
        fcntl.flock(handle,fcntl.LOCK_EX)
        if (output/'models.json').exists():
            return
        for name,(_,checksum) in ASSETS.items():
            if sha(run/'sonar_assets'/Path(name).name)!=checksum:
                raise ValueError(f'SONAR weight digest mismatch {name}')
        scorer=Scorer(run,3,8,24,cache_dir=output)
        manifest={}
        for kind in ('text','speech'):
            pipeline=getattr(scorer,kind)
            model=pipeline.model
            weights=model.state_dict()
            entry=dict(layers=len(model.encoder.layers))
            if kind=='text':
                frontend=model.encoder_frontend
                weights['portable.pos']=frontend.pos_encoder.freqs
                entry.update(scale=frontend.scale, pooling=str(model.pooling), max_tokens=frontend.pos_encoder.max_seq_len,
                             norm_order=str(model.encoder.layers[0].norm_order),pad_idx=pipeline.tokenizer.vocab_info.pad_idx)
            else:
                pool=model.encoder_pooler
                weights['portable.relative']=model.encoder.layers[0].self_attn.sdpa.pos_encoding.freqs
                weights['portable.pos']=pool.decoder_frontend.pos_encoder.freqs
                entry.update(scale=pool.decoder_frontend.scale, bos=pool.bos_idx,decoder_layers=len(pool.decoder.layers))
            if any(t.is_floating_point() and t.dtype!=torch.float32 for t in weights.values()):
                raise ValueError('unsupported checkpoint dtype')
            path=output/f'{kind}.pt'
            tmp=path.with_suffix('.tmp')
            torch.save(weights,tmp)
            os.replace(tmp,path)
            entry.update(path=str(path),sha256=sha(path))
            manifest[kind]=entry
            print(json.dumps(entry),flush=True)
            del weights,model,pipeline
            scorer.__dict__.pop(kind,None)
        dump(output/'models.json',dict(models=manifest, official=scorer.provenance))


def pack_inputs(run, request, dest):
    import numpy as np
    import torch
    from fairseq2.data.audio import WaveformToFbankConverter
    from fairseq2.data.tokenizers import load_tokenizer
    from rsi_audio import read_wave
    local_cards((run/'sonar_assets').resolve())
    torch.set_num_threads(2)
    tok=load_tokenizer('rover_sonar_text').create_encoder(lang='eng_Latn',device=torch.device('cpu'))
    fbank=WaveformToFbankConverter(num_mel_bins=80,waveform_scale=2**15,channel_last=True,standardize=True,
                                  device=torch.device('cpu'),dtype=torch.float32)
    dest.parent.mkdir(parents=True,exist_ok=True)
    with sqlite3.connect(dest,timeout=120) as db, request.open() as stream:
        db.execute('create table if not exists inputs(k text primary key,n int,v blob)')
        for count,line in enumerate(stream,1):
            row=json.loads(line)
            k=row['key']
            if db.execute('select 1 from inputs where k=?',(k,)).fetchone():
                continue
            if k[0]=='t':
                if k!=cache_key('t',row['text']): raise ValueError('text key mismatch')
                val=tok(row['text'])[:514].numpy().astype('<i4',copy=False)
            else:
                if k!=cache_key('a',row['audio']['pcm_float32_sha256']): raise ValueError('audio key mismatch')
                wave=torch.from_numpy(read_wave(row['audio'])).reshape(-1,1)
                val=fbank(dict(waveform=wave,sample_rate=16000.,format=-1))['fbank'].numpy().astype('<f4',copy=False)
            db.execute('insert into inputs values(?,?,?)',(k,len(val),val.tobytes()))
            if count%64==0:
                db.commit()
            if count%2000==0:
                print('packed inputs',count,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--request',type=Path)
    p.add_argument('--dest',type=Path)
    a=p.parse_args()
    run=a.run.resolve()
    if a.request:
        pack_inputs(run,a.request,a.dest)
        # Native fairseq2n destructors can segfault after successful processing.
        # All database commits must be durable and every blob well-formed first.
        with sqlite3.connect(a.dest,timeout=90) as verified:
            bad=verified.execute("""select count(*) from inputs where n<=0 or
                length(v) != (case when substr(k,1,1)='t' then n*4 else n*320 end)""").fetchone()[0]
            if bad: raise ValueError(f'{bad} incomplete official features')
        import sys
        print('committed official features',flush=True)
        sys.stderr.flush()
        os._exit(0)
    else: pack_models(run,run/'sonar_portable')
