#!/usr/bin/env python3
"""Compute cosine similarity from Meta's English SONAR speech and multilingual text encoders."""
import argparse
from functools import cached_property
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import time

from rsi_rounds import dump, rows, text_hash, write_rows


def local_cards(assets):
    cards = assets/'cards'
    cards.mkdir(exist_ok=True)
    text = (assets/'sonar_text_encoder.pt').as_uri()
    speech = (assets/'sonar_speech_encoder_eng.pt').as_uri()
    spm = (assets/'sentencepiece.source.256000.model').as_uri()
    content = (
        f'name: rover_sonar_en_speech\nbase: sonar_speech_encoder_eng\ncheckpoint: "{speech}"\n'
        f'---\nname: rover_sonar_text\nbase: text_sonar_basic_encoder\ncheckpoint: "{text}"\ntokenizer: "{spm}"\n')
    card = cards/'local.yaml'
    if not card.exists() or card.read_text() != content:
        temp = cards/f'.local.{os.getpid()}.tmp'
        temp.write_text(content)
        temp.replace(card)
    os.environ['FAIRSEQ2_USER_ASSET_DIR']=str(cards)
    os.environ['FAIRSEQ2_CACHE_DIR']=str(assets/'cache')


def cache_key(kind, value):
    return kind + hashlib.sha256(value.encode()).hexdigest()


def warm_audit_text(run, threads, text_batch):
    import fcntl
    stage = run/'precompute/audit_sonar_text'
    stage.mkdir(parents=True,exist_ok=True)
    with (stage/'worker.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        # This audio/text-only manifest was projected for audit READ precomputation.
        projected = {}
        with (run/'precompute/audit_read/baseline_candidates.jsonl').open() as stream:
            for line in stream:
                row = json.loads(line)
                sid = row['sample_id']
                if sid in projected:
                    raise ValueError('duplicate audit ID')
                projected[sid] = row['texts']
        texts = {s for expert_texts in projected.values() for s in expert_texts.values() if isinstance(s,str)}
        scorer = Scorer(run,threads,1,text_batch,cache_dir=stage)
        binding = dict(rows=len(projected), distinct_texts=len(texts), projected_sha256=text_hash(projected),
                       cache=scorer.cache.name, provenance=scorer.provenance)
        marker = stage/'start.json'
        if marker.exists():
            initial = json.loads(marker.read_text())
            if any(initial[k] != v for k,v in binding.items()):
                raise ValueError('cannot resume audit text work with different model or text')
        else:
            initial = dict(**binding,started_unix=time.time(),threads=threads,projected_fields=['sample_id','texts'])
            dump(marker,initial)
        remaining = sorted((s for s in texts if scorer.get(cache_key('t',s)) is None),key=lambda s:(len(s),s))
        finished = len(texts)-len(remaining)
        print(json.dumps(dict(total=len(texts),already_cached=finished,threads=threads)),flush=True)
        for batch in scorer.encode_texts(remaining):
            finished+=batch
            print(json.dumps(dict(completed_texts=finished,total=len(texts),elapsed_seconds=time.time()-initial['started_unix'])),flush=True)
        stored = {key for key,size in scorer.db.execute('select k,length(v) from vectors') if size==4096}
        if stored!={cache_key('t',s) for s in texts}:
            raise ValueError('audit text cache coverage or dimension differs')
        dump(stage/'verified.json',dict(**initial,new_keys={'t':len(texts)},elapsed_seconds=time.time()-initial['started_unix']))


class Scorer:
    def __init__(self, run, threads, audio_batch, text_batch, round_two=False, cache_dir=None):
        import torch
        local_cards((run/'sonar_assets').resolve())
        from fetch_sonar import ASSETS
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        self.audio_batch = audio_batch
        self.text_batch = text_batch
        models = hashlib.sha256(json.dumps(ASSETS,sort_keys=True).encode()).hexdigest()[:16]
        cache = (cache_dir or run/'sonar_assets')/f'vectors-{models}-fp32-v1.sqlite'
        if round_two:
            # The audit audio producer checks its cache for unexpected text writes.
            # Take a consistent snapshot of the initial vectors for round two.
            local = run/'round2/sonar_cache'/cache.name
            local.parent.mkdir(parents=True, exist_ok=True)
            if not local.exists() and cache.is_file():
                temp = local.with_suffix(f'.{os.getpid()}.tmp')
                with sqlite3.connect(cache.as_uri()+'?mode=ro', uri=True) as src, sqlite3.connect(temp) as dst:
                    src.backup(dst, pages=512, sleep=.05)
                dst.close()
                src.close()
                temp.replace(local)
            cache = local
        self.db = sqlite3.connect(cache, timeout=90)
        self.cache = cache
        self.db.execute('CREATE TABLE IF NOT EXISTS vectors(k TEXT PRIMARY KEY, v BLOB NOT NULL)')
        self.provenance = dict(models={name:sha for name,(_,sha) in ASSETS.items()}, source_lang='eng_Latn',
                               cosine=True, dtype='float32', speech_encoder='sonar_speech_encoder_eng')

    @cached_property
    def speech(self):
        import torch
        from sonar.inference_pipelines.speech import SpeechToEmbeddingModelPipeline
        return SpeechToEmbeddingModelPipeline(encoder='rover_sonar_en_speech', device=torch.device('cpu'))

    @cached_property
    def text(self):
        import torch
        from sonar.inference_pipelines.text import TextToEmbeddingModelPipeline
        return TextToEmbeddingModelPipeline(encoder='rover_sonar_text', tokenizer='rover_sonar_text',
                                            device=torch.device('cpu'))

    def get(self, key):
        import numpy as np
        v = self.db.execute('SELECT v FROM vectors WHERE k=?',(key,)).fetchone()
        return None if v is None else np.frombuffer(v[0],dtype='<f4')

    def put(self, keys, values):
        import torch
        vecs = values.detach().float().cpu()
        if vecs.ndim != 2 or len(vecs)!=len(keys) or not torch.isfinite(vecs).all() or (vecs.norm(dim=-1)<=0).any():
            raise ValueError('invalid SONAR embedding')
        normalized = torch.nn.functional.normalize(vecs,dim=-1).numpy().astype('<f4',copy=False)
        with self.db:
            self.db.executemany('INSERT OR REPLACE INTO vectors(k,v) VALUES (?,?)',
                                ((k,a.tobytes()) for k,a in zip(keys,normalized)))

    def encode_texts(self, texts):
        import torch
        for i in range(0,len(texts),self.text_batch):
            block=texts[i:i+self.text_batch]
            with torch.inference_mode():
                vectors=self.text.predict(block,source_lang='eng_Latn',batch_size=len(block))
            self.put([cache_key('t',s) for s in block],vectors)
            yield len(block)

    def import_audit_texts(self, stage, texts):
        """Import committed same-model vectors for the raw final expert texts."""
        import numpy as np
        receipt = stage/'start.json'
        private = stage/self.cache.name
        if not private.is_file() or not receipt.is_file():
            return 0
        identity = json.loads(receipt.read_text())
        if identity['cache'] != self.cache.name or identity['provenance'] != self.provenance:
            raise ValueError('audit text cache uses a different SONAR model or precision')
        needed = {cache_key('t',s) for s in texts}
        values = []
        with sqlite3.connect(private.as_uri()+'?mode=ro', uri=True, timeout=90) as db:
            for key in needed:
                if self.get(key) is not None:
                    continue
                rec = db.execute('select v from vectors where k=?',(key,)).fetchone()
                if rec:
                    vector = np.frombuffer(rec[0],dtype='<f4')
                    if vector.shape!=(1024,) or not np.isclose(np.linalg.norm(vector),1.,atol=2e-5):
                        raise ValueError(f'invalid audit text vector {key}')
                    values.append((key,rec[0]))
        with self.db:
            self.db.executemany('insert or ignore into vectors(k,v) values(?,?)',values)
        return len(values)

    def score(self, source, name, limit=0, text_stage=None):
        import numpy as np
        import torch
        from rsi_audio import read_wave
        data = rows(source/f'{name}.jsonl')
        if limit:
            data=data[:limit]
        start=time.monotonic()
        def audio_key(row):
            return cache_key('a',row['pcm_float32_sha256'])
        def text_key(s):
            return cache_key('t',s)
        missing = {audio_key(r):r for r in data if self.get(audio_key(r)) is None}
        audios=sorted(missing.items(),key=lambda kv:kv[1]['duration_sec'])
        imported = 0
        if text_stage:
            all_texts = {s for r in data for s in r['texts'].values() if isinstance(s,str)}
            imported = self.import_audit_texts(text_stage,all_texts)
        texts = sorted({s for r in data for s in r['texts'].values() if isinstance(s,str) and self.get(text_key(s)) is None},key=len)
        print(json.dumps(dict(split=name,audio_cache_misses=len(audios),text_cache_misses=len(texts))),flush=True)
        for i in range(0,len(audios),self.audio_batch):
            block=audios[i:i+self.audio_batch]
            waves=[torch.from_numpy(read_wave(r)).unsqueeze(0) for _,r in block]
            with torch.inference_mode():
                vectors=self.speech.predict(waves,batch_size=len(block))
            self.put([k for k,_ in block],vectors)
            if i%(self.audio_batch*5)==0:
                print(json.dumps(dict(split=name,audio_done=i+len(block),total=len(audios),seconds=time.monotonic()-start)),flush=True)
        for _ in self.encode_texts(texts):
            pass
        result=[]
        for row in data:
            audio=self.get(audio_key(row))
            cosine={e:float(np.clip(np.dot(audio,self.get(text_key(s))),-1,1))
                    for e,s in row['texts'].items() if isinstance(s,str)}
            result.append(dict(sample_id=row['sample_id'],texts_sha256=text_hash(row['texts']),sonar=cosine))
        stem=name + ('.smoke' if limit else '') + '.sonar'
        write_rows(source/f'{stem}.jsonl',result)
        dump(source/f'{stem}.receipt.json',dict(self.provenance,examples=len(result),seconds=time.monotonic()-start,
                                               imported_audit_text_vectors=imported))
        print(json.dumps(dict(completed=name,rows=len(result),seconds=time.monotonic()-start)),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--source',type=Path)
    p.add_argument('--splits',nargs='+')
    p.add_argument('--warm-audit-text',action='store_true')
    p.add_argument('--threads',type=int,default=6)
    p.add_argument('--audio-batch',type=int,default=8)
    p.add_argument('--text-batch',type=int,default=24)
    p.add_argument('--limit',type=int,default=0)
    a=p.parse_args()
    run=a.run.resolve()
    if a.warm_audit_text:
        return warm_audit_text(run,a.threads,a.text_batch)
    if not a.source or not a.splits:
        p.error('--source and --splits are required for scoring')
    score=Scorer(run,a.threads,a.audio_batch,a.text_batch,round_two=a.source.resolve()==run/'round1/next')
    for name in a.splits:
        stage=run/'precompute/audit_sonar_text' if name=='audit' and a.source.resolve()==run/'round2/next' else None
        score.score(a.source,name,a.limit,text_stage=stage)


if __name__=='__main__':
    main()
