#!/usr/bin/env python3
"""Compute genuinely missing acoustic evidence on verified candidate waveforms.

One process owns one pinned model and reuses it across all candidate blocks.
Each completed batch is fsynced and checkpointed; restart truncates only the
uncommitted tail. The model is never replaced with duration or text proxies.
"""
from __future__ import annotations
import argparse
import concurrent.futures
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import uuid

from openasr_acoustic import CPU_FIELDS, MODEL_FIELDS, MODELS, valid_field
from prepare_openasr_acoustic_reuse import atomic, lock, read
from rsi_audio import read_wave
from rsi_data import digest

ROOT=Path(__file__).resolve().parents[1]
UPSTREAM=Path('/hpc_stor01/home/tao.liu01/codes/asr/sure-tagger')


def asset_hashes(config, main):
    paths=set()
    for key,value in config.items():
        if not isinstance(value,str) or not key.endswith(('_path','_dir')):continue
        path=Path(value)
        if not path.is_absolute():path=main/path
        if path.is_file():paths.add(path.resolve())
        elif path.is_dir():
            paths.update(p.resolve() for p in path.rglob('*') if p.is_file() and
                         p.suffix.lower() in ('.pt','.pth','.bin','.safetensors','.onnx','.tar','.json','.yaml','.toml'))
    return {str(path):digest(path) for path in sorted(paths)}


def _normalize_records(model, records, duration):
    """Validate a model result and return only its declared acoustic fields.

    This is deliberately shared by the batched and singleton DNSMOS paths.  A
    failed tool result is never converted to a default or clipped value.
    """
    if not isinstance(records, list):
        records=[records]
    failures=[r.to_record() for r in records if r.status=='failed']
    if failures:raise RuntimeError(json.dumps(failures,ensure_ascii=False))
    features={r.tag_path:r.value for r in records}
    if model=='vad':
        spans=features['basic_acoustic.silence_segments']
        silence=sum(s['end_sec']-s['start_sec'] for s in spans)
        features['basic_acoustic.silence_ratio']=round(silence/duration,6)
        features['basic_acoustic.speech_duration_sec']=round(max(0,duration-silence),6)
    selected={key:features.get(key) for key in MODEL_FIELDS[model]}
    if any(not valid_field(key,value) for key,value in selected.items()):
        raise ValueError('model returned incomplete/nonfinite acoustic evidence')
    return selected


def _normalize_dnsmos_raw(raw):
    """Keep the pinned DNSMOS model's finite calibrated regression outputs.

    The upstream adapter turns values outside its display range into failed
    ``ToolResult`` objects.  The preparation contract deliberately keeps the
    model output itself: range warnings are recorded beside the extraction
    row, while NaN/Inf/non-numeric values still fail closed.
    """
    if not isinstance(raw, dict):
        raise ValueError('DNSMOS output must be a mapping')
    mapping = {
        'sig': 'audio_quality.dnsmos_sig',
        'bak': 'audio_quality.dnsmos_bak',
        'ovrl': 'audio_quality.dnsmos_ovrl',
        'p808': 'audio_quality.dnsmos_p808',
    }
    selected = {}
    for source, path in mapping.items():
        value = raw.get(source)
        if not valid_field(path, value):
            raise ValueError('DNSMOS output missing/nonfinite field: ' + source)
        selected[path] = float(value)
    return selected


def dnsmos_range_warnings(features):
    """Return auditable warnings without altering finite model outputs."""
    warnings = []
    for path in MODEL_FIELDS['dnsmos']:
        value = features[path]
        if value < 1.0 or value > 5.0:
            warnings.append({
                'type': 'upstream_mos_range_warning',
                'field': path,
                'value': value,
                'expected_range': [1.0, 5.0],
                'policy': 'preserve_finite_pinned_model_output',
            })
    return warnings


def normalize(model,module,client,raw,path,duration):
    if model=='dnsmos':
        return _normalize_dnsmos_raw(raw)
    class Returned:
        def __getattr__(self,name):return lambda *args,**kwargs:raw
    if model=='recrir':
        from tagger.tools.room_acoustic.c50_estimator import run as c50
        from tagger.tools.room_acoustic.rt60_estimator import run as rt60
        value=module.normalize_rir_payload(raw,max_samples=32000)
        records=[c50(value),rt60(value)]
    else:
        records=module.run(str(path),duration_sec=duration,config=client.config,client=Returned())
    return _normalize_records(model,records,duration)


def normalize_single(model,module,client,path,duration):
    """Run one waveform through the upstream client after a bad batch result.

    DNSMOS's optimized ONNX batch path can expose an invalid score for one
    member of an otherwise valid batch.  Re-running that exact waveform through
    the upstream singleton client isolates batch alignment/runtime faults while
    retaining the same pinned model, GPU provider and score validation.  It is
    a real inference retry; invalid singleton output still fails closed.
    """
    if model=='recrir':
        from tagger.tools.room_acoustic.c50_estimator import run as c50
        from tagger.tools.room_acoustic.rt60_estimator import run as rt60
        value=module.normalize_rir_payload(client.estimate_rir(str(path)),max_samples=32000)
        records=[c50(value),rt60(value)]
    elif model=='dnsmos':
        return _normalize_dnsmos_raw(client.estimate(str(path)))
    else:
        records=module.run(str(path),duration_sec=duration,config=client.config,client=client)
    return _normalize_records(model,records,duration)


def load_model(args):
    main=args.upstream/'sure-tagger-main'
    sys.path.insert(0,str(main));os.chdir(main)
    path=args.upstream/'tools/acoustic_benchmark/adapters.py'
    spec=importlib.util.spec_from_file_location('rsi_verified_acoustic_adapters',path)
    adapter=importlib.util.module_from_spec(spec);spec.loader.exec_module(adapter)
    module,client,method,loader=adapter.create(args.model)
    config=client.config.to_record()
    binding={'model':args.model,'model_config':config,'model_assets_sha256':asset_hashes(config,main),
             'adapter_code_sha256':digest(path),'normalization_code_sha256':digest(Path(module.__file__))}
    if not binding['model_assets_sha256']:raise ValueError('no pinned local model assets found')
    loader()
    return adapter,module,client,method,binding


def canonical_audio(record,path):
    import numpy as np
    import soundfile as sf
    row=record['candidate'];wave=read_wave(row)
    if not np.isfinite(wave).all():raise ValueError('nonfinite candidate waveform: '+row['sample_id'])
    features={'audio_quality.clipping_ratio':float(np.mean(np.abs(wave)>=32767/32768)),
              'audio_quality.rms_amplitude':float(np.sqrt(np.mean(wave.astype(np.float64)**2))),
              'audio_quality.peak_amplitude':float(np.abs(wave).max())}
    # IEEE FLOAT WAV preserves the hash-verified samples; do not requantize.
    sf.write(path,wave,16000,subtype='FLOAT')
    return record,path,features


def needed_rows(path,model):
    with gzip.open(path,'rt') as stream:
        for line in stream:
            record=json.loads(line)
            if model in record['needed_models'] or model=='cpu' and record['missing_cpu_fields']:
                yield record


def infer_batch(args, runtime, prepared):
    adapter,module,client,method=runtime
    paths=[x[1] for x in prepared]
    if args.model in ('vad','aed') and args.mode=='optimized':
        from rsi_firered_batch import fire_batch
        return fire_batch(client,paths,aed=args.model=='aed',return_evidence=True)
    raw=adapter.infer(args.model,module,client,method,paths,args.mode,args.batch_size)
    return raw,[None]*len(raw)


def process_block(args,part,runtime,binding):
    source=part/'missing.jsonl.gz';parent=read(part/'done.json')
    source_hash=parent['files']['missing.jsonl.gz']
    if digest(source)!=source_hash:raise ValueError('missing acoustic worklist checksum differs')
    out=args.work_dir/'extracted'/args.model/part.name;out.mkdir(parents=True,exist_ok=True)
    contract={'model':binding,'input_sha256':source_hash,'parent_binding':parent['binding'],
              'inference_mode':args.mode,'batch_size':args.batch_size,
              'extractor_code_sha256':digest(Path(__file__)),'audio_loader_sha256':digest(Path(__file__).with_name('rsi_audio.py')),
              'dnsmos_range_policy':'preserve_finite_pinned_model_output'}
    if args.model in ('vad','aed') and args.mode=='optimized':
        from rsi_firered_batch import FRONTEND_POLICY, EMPTY_FRAME_POLICY
        contract['firered_batch_code_sha256']=digest(Path(__file__).with_name('rsi_firered_batch.py'))
        contract['firered_input_policy']=FRONTEND_POLICY
        contract['firered_zero_frame_policy']=EMPTY_FRAME_POLICY
    with lock(out/'output.lock'):
        if (out/'done.json').exists():
            done=read(out/'done.json')
            previous=done.get('contract', {})
            # A completed artifact is bound to the extractor hash that
            # produced it.  Keep it immutable across a later bug-fix release:
            # the input worklist, pinned model, mode, batch size and audio
            # loader must still match, while the recorded producer hash is
            # retained as provenance.  This lets already verified VAD/
            # Brouhaha outputs survive a DNSMOS-only retry.
            immutable_keys=('model','input_sha256','parent_binding',
                            'inference_mode','batch_size','audio_loader_sha256',
                            'firered_batch_code_sha256','firered_input_policy','firered_zero_frame_policy')
            compatible=all(previous.get(key)==contract.get(key) for key in immutable_keys)
            if not compatible or digest(out/'results.jsonl.gz')!=done['output_sha256']:
                raise ValueError('completed extraction contract/output changed')
            return done
        state_path=out/'state.json';output=out/'results.part.gz'
        if state_path.exists():
            state=read(state_path)
            if state['contract']!=contract:
                # A process can fail before committing its first batch (for
                # example while isolating a malformed DNSMOS batch).  Such an
                # empty checkpoint contains no model output to preserve, so a
                # code-contract update may safely restart it.  Once any bytes
                # are committed, the old contract remains immutable.
                if state.get('rows')==0 and state.get('offset')==0 and not state.get('chunks') and output.stat().st_size==0 and not (out/'done.json').exists():
                    state={'contract':contract,'rows':0,'offset':0,'chunks':[]};atomic(state_path,state)
                else:
                    raise ValueError('extraction resume contract changed')
        else:
            if output.exists():raise FileExistsError('unclaimed extraction output')
            state={'contract':contract,'rows':0,'offset':0,'chunks':[]};output.touch();atomic(state_path,state)
        with output.open('r+b') as stream:
            begin=0
            for chunk in state['chunks']:
                stream.seek(begin);data=stream.read(chunk['end']-begin)
                if hashlib.sha256(data).hexdigest()!=chunk['sha256']:raise ValueError('committed extraction chunk changed')
                begin=chunk['end']
            stream.truncate(state['offset']);stream.seek(state['offset'])
            iterator=iter(needed_rows(source,args.model))
            for _ in range(state['rows']):
                if next(iterator,None) is None:raise ValueError('extraction checkpoint exceeds worklist')
            with tempfile.TemporaryDirectory(prefix='rsi-acoustic-') as tmp,concurrent.futures.ThreadPoolExecutor(max_workers=args.cpu_workers) as loaders:
                while True:
                    batch=[]
                    for _ in range(args.batch_size):
                        row=next(iterator,None)
                        if row is None:break
                        batch.append(row)
                    if not batch:break
                    prepared=list(loaders.map(lambda item:canonical_audio(item[1],Path(tmp)/('%06d.wav'%item[0])),enumerate(batch)))
                    input_evidence=[None]*len(prepared)
                    if args.model=='cpu':values=[{} for _ in prepared]
                    else:
                        adapter,module,client,method=runtime
                        raw,input_evidence=infer_batch(args,runtime,prepared)
                        if len(raw)!=len(prepared) or len(input_evidence)!=len(prepared):raise ValueError('acoustic model lost batch rows')
                        values=[]
                        retry=[]
                        for index,((record,path,_),value) in enumerate(zip(prepared,raw)):
                            try:
                                values.append(normalize(args.model,module,client,value,path,record['candidate']['duration_sec']))
                            except (RuntimeError, ValueError) as batch_error:
                                # Keep the optimized path fast, but isolate a
                                # malformed member instead of aborting the
                                # whole model run.  DNSMOS is the only model
                                # with this recovery path; all other models
                                # retain their fail-fast behavior.
                                if args.model != 'dnsmos':
                                    raise
                                values.append(None)
                                retry.append((index,record,path,batch_error))
                        for index,record,path,batch_error in retry:
                            try:
                                values[index]=normalize_single(args.model,module,client,path,record['candidate']['duration_sec'])
                            except (RuntimeError, ValueError) as single_error:
                                raise RuntimeError(
                                    'DNSMOS batch result invalid; singleton retry failed for '
                                    + record['candidate']['sample_id'] + ': '
                                    + str(single_error)
                                ) from batch_error
                    before=stream.tell()
                    with gzip.GzipFile(fileobj=stream,mode='wb',filename='',mtime=0,compresslevel=1) as packed:
                        for (record,path,cpu),features,evidence in zip(prepared,values,input_evidence):
                            row=record['candidate'];result={'sample_id':row['sample_id'],'pcm_float32_sha256':row['pcm_float32_sha256'],
                                  'candidate_position_in_block':record['candidate_position_in_block'],'status':'ok','model':args.model,
                                  'features':features,'cpu_features':cpu,'pcm_reverified':True}
                            if args.model=='dnsmos':
                                result['validation_warnings']=dnsmos_range_warnings(features)
                            if evidence is not None:
                                result['model_input_evidence']=evidence
                            packed.write((json.dumps(result,separators=(',',':'),allow_nan=False)+'\n').encode());path.unlink()
                    stream.flush();os.fsync(stream.fileno());end=stream.tell();stream.seek(before);checksum=hashlib.sha256(stream.read(end-before)).hexdigest();stream.seek(end)
                    state['rows']+=len(batch);state['offset']=end;state['chunks'].append({'end':end,'sha256':checksum});atomic(state_path,state)
                    print(json.dumps({'event':'acoustic_batch_complete','model':args.model,'block':part.name,'rows':state['rows']}),flush=True)
        done={'contract':contract,'rows':state['rows'],'output_sha256':digest(output),'model':args.model,'block':part.name}
        published=out/'results.jsonl.gz'
        if published.exists():
            if digest(published)!=done['output_sha256']:raise ValueError('published acoustic output changed')
        else:os.link(output,published)
        atomic(out/'done.json',done)
        return done


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--model',choices=(*MODELS,'cpu'),required=True)
    p.add_argument('--work-dir',type=Path,default=ROOT/'runs/openasr_rsi_v2/acoustic');p.add_argument('--upstream',type=Path,default=UPSTREAM)
    p.add_argument('--batch-size',type=int,default=16);p.add_argument('--cpu-workers',type=int,default=6)
    p.add_argument('--mode',choices=('baseline','optimized'),default='optimized');p.add_argument('--worker-index',type=int,default=0);p.add_argument('--worker-count',type=int,default=1)
    p.add_argument('--block',type=int,action='append',help='Explicit block IDs; omit for the entire candidate pool')
    a=p.parse_args();a.work_dir=a.work_dir.resolve();a.upstream=a.upstream.resolve()
    if min(a.batch_size,a.cpu_workers,a.worker_count)<1 or not 0<=a.worker_index<a.worker_count:p.error('invalid worker/batch counts')
    if a.model=='cpu':runtime=None;binding={'model':'cpu','method':'verified waveform clipping/RMS/peak'}
    else:
        *runtime,binding=load_model(a)
    parts=sorted((a.work_dir/'candidate_parts').glob('[0-9]'*6))
    if not parts:raise ValueError('no prepared acoustic candidate worklists')
    for part in parts:
        i=int(part.name)
        if i%a.worker_count!=a.worker_index or a.block is not None and i not in a.block:continue
        done=read(part/'done.json');count=done['missing_models'].get(a.model,0) if a.model!='cpu' else done['counts'].get('missing_rows',0)
        if count:process_block(a,part,runtime,binding)

if __name__=='__main__':main()
