"""Decode an epoch-2 model shard with the official wrapper and the Base batching policy."""
import argparse
import fcntl
import gzip
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'pipeline'), str(HERE)]

from qwen3_full_dev_worker import (atomic_text, batches, log, predictions,
                                   prefetch, read_shard, transcribe)
from report_qwen3_dev_wer_distribution import sha256


def decode(args):
    model = args.model
    if not (model / 'TRAINING_COMPLETE.json').exists():
        raise RuntimeError(f'training incomplete: {model}')
    receipt = json.loads((model / 'TRAINING_COMPLETE.json').read_text())
    if (receipt.get('status') != 'complete' or receipt.get('epochs') != 2 or
            receipt.get('learning_rate') != 1e-6 or
            Path(receipt['train_file']).resolve() != (model.parent / 'train.jsonl').resolve()):
        raise RuntimeError(f'wrong training recipe for this comparison: {model}')
    weights = {p.name:[p.stat().st_size, p.stat().st_mtime_ns] for p in model.glob('model*.safetensors')}
    if not weights:
        raise ValueError(f'missing final model weights in {model}')
    rows, mhash = read_shard(args.manifest, args.rank, args.world_size)
    expected = {r['sample_id'] for r in rows}
    output = args.output
    partial = output.with_suffix('.partial.jsonl')
    contract = output.with_suffix('.binding.json')
    binding = dict(model=str(model.resolve()), weights=weights, config_sha256=sha256(model/'config.json'),
                   manifest_sha256=mhash, worker_sha256=sha256(Path(__file__)),
                   core_sha256=sha256(ROOT / 'pipeline' / 'qwen3_full_dev_worker.py'),
                   rank=args.rank, world_size=args.world_size,
                   language='English', max_new_tokens=256, batch_size=48,
                   max_batch_seconds=560, dtype='bfloat16')
    if contract.exists():
        if json.loads(contract.read_text()) != binding:
            raise ValueError(f'stale prediction contract: {contract}')
    elif partial.exists() or output.exists():
        raise ValueError('refusing unbound existing predictions')
    else:
        atomic_text(contract,json.dumps(binding,indent=2)+'\n')
    cached=predictions(output if output.is_file() else partial,expected,journal=not output.exists())
    if output.exists():
        if cached.keys()!=expected:
            raise ValueError('published output coverage mismatch')
        return
    pending=[r for r in rows if r['sample_id'] not in cached]
    if pending:
        import torch
        from qwen_asr import Qwen3ASRModel
        if not torch.cuda.is_available() or torch.cuda.device_count()!=1:
            raise RuntimeError('decode worker requires exactly one visible card')
        wrapper = Qwen3ASRModel.from_pretrained(str(model), dtype=torch.bfloat16, device_map='cuda:0',
                   max_inference_batch_size=48, max_new_tokens=256, local_files_only=True)
        wrapper.model.eval()
        with partial.open('a', encoding='utf-8') as out:
            for batch, waves in prefetch(batches(pending,48,560),4,3):
                texts=transcribe(wrapper,waves,torch)
                for row, text in zip(batch,texts):
                    sid=row['sample_id']
                    result={'sample_id':sid,'prediction':text,'status':'ok' if text else 'empty'}
                    out.write(json.dumps(result,ensure_ascii=False)+'\n')
                    cached[sid]=result
                out.flush()
                os.fsync(out.fileno())
                log('decode',rank=args.rank, done=len(cached),total=len(expected))
    if cached.keys()!=expected:
        raise ValueError('incomplete decode')
    tmp=output.with_suffix('.tmp')
    with gzip.open(tmp,'wt',encoding='utf-8') as out:
        for row in rows:
            out.write(json.dumps(cached[row['sample_id']], ensure_ascii=False)+'\n')
    tmp.replace(output)
    partial.unlink(missing_ok=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('model','manifest','output'):
        p.add_argument('--'+key,required=True,type=Path)
    for key in ('rank','world-size'):
        p.add_argument('--'+key,required=True,type=int)
    a=p.parse_args()
    if not 0 <= a.rank < a.world_size:
        p.error('bad rank')
    a.output.parent.mkdir(exist_ok=True,parents=True)
    with a.output.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        decode(a)
