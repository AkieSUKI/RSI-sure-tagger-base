"""Single HIP card worker. Train an adapter, evaluate it, then decode with the accepted checkpoint."""
import contextlib
import gc
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import random
import signal
import sqlite3
import sys
import time
import uuid
from unittest.mock import patch

from rsi_rounds import LRS, dir_for, dump, read_json, rows, select_expert, sha, write_rows

TRAIN_BATCH = {'canary_qwen_2_5b': 8, 'hojo_asr_v1': 8, 'ark_asr_3b': 8,
               'parakeet_tdt_0_6b_v2': 4, 'qwen3_asr_1_7b_hf': 8}
DECODE_BATCH = {'canary_qwen_2_5b': 24, 'hojo_asr_v1': 24, 'ark_asr_3b': 24,
                'parakeet_tdt_0_6b_v2': 48, 'qwen3_asr_1_7b_hf': 32}


def pad(sequences, value=0):
    import torch
    return torch.nn.utils.rnn.pad_sequence(sequences, batch_first=True, padding_value=value)


def loss_hf(backend, decoder, waves, labels):
    import torch
    from backends import _ark_lengths, _pad
    ark = backend.expert == 'ark_asr_3b'
    items = [decoder.prepare(wave) for wave in waves]
    tokenizer = backend.processor.tokenizer
    ids, targets = [], []
    for item, label in zip(items, labels):
        prefix = item['input_ids'][0]
        suffix = tokenizer.encode(label, add_special_tokens=False) + [tokenizer.eos_token_id]
        target = torch.tensor(suffix, dtype=prefix.dtype)
        ids.append(torch.cat((prefix, target)))
        targets.append(torch.cat((torch.full_like(prefix, -100), target)))
    label_tensor = pad(targets, -100).to('cuda')
    mask = pad([torch.ones_like(x) for x in ids]).to('cuda')
    feature = 'audios' if ark else 'input_features'
    inputs = dict(input_ids=pad(ids, tokenizer.pad_token_id or 0).to('cuda'),
                  attention_mask=mask, labels=label_tensor, use_cache=False)
    inputs[feature] = _pad([x[feature] for x in items], 0.).to(device='cuda',dtype=torch.bfloat16)
    if not ark:
        inputs['input_features_mask'] = _pad([x['input_features_mask'] for x in items], 0).to('cuda')
    mdl = backend.model if ark or not hasattr(backend.model,'thinker') else backend.model.thinker
    hook = _ark_lengths(mdl, [x[feature].shape[-1] for x in items]) if ark else contextlib.nullcontext()
    with hook, torch.autocast('cuda', dtype=torch.bfloat16), torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        return mdl(**inputs).loss, sum(len(t[t != -100]) for t in targets)


def loss_canary(backend, waves, labels):
    import torch
    from nemo.collections.common.prompts import PromptFormatter
    from nemo.collections.speechlm2.data.salm_dataset import left_collate_vectors
    m = backend.model
    formatter = PromptFormatter.resolve(m.cfg.prompt_format)(m.tokenizer)
    tokens = [formatter.encode_dialog([{'role':'user','content':f'Transcribe the following: {m.audio_locator_tag}'},
                                      {'role':'assistant','content':label}]) for label in labels]
    batch = dict(audios=pad([torch.from_numpy(w) for w in waves]).cuda(),
                 audio_lens=torch.tensor([len(w) for w in waves], device='cuda'),
                 input_ids=left_collate_vectors([v['input_ids'] for v in tokens], padding_value=m.text_pad_id).cuda(),
                 loss_mask=left_collate_vectors([v['mask'] for v in tokens], padding_value=False).cuda().bool())
    with torch.autocast('cuda',dtype=torch.bfloat16):
        inp = m.prepare_inputs(batch)
        logits = m(inp['input_embeds'], attention_mask=inp['attention_mask'])['logits']
        return (torch.nn.functional.cross_entropy(logits.flatten(0,1), inp['target_ids'].flatten(), ignore_index=-100),
                int(inp['target_ids'].ne(-100).sum().item()))


def loss_hojo(backend, decoder, waves, labels):
    import torch
    m = backend.model
    feats = [decoder.prepare(w) for w in waves]
    with m.autocast_context(dtype=torch.bfloat16):
        speech, mask = m.encode_speech(pad(feats).cuda(), torch.tensor([len(x) for x in feats], device='cuda'))
        seq, labs = [], []
        embed = m.decoder_model.get_input_embeddings()
        bos = embed(torch.tensor([m.bos_token_id],device='cuda'))
        for i,label in enumerate(labels):
            ids = m.tokenizer.encode(label, add_special_tokens=False) + [m.tokenizer.eos_token_id]
            ids = torch.tensor(ids, device='cuda',dtype=torch.long)
            spoken = speech[i,mask[i].bool()]
            seq.append(torch.cat((bos, spoken, embed(ids))))
            labs.append(torch.cat((ids.new_full((1+len(spoken),),-100), ids)))
        inp = pad(seq)
        attn = pad([torch.ones(len(x), device='cuda', dtype=torch.long) for x in seq])
        weight = sum(len(l[l != -100]) for l in labs)
        return m.decoder_model(inputs_embeds=inp, attention_mask=attn, labels=pad(labs,-100), use_cache=False).loss, weight


def batch_loss(backend, decoder, waves, labels):
    if backend.expert == 'parakeet_tdt_0_6b_v2':
        from train_parakeet_ddp import loss_batch
        value = loss_batch(backend, backend.model.joint, waves, labels)
        reduction = backend.model.loss.tdt.reduction
        if reduction in ('mean_batch','mean'):
            return value, len(labels)
        if reduction == 'mean_volume':
            return value, sum(len(backend.model.tokenizer.text_to_ids(label)) for label in labels)
        if reduction == 'sum':
            return value, None
        raise ValueError(f'unsupported Parakeet loss reduction {reduction}')
    if backend.expert == 'canary_qwen_2_5b':
        return loss_canary(backend, waves, labels)
    if backend.expert == 'hojo_asr_v1':
        return loss_hojo(backend, decoder, waves, labels)
    return loss_hf(backend, decoder, waves, labels)


def phase(worker, name):
    obj = dict(phase=name, time=time.time())
    dump(worker/'phase.json', obj)
    external = os.getenv('RSI_PHASE_FILE')
    if external:
        dump(Path(external), obj)
    print(json.dumps({'event':'phase', **obj}),flush=True)


def positive_env(name, default):
    value = int(os.environ.get(name, default))
    if value < 1:
        raise ValueError(f'{name} must be positive')
    return value


def device_oom(error):
    import torch
    return isinstance(error, torch.OutOfMemoryError) or any(
        phrase in str(error).lower() for phrase in ('out of memory', 'hiperroroutofmemory'))


def event(attempt, kind, **details):
    record = dict(time=time.time(), event=kind, **details)
    with (attempt/'events.jsonl').open('a') as stream:
        stream.write(json.dumps(record, allow_nan=False) + '\n')
    print(json.dumps(record), flush=True)


def retry_memory(torch):
    gc.collect()
    torch.cuda.empty_cache()


def accumulate_gradients(backend, decoder, group, waves, microbatch, branch_sample, sum_reduction):
    """Accumulate native gradient sums, leaving normalization to the optimizer batch."""
    import torch
    numerator = 0.
    denominator = 0
    for start in range(0,len(group),microbatch):
        chunk = group[start:start+microbatch]
        # The canonical HIP TDT loss selects RNNT vs TDT once per optimizer batch.
        # Reuse that draw for every physical microbatch, including OOM retries.
        branch = (patch('rsi_tdt_loss.random.uniform',return_value=branch_sample)
                  if branch_sample is not None else contextlib.nullcontext())
        with branch:
            value, weight = batch_loss(backend,decoder,[waves[r['sample_id']] for r in chunk],
                                       [r['label'] for r in chunk])
        if (weight is None) != sum_reduction:
            raise ValueError('native loss reduction differs from the model configuration')
        if not torch.isfinite(value) or (weight is not None and weight <= 0):
            raise RuntimeError('empty target or nonfinite native loss')
        scale = 1 if weight is None else weight
        (value * scale).backward()
        numerator += float(value.detach()) * scale
        denominator += scale
    return numerator, denominator


def backward_block(backend, decoder, group, waves, microbatch, branch_sample):
    sum_reduction = backend.expert == 'parakeet_tdt_0_6b_v2' and backend.model.loss.tdt.reduction == 'sum'
    numerator, denominator = accumulate_gradients(backend, decoder, group, waves, microbatch,
                                                  branch_sample, sum_reduction)
    denominator = 1 if sum_reduction else denominator
    for p in backend.trainable.values():
        if p.grad is not None:
            p.grad.div_(denominator)
    return numerator / denominator


def train(backend, decoder, manifest, worker, binding, attempt):
    import torch
    from rsi_audio import read_wave
    data = rows(manifest)
    if not all(r['train_target_type'] == 'weighted_rover_pseudo_label' and r['label'].strip() for r in data):
        raise ValueError('non-ROVER target in expert training manifest')
    batch = binding['train_batch']
    # Shuffle minibatches after bucketing by duration to limit wasted padding.
    ordered = sorted(data, key=lambda r:(r['duration_sec'], r['sample_id']))
    blocks = [ordered[i:i+batch] for i in range(0,len(ordered),batch)]
    random.Random(binding['seed']).shuffle(blocks)
    with ThreadPoolExecutor(max_workers=6) as pool:
        waves = dict(zip((r['sample_id'] for r in ordered),pool.map(read_wave,ordered)))
    backend._training_mode()
    # The intended loss for an example should not depend on the physical microbatch.
    # Keep native gradients enabled, while disabling stochastic dropout and BN buffer updates.
    backend.model.eval()
    optimizer = torch.optim.AdamW(backend.trainable.values(), lr=LRS[backend.expert], weight_decay=0.,foreach=False)
    original = {n:p.detach().to(device='cpu',copy=True) for n,p in backend.trainable.items()}
    history = []
    phase(worker,'train')
    microbatch = min(batch, positive_env('RSI_TRAIN_MICROBATCH',batch))
    for i, group in enumerate(blocks):
        branch = random.uniform(0,1) if backend.expert == 'parakeet_tdt_0_6b_v2' else None
        while True:
            optimizer.zero_grad(set_to_none=True)
            try:
                loss = backward_block(backend,decoder,group,waves,microbatch,branch)
            except RuntimeError as exc:
                if not device_oom(exc) or min(len(group),microbatch) == 1:
                    raise
                previous = min(microbatch,len(group))
                microbatch = max(1, previous//2)
                event(attempt,'oom_train_retry',step=i+1,previous_microbatch=previous,
                      next_microbatch=microbatch,logical_batch=len(group),error=str(exc)[:400])
            else:
                break
            # Leave the except clause first to release the failed forward's traceback tensors.
            optimizer.zero_grad(set_to_none=True)
            retry_memory(torch)
        norm = torch.nn.utils.clip_grad_norm_(backend.trainable.values(),1.,error_if_nonfinite=True)
        optimizer.step()
        item = dict(step=i+1,rows=len(group),microbatch=microbatch,loss=loss,grad_norm=float(norm))
        history.append(item)
        print(json.dumps(item), flush=True)
    phase(worker,'save')
    state = backend._adapter_state()
    if not all(torch.isfinite(v).all() for v in state.values()) or not any(
            not torch.equal(v, state[k]) for k,v in original.items()):
        raise RuntimeError('invalid or unchanged adapter after training')
    tmp = worker/'adapter.pt.tmp'
    torch.save(state,tmp)
    tmp.replace(worker/'adapter.pt')
    dump(worker/'training.json', dict(binding=binding,adapter_sha256=sha(worker/'adapter.pt'),
         epochs=1,rows=len(data),steps=len(history),history=history,lr=LRS[backend.expert],
         mode="trainable adapter gradients with frozen BN/dropout",physical_microbatch=microbatch))


def decode(backend, decoder, manifest, worker, mode, batch, attempt, adapter_sha):
    '''Commit completed hypotheses by ID. A new batch or prefetch profile can resume them.'''
    from rsi_expert_worker_batched import BatchedDecoder
    import torch
    source = sorted(rows(manifest),key=lambda r:(r['duration_sec'],r['sample_id']))
    batch_size = batch
    readers = positive_env('RSI_DECODE_READERS',6)
    prefetch = positive_env('RSI_DECODE_PREFETCH',2)
    width = batch * 2
    binding = {'manifest_sha256':sha(manifest), 'model':str(backend.expert),
               'adapter_sha256':adapter_sha, 'decoder':'five_native_batched_v1'}
    backend.model.eval()
    db = sqlite3.connect(worker/f'{mode}_resume.sqlite',timeout=60)
    try:
        db.execute('CREATE TABLE IF NOT EXISTS identity (binding TEXT NOT NULL)')
        db.execute('CREATE TABLE IF NOT EXISTS predictions (sample_id TEXT PRIMARY KEY, prediction TEXT NOT NULL)')
        old = db.execute('SELECT binding FROM identity').fetchone()
        if old is None:
            with db:
                db.execute('INSERT INTO identity VALUES (?)',(json.dumps(binding,sort_keys=True),))
        elif json.loads(old[0]) != binding:
            raise ValueError(f'decode resume state differs from {binding}')
        done = {record[0] for record in db.execute('SELECT sample_id FROM predictions')}
        pending = [r for r in source if r['sample_id'] not in done]
        groups = [pending[i:i+width] for i in range(0,len(pending),width)]
        event(attempt,'decode_resume',split=mode,committed=len(done),pending=len(pending),
              requested_batch=batch,readers=readers,prefetch=prefetch)
        batched = BatchedDecoder(decoder, batch_size=batch_size, prep_workers=readers)
        try:
            with ThreadPoolExecutor(max_workers=prefetch) as pool, torch.inference_mode():
                jobs = {i:pool.submit(batched.prepare_batch,group)
                        for i,group in enumerate(groups[:prefetch])}
                phase(worker, 'decode')
                for n,group in enumerate(groups):
                    prepared = jobs.pop(n).result()
                    future_index = n+prefetch
                    if future_index < len(groups):
                        jobs[future_index] = pool.submit(batched.prepare_batch,groups[future_index])
                    while True:
                        try:
                            values = batched.generate_prepared(prepared)
                        except RuntimeError as exc:
                            if not device_oom(exc) or min(batch_size,len(prepared.pieces)) <= 1:
                                raise
                            previous = min(batch_size,len(prepared.pieces))
                            batch_size = max(1, previous//2)
                            batched.batch_size = batch_size
                            event(attempt,'oom_decode_retry',split=mode,window=n,previous_batch=previous,
                                  next_batch=batch_size,error=str(exc)[:400])
                        else:
                            break
                        retry_memory(torch)
                    if len(values) != len(group):
                        raise RuntimeError('incomplete batched decoding')
                    with db:
                        db.executemany('INSERT INTO predictions VALUES (?,?)',
                                       ((r['sample_id'],v) for r,v in zip(group,values)))
                    event(attempt,'decoded',split=mode,window=n,rows=len(values),actual_batch=batch_size)
        finally:
            batched.close()
        outputs = dict(db.execute('SELECT sample_id,prediction FROM predictions'))
        if set(outputs) != {r['sample_id'] for r in source}:
            raise ValueError('committed decode coverage differs from the current manifest')
        write_rows(worker/f'{mode}_predictions.jsonl',
                   (dict(sample_id=r['sample_id'],prediction=outputs[r['sample_id']]) for r in source))
    finally:
        db.close()


def work(run, iteration, expert, model, attempt):
    from nemo_runtime import prepare_nemo_audio
    prepare_nemo_audio(expert)
    import numpy as np
    import torch
    from rsi_expert_worker import Backend
    from backends import ExpertDecoder
    if not torch.cuda.is_available() or not torch.version.hip:
        raise RuntimeError('the GPU action requires ROCm/HIP')
    seed = 20261202 + iteration
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS','3')))
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    dest = dir_for(run,iteration)
    worker = dest/'experts'/expert
    parent = '' if iteration == 1 else read_json(dir_for(run,1)/'iteration.json')['accepted_adapters'][expert]
    binding = dict(model=str(model),parent_sha256=sha(parent) if parent else None,
                   train_sha256=sha(dest/'train.jsonl'),seed=seed,train_batch=int(os.environ.get('RSI_TRAIN_BATCH',TRAIN_BATCH[expert])),
                   expert=expert,iteration=iteration)
    if binding['train_batch'] < 1:
        raise ValueError('batch must be positive')
    decode_batch = positive_env('RSI_DECODE_BATCH',DECODE_BATCH[expert])
    phase(worker,'load')
    if (worker/'complete.json').exists():
        if read_json(worker/'complete.json')['binding'] != binding:
            raise ValueError('completed GPU worker has a different training contract')
        event(attempt,'already_complete')
        return
    event(attempt,'load_model',model=str(model),training_receipt_present=(worker/'training.json').is_file())
    backend = Backend(expert, str(model))
    decoder = ExpertDecoder(expert, backend)
    if not (worker/'training.json').is_file():
        backend.load_adapter(parent)
        train(backend,decoder,dest/'train.jsonl',worker,binding,attempt)
    else:
        old = read_json(worker/'training.json')
        if old['binding'] != binding or old['adapter_sha256'] != sha(worker/'adapter.pt'):
            raise ValueError('saved adapter does not match the current training contract')
        event(attempt,'reuse_training',adapter_sha256=old['adapter_sha256'])
    backend.load_adapter(worker/'adapter.pt')
    if not (worker/'validation_predictions.jsonl').is_file():
        decode(backend,decoder,dest/'validation.jsonl',worker,'validation',decode_batch,attempt,sha(worker/'adapter.pt'))
    decision = select_expert(run,iteration,expert)
    refresh = decision['accepted'] if iteration == 1 else bool(decision['adapter'])
    if refresh and not (worker/'refresh_predictions.jsonl').is_file():
        backend.load_adapter(decision['adapter'])
        decode(backend,decoder,dest/'refresh_audio.jsonl',worker,'refresh',decode_batch,attempt,sha(decision['adapter']))
    phase(worker,'complete')
    dump(worker/'complete.json',dict(binding=binding,decision=decision,refresh=refresh,decode_batch=decode_batch))


if __name__ == '__main__':
    run, number, expert_id, base_model = sys.argv[1:]
    lock_file = Path(run)/f'round{number}'/'experts'/expert_id/'run.lock'
    with lock_file.open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        attempt = lock_file.parent/'attempts'/uuid.uuid4().hex
        attempt.mkdir(parents=True)
        profile = {k:v for k,v in os.environ.items() if k in
                   ('RSI_TRAIN_BATCH','RSI_TRAIN_MICROBATCH','RSI_DECODE_BATCH','RSI_DECODE_READERS',
                    'RSI_DECODE_PREFETCH','RSI_PHASE_FILE','HOSTNAME')}
        dump(attempt/'start.json',dict(unix_time=time.time(),profile=profile,worker_version=sha(__file__)))
        def terminated(signum, frame):
            raise SystemExit(128 + signum)
        signal.signal(signal.SIGTERM,terminated)
        try:
            work(Path(run),int(number),expert_id,Path(base_model),attempt)
        except BaseException as exc:
            dump(attempt/'result.json',dict(status='failed',unix_time=time.time(),error=repr(exc)))
            raise
        else:
            dump(attempt/'result.json',dict(status='complete',unix_time=time.time()))
