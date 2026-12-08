"""Reproduce low_recovery's two-epoch train_02 budget, using this study's frozen Dev."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

from rsi_rounds import LRS, dump, read_json, rows, sha, standalone_score

STEPS = 450
BATCH = 16
EPOCH_ROWS = 3600
DEV_STEPS = (1,50,100,150,200,225,250,300,350,400,450)
PROFILE = 'qmmr_3600_read_v1'
ROTATED = {'canary_qwen_2_5b','ark_asr_3b','parakeet_tdt_0_6b_v2','qwen3_asr_1_7b_hf'}


def lane_schedule(expert):
    # Hojo's trainable bottleneck contains persistent BatchNorm running statistics.
    return 'rotate_pairs_v1' if expert in ROTATED else 'fixed_pairs_v1'


def logical_rank(rank,step,world,schedule):
    return (rank-step)%world if schedule=='rotate_pairs_v1' else rank


def formal_binding(run, dest, base):
    marker = run/'formal_protocol.json'
    if not marker.exists():
        if run.name == 'rover_read_rsi_3600_20261203':
            raise FileNotFoundError(marker)
        return base
    if read_json(marker)['profile'] != PROFILE:
        raise ValueError('unknown formal training protocol')
    return dict(base, protocol=PROFILE, protocol_sha256=sha(marker), init_policy='base_restart',
                dev_sha256=sha(dest/'validation.jsonl'), epochs=2, expected_steps=STEPS,
                seed=20261118+base['iteration'], checkpoint_steps=list(DEV_STEPS),
                candidate_parent_sha256=None, dev_metric='macro_wer', logical_batch=16,
                logical_lane_schedule=lane_schedule(base['expert']))


def training_order(data, seed):
    if len(data) != EPOCH_ROWS or len({r['sample_id'] for r in data}) != EPOCH_ROWS or not all(
        r['train_target_type']=='weighted_rover_pseudo_label' and r['label'].strip() for r in data):
        raise ValueError('formal training requires 3600 distinct, nonempty ROVER pseudo-labels')
    batches, digests = [], []
    for epoch in range(2):
        order = list(range(EPOCH_ROWS))
        random.Random(seed+epoch).shuffle(order)
        digests.append(hashlib.sha256(json.dumps([data[k]['sample_id'] for k in order],
                       ensure_ascii=False,separators=(',',':')).encode()).hexdigest())
        batches.extend(order[i:i+BATCH] for i in range(0,len(order),BATCH))
    return batches,digests


def choose(curve):
    return min(curve,key=lambda c:(c['dev_macro_wer'],c['step']))


def next_scale(curve):
    best = math.inf
    stale = reductions = 0
    for entry in curve:
        if entry['dev_macro_wer'] < best:
            best = entry['dev_macro_wer']
            stale = 0
        else:
            stale += 1
        if stale >= 2 and reductions < 2:
            reductions += 1
            stale = 0
    return max(.1,.5**reductions)


def atomic_torch(value,path):
    import torch
    tmp=path.with_suffix('.tmp')
    digest=hashlib.sha256()
    class Writer:
        def __init__(self,raw): self.raw=raw
        def write(self,buf):
            count=self.raw.write(buf)
            if count!=len(buf): raise OSError('short checkpoint write')
            digest.update(buf)
            return count
        def flush(self): self.raw.flush()
    try:
        with tmp.open('wb') as raw:
            torch.save(value,Writer(raw))
            raw.flush()
            os.fsync(raw.fileno())
        os.replace(tmp,path)
    finally:
        tmp.unlink(missing_ok=True)
    return digest.hexdigest()


def link_file(source,target):
    import shutil
    temp=target.with_name(target.name+'.link.tmp')
    temp.unlink(missing_ok=True)
    try:
        os.link(source,temp)
    except OSError:
        shutil.copyfile(source,temp)
    os.replace(temp,target)


def train_formal(backend, decoder, data, worker, lane, binding, rank, world, attempt):
    import torch
    import torch.distributed as dist
    import gang_collectives
    from formal_physical import logical_pairs, rank_directory, LogicalBuffers, LOGICAL_WORLD
    from rsi_expert_worker import segment_lr
    from rsi_audio import read_wave
    from rsi_gpu import phase
    from gang_artifacts import publish_predictions, reusable_predictions
    from gang_train import coordinator, distributed_decode, sync_gradients, visible, check_digest

    if BATCH % world or binding['train_batch'] != BATCH:
        raise ValueError('formal run requires a global optimizer batch of 16')
    schedule=binding['logical_lane_schedule']
    if schedule!=lane_schedule(backend.expert):
        raise ValueError('unexpected logical lane schedule')
    if schedule=='rotate_pairs_v1':
        buffers={n for n,_ in backend.model.named_buffers() if n.startswith(tuple(backend.prefixes))}
        if buffers & backend.model.state_dict().keys():
            raise ValueError(f'rotating {backend.expert} would displace persistent adapter buffers')
    root=worker/'checkpoints'
    root.mkdir(exist_ok=True)
    manifest=worker.parents[1]/'validation.jsonl'
    dev=coordinator(rank,lambda: visible(lambda: rows(manifest)))
    batches, digests=training_order(data,binding['seed'])
    names=sorted(backend.trainable)
    params=[backend.trainable[name] for name in names]
    optimizer=torch.optim.AdamW(params,lr=LRS[backend.expert],weight_decay=0.,betas=(.9,.999),
                                eps=1e-8,foreach=False)
    def checkpoint(step):
        return root/f'step_{step:06d}'

    def snapshot_record():
        candidates=[s for s in DEV_STEPS if (checkpoint(s)/'snapshot.json').exists()]
        if not candidates:
            return None
        step=max(candidates)
        record=read_json(checkpoint(step)/'snapshot.json')
        if (record['binding']!=binding or record['step']!=step or record['epoch_order_sha256']!=digests
            or len(record['history'])!=step or len(record['prior_curve'])!=DEV_STEPS.index(step)):
            raise ValueError('formal optimizer checkpoint metadata does not match the immutable run inputs')
        return record

    record=coordinator(rank,lambda: visible(snapshot_record))
    history=record['history'] if record else []
    curve=record['prior_curve'] if record else []
    start=record['step'] if record else 0
    if record:
        point=checkpoint(start)
        visible(lambda: check_digest(point/'adapter.pt',record['adapter_sha256']))
        visible(lambda: backend.load_adapter(point/'adapter.pt'))
        visible(lambda: check_digest(point/'optimizer.pt',record['optimizer_sha256']))
        optimizer.load_state_dict(visible(lambda: torch.load(point/'optimizer.pt',map_location='cpu',weights_only=True)))
    else:
        dist.barrier(group=gang_collectives.control)
        for p in params:
            dist.broadcast(p.data,src=0)
    initial={n:p.detach().to('cpu',copy=True) for n,p in backend.trainable.items()} if rank==0 and not record else None

    def evaluate(step, snapshot):
        point=checkpoint(step)
        adapter_hash=snapshot['adapter_sha256']
        reusable = coordinator(rank,lambda: visible(lambda: reusable_predictions(
            point,'validation',manifest,backend.expert,adapter_hash,dev,world)))
        if not reusable:
            dev_lane=rank_directory(point,rank,world)
            dev_lane.mkdir(parents=True,exist_ok=True)
            backend.model.eval()
            distributed_decode(backend,decoder,manifest,point,dev_lane,'validation',
                               adapter_hash,attempt,rank,world)
        def score():
            hypotheses={r['sample_id']:r['prediction'] for r in rows(point/'validation_predictions.jsonl')}
            report=standalone_score(dev,hypotheses)
            empty=sum(not x.strip() for x in hypotheses.values())/len(hypotheses)
            result=dict(step=step,dev_macro_wer=report['macro_wer'],empty_rate=empty,
                        adapter_sha256=adapter_hash,validation_sha256=sha(point/'validation_predictions.jsonl'),
                        applied_lr_scale=next_scale(curve))
            result['next_lr_scale']=next_scale([*curve,result])
            stored=point/'dev.json'
            if stored.exists() and read_json(stored)!=result:
                raise ValueError(f'conflicting frozen Dev result at step {step}')
            dump(stored,result)
            return result
        return coordinator(rank,lambda: visible(score))

    if record:
        curve.append(evaluate(start,record))
    # The historical native objective averages per-utterance losses. Independent seed
    # streams per rank and step reproduce the next optimizer update after restoring.
    backend._training_mode()
    if backend.expert=='parakeet_tdt_0_6b_v2':
        from formal_tdt import install
        install(backend)
    paired=None
    if backend.expert=='canary_qwen_2_5b':
        from formal_canary import CanaryPairs
        paired=CanaryPairs(backend)
    buffers=LogicalBuffers(backend,world)
    phase(lane,'train')
    performance=attempt/'formal_timing.jsonl'
    def timing(**metrics):
        with performance.open('a') as stream:
            stream.write(json.dumps(dict(rank=rank,expert=backend.expert,utc_unix=time.time(),**metrics),allow_nan=False)+'\n')
    def empty_cost():
        return dict(wave_future_wait_s=0.,native_forward_backward_wall_s=0.,peer_barrier_s=0.,gradient_reduction_s=0.,
                    clip_and_optimizer_wall_s=0.,assigned_audio_s=0.,assigned_rows=0)
    costs=empty_cost()
    previous=start
    with ThreadPoolExecutor(max_workers=2) as pool:
        def preload(step):
            # The historical permutation fixes the optimizer batch. Pair longer and
            # shorter utterances within that batch to balance work between the replicas.
            indices=sorted(batches[step-1],key=lambda k:(-data[k]['duration_sec'],k))
            return [(logical,[(data[idx],pool.submit(read_wave,data[idx])) for idx in pair])
                    for logical,pair in logical_pairs(indices,step,rank,world,schedule)]
        prefetched=preload(start+1) if start<STEPS else []
        for step in range(start+1,STEPS+1):
            batch=prefetched
            prefetched=preload(step+1) if step<STEPS else []
            lr=segment_lr(step,STEPS,math.ceil(STEPS*.05),LRS[backend.expert],next_scale(curve),.1,'cosine')
            for group in optimizer.param_groups:
                group['lr']=lr
            optimizer.zero_grad(set_to_none=True)
            numerator=0.
            if paired is not None and world==4:
                t=time.perf_counter()
                logical_inputs=[(binding['seed']+step*LOGICAL_WORLD+logical,
                                 [wave.result() for _,wave in pair],[row['label'] for row,_ in pair])
                                for logical,pair in batch]
                costs['wave_future_wait_s']+=time.perf_counter()-t
                t=time.perf_counter()
                value=paired.logical_groups(logical_inputs)
                if not torch.isfinite(value):
                    raise ValueError('nonfinite four-example Canary objective')
                value.backward()
                numerator=float(value.detach())
                costs['native_forward_backward_wall_s']+=time.perf_counter()-t
                costs['assigned_audio_s']+=sum(row['duration_sec'] for _,pair in batch for row,_ in pair)
                costs['assigned_rows']+=sum(len(pair) for _,pair in batch)
            else:
                for logical,pair in batch:
                    seed=binding['seed']+step*LOGICAL_WORLD+logical
                    random.seed(seed)
                    torch.manual_seed(seed)
                    buffers.activate(logical)
                    groups=[pair] if paired is not None else [[item] for item in pair]
                    for group in groups:
                        t=time.perf_counter()
                        samples=[wave.result() for _,wave in group]
                        labels=[row['label'] for row,_ in group]
                        costs['wave_future_wait_s']+=time.perf_counter()-t
                        t=time.perf_counter()
                        value=paired(samples,labels) if paired is not None else backend.loss(samples[0],labels[0])
                        if not torch.isfinite(value):
                            raise ValueError(f'nonfinite native loss on {[r["sample_id"] for r,_ in group]}')
                        value.backward()
                        # The scalar copy after backward already waits for this stream. This wall
                        # time includes native CPU preprocessing; only the physical guard measures GPU busy.
                        numerator+=float(value.detach())
                        costs['native_forward_backward_wall_s']+=time.perf_counter()-t
                        costs['assigned_audio_s']+=sum(row['duration_sec'] for row,_ in group)
                        costs['assigned_rows']+=len(group)
                    buffers.remember(logical)
            # Do not spin a first-arriving card inside RCCL while its peers read audio
            # or backpropagate a longer utterance.
            t=time.perf_counter()
            dist.barrier(group=gang_collectives.control)
            costs['peer_barrier_s']+=time.perf_counter()-t
            t=time.perf_counter()
            loss=sync_gradients(params,(numerator,sum(len(pair) for _,pair in batch)),False,params[0].device)
            # sync_gradients reads its device scalar before returning. Keep RCCL
            # communication separate from host-side waiting for slower replicas.
            costs['gradient_reduction_s']+=time.perf_counter()-t
            t=time.perf_counter()
            norm=float(torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True))
            optimizer.step()
            costs['clip_and_optimizer_wall_s']+=time.perf_counter()-t
            history.append(dict(step=step,epoch=(step-1)//225+1,batch_rows=BATCH,samples_seen=step*BATCH,
                                learning_rate=lr,loss=loss,gradient_norm=norm))
            if paired is not None:
                history[-1]['native_implementation']=('singleton_acoustics_four_canary_lm_v1' if world==4
                                                      else 'singleton_acoustics_paired_canary_lm_v1')
            elif backend.expert=='parakeet_tdt_0_6b_v2':
                history[-1]['native_implementation']='hip_tdt_wavefront_v1'
            if rank==0:
                print(json.dumps(history[-1]),flush=True)
            if step not in DEV_STEPS:
                continue
            timing(phase='train_segment',first_step=previous+1,last_step=step,logical_lane_schedule=schedule,**costs)
            costs=empty_cost()
            previous=step
            # The original physical rank zero publishes its own mutable buffer state.
            # Switch back to this logical replica before broadcasting across devices.
            buffers.activate(batch[0][0])
            # Share any persistent mutable adapter buffers before replicated Dev inference.
            for name,buffer in backend.model.named_buffers():
                if any(name.startswith(prefix) for prefix in backend.prefixes):
                    dist.broadcast(buffer,src=0)
            buffers.reset()
            point=checkpoint(step)
            def save():
                began=time.perf_counter()
                point.mkdir(parents=True,exist_ok=True)
                state=backend._adapter_state()
                if not all(torch.isfinite(v).all() for v in state.values()) or (
                    initial and all(torch.equal(v,state[n]) for n,v in initial.items())):
                    raise ValueError('invalid or unchanged formal candidate')
                before_write=time.perf_counter()
                adapter_sha=atomic_torch(state,point/'adapter.pt')
                middle=time.perf_counter()
                optimizer_sha=atomic_torch(optimizer.state_dict(),point/'optimizer.pt')
                after_write=time.perf_counter()
                snapshot=dict(step=step,binding=binding,history=history,prior_curve=curve,
                              epoch_order_sha256=digests,adapter_sha256=adapter_sha,optimizer_sha256=optimizer_sha)
                dump(point/'snapshot.json',snapshot)
                # The newest restorable optimizer state now supersedes the previous one.
                index=DEV_STEPS.index(step)
                if index:
                    (checkpoint(DEV_STEPS[index-1])/'optimizer.pt').unlink(missing_ok=True)
                timing(phase='checkpoint_write',step=step,state_prepare_s=before_write-began,
                       adapter_write_and_hash_s=middle-before_write,optimizer_write_and_hash_s=after_write-middle,
                       adapter_bytes=(point/'adapter.pt').stat().st_size,optimizer_bytes=(point/'optimizer.pt').stat().st_size)
                return {k:snapshot[k] for k in ('step','adapter_sha256')}
            t=time.perf_counter()
            current=coordinator(rank, save)
            saved=time.perf_counter()
            curve.append(evaluate(step,current))
            timing(phase='checkpoint_boundary',step=step,save_and_peer_wait_s=saved-t,validation_s=time.perf_counter()-saved)
            backend._training_mode()
            if step<STEPS:
                phase(lane,'train')
    def finalize():
        best=choose(curve)
        src=checkpoint(best['step'])
        check_digest(src/'adapter.pt',best['adapter_sha256'])
        check_digest(src/'validation_predictions.jsonl',best['validation_sha256'])
        link_file(src/'adapter.pt',worker/'adapter.pt')
        publish_predictions(worker,'validation',manifest,backend.expert,best['adapter_sha256'],dev,
                            rows(src/'validation_predictions.jsonl'))
        trained=dict(binding=binding,adapter_sha256=best['adapter_sha256'],rows=len(data),steps=STEPS,epochs=2,
                     samples_seen=STEPS*BATCH,epoch_order_sha256=digests,history=history,checkpoints=curve,
                     best_step=best['step'],best_dev_macro_wer=best['dev_macro_wer'],lr=LRS[backend.expert],
                     world_size=world,logical_world_size=LOGICAL_WORLD,trainable_parameters=names,
                     objective='mean of native per-utterance losses over 16 rows')
        dump(worker/'training.json',trained)
        return trained
    return coordinator(rank,finalize)
