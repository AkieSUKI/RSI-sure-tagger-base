"""torchrun worker for a shared 8-card expert training and inference allocation."""
import argparse
import contextlib
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import errno
import fcntl
import functools
import json
import os
from pathlib import Path
import random
import site
import sys
import time
import uuid
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE), str(ROOT/'pipeline'), str(ROOT/'experiments/decode_v2'),
                str(HERE/'vendor_runtime'), str(ROOT/'runtime/rsi_cpu_py311'),
                str(ROOT.parent/'dataset/test/rover_v1/code/vendor_py')]
import gang_collectives
from rsi_rounds import EXPERTS, LRS, MODELS, RUNTIMES, dir_for, dump, read_json, rows, select_expert, sha, write_rows


class UnpublishedVersion(ValueError):
    pass


def visible(read):
    """Wait for cross-node directory and inode caches to observe an atomic publication."""
    deadline = time.monotonic() + float(os.getenv('RSI_FS_WAIT_SECONDS','60'))
    while True:
        try:
            return read()
        except (FileNotFoundError, UnpublishedVersion, json.JSONDecodeError):
            if time.monotonic() >= deadline:
                raise
        except OSError as exc:
            if exc.errno != errno.ESTALE or time.monotonic() >= deadline:
                raise
        time.sleep(min(0.5,max(0.,deadline-time.monotonic())))


def check_digest(path, expected):
    if sha(path) != expected:
        raise UnpublishedVersion(f'{path} does not have expected SHA-256 {expected}')


def coordinator(rank, action):
    """Only rank zero reads or publishes shared control files; broadcast its outcome."""
    import torch.distributed as dist
    packet = [None]
    if rank == 0:
        try:
            packet[0] = (True, action())
        except Exception:
            import traceback
            packet[0] = (False, traceback.format_exc())
    dist.broadcast_object_list(packet,src=0,group=gang_collectives.control)
    ok, value = packet[0]
    if not ok:
        raise RuntimeError(f'coordinator failed:\n{value}')
    return value


def runtime(expert):
    root = Path(os.getenv('TAO_ROOT','/hpc_stor01/home/tao.liu01/english_curation'))
    pkg = root/'runtime'/RUNTIMES[expert]/'lib/python3.11/site-packages'
    if not pkg.is_dir():
        raise FileNotFoundError(pkg)
    site.addsitedir(str(pkg))
    sys.path.insert(0,str(pkg))
    from nemo_runtime import prepare_nemo_audio
    prepare_nemo_audio(expert)
    for k in ('HF_HUB_OFFLINE','TRANSFORMERS_OFFLINE','PYTHONDONTWRITEBYTECODE'):
        os.environ[k] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    return root/'models'/MODELS[expert]


def sync_gradients(parameters, local_totals, sum_reduction, device):
    import torch
    import torch.distributed as dist
    # All-reduce unnormalized gradients. Example counts are wrong denominators
    # when ranks supervise different numbers of tokens.
    totals = torch.tensor(local_totals, dtype=torch.float64, device=device)
    dist.all_reduce(totals)
    normalizer = 1. if sum_reduction else totals[1].item()
    if normalizer <= 0:
        raise ValueError('empty global objective')
    for p in parameters:
        if p.grad is None:
            p.grad = torch.zeros_like(p)
        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
        p.grad.div_(normalizer)
    return totals[0].item() / normalizer


def train(backend,decoder,train_rows,worker,lane,binding,rank,world,attempt=None):
    import torch
    import torch.distributed as dist
    from rsi_audio import read_wave
    from rsi_gpu import accumulate_gradients, device_oom, event, phase, positive_env, retry_memory
    if not train_rows or not all(r.get('train_target_type')=='weighted_rover_pseudo_label' and r.get('label','').strip() for r in train_rows):
        raise ValueError('invalid ROVER training target')
    ordered = sorted(train_rows,key=lambda r:(r['duration_sec'],r['sample_id']))
    batch = binding['train_batch']
    blocks = [ordered[i:i+batch] for i in range(0,len(ordered),batch)]
    random.Random(binding['seed']).shuffle(blocks)
    local = [r for block in blocks for r in block[rank::world]]
    with ThreadPoolExecutor(max_workers=2) as pool:
        waves = dict(zip((r['sample_id'] for r in local),pool.map(read_wave,local)))
    backend._training_mode()
    backend.model.eval()
    params = [backend.trainable[n] for n in sorted(backend.trainable)]
    for p in params:
        dist.broadcast(p.data,src=0)
    before = {n:p.detach().to(device='cpu',copy=True) for n,p in backend.trainable.items()} if rank==0 else {}
    optimizer = torch.optim.AdamW(params,lr=LRS[backend.expert],weight_decay=0.,foreach=False)
    history = []
    rank_capacity = (batch + world - 1) // world
    requested_micro = positive_env('RSI_TRAIN_MICROBATCH',rank_capacity)
    microbatch = min(requested_micro,rank_capacity)
    parakeet = backend.expert == 'parakeet_tdt_0_6b_v2'
    sum_reduction = parakeet and backend.model.loss.tdt.reduction=='sum'
    # Keep room for the failure vote even when a model forward runs out of memory.
    status = torch.zeros(1,dtype=torch.int32,device=params[0].device)
    phase(lane,'train')
    for i,block in enumerate(blocks):
        chunk = block[rank::world]
        # Identical branch draw on every rank, including ranks without a tail example.
        sample = random.Random(binding['seed'] + i*11939).random() if parakeet else None
        retries = 0
        while True:
            optimizer.zero_grad(set_to_none=True)
            error = ''
            code = 0
            try:
                totals = accumulate_gradients(backend,decoder,chunk,waves,microbatch,sample,sum_reduction)
            except Exception as exc:
                code = 1 if device_oom(exc) else 2
                error = f'{type(exc).__name__}: {exc}'[:600]
                print(json.dumps(dict(rank=rank,step=i+1,microbatch=microbatch,error=error)),flush=True)
            status.fill_(code)
            dist.all_reduce(status,op=dist.ReduceOp.MAX)
            vote = int(status.item())
            if vote == 0:
                break
            if vote == 2 or microbatch == 1:
                raise RuntimeError(f'global training step {i+1} failed on at least one rank; see rank logs. {error}')
            optimizer.zero_grad(set_to_none=True)
            retry_memory(torch)
            previous = microbatch
            microbatch = max(1,microbatch//2)
            retries += 1
            event(attempt or lane,'oom_train_retry',rank=rank,step=i+1,logical_rows=len(block),
                  previous_microbatch=previous,next_microbatch=microbatch,local_error=error)
        loss = sync_gradients(params,totals,sum_reduction,params[0].device)
        norm = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        optimizer.step()
        if rank==0:
            row = dict(step=i+1,logical_rows=len(block),loss=loss,gradient_norm=float(norm),
                       physical_microbatch=microbatch,oom_retries=retries)
            history.append(row)
            print(json.dumps(row),flush=True)
    def save():
        state = backend._adapter_state()
        if not all(torch.isfinite(v).all() for v in state.values()) or not any(
                not torch.equal(v,state[k]) for k,v in before.items()):
            raise ValueError('nonfinite or unchanged expert adapter')
        tmp = worker/'adapter.pt.tmp'
        torch.save(state,tmp)
        tmp.replace(worker/'adapter.pt')
        record = dict(binding=binding,adapter_sha256=sha(worker/'adapter.pt'),rows=len(ordered),
             steps=len(history),epochs=1,history=history,lr=LRS[backend.expert],world_size=world,
             requested_microbatch=requested_micro,physical_microbatch=microbatch,
             oom_retries=sum(s['oom_retries'] for s in history),
             objective='Allreduce unnormalized native gradients; use global native loss denominator.')
        dump(worker/'training.json',record)
        return record
    return coordinator(rank,save)


def shards(source, world):
    """Length-stratified partitions, covering every sample once, with balanced counts."""
    balanced = [[] for _ in range(world)]
    ordered = sorted(source,key=lambda r:(-r['duration_sec'],r['sample_id']))
    for k,row in enumerate(ordered):
        block, pos = divmod(k,world)
        rank = pos if block%2==0 else world-1-pos
        balanced[rank].append(row)
    return balanced


def distributed_decode(backend,decoder,manifest,worker,lane,mode,adapter_hash,attempt,rank,world):
    import torch.distributed as dist
    from rsi_gpu import DECODE_BATCH, decode, positive_env
    from gang_artifacts import publish_predictions
    source = coordinator(rank,lambda: visible(lambda: rows(manifest)))
    partitions = shards(source,world)
    split = partitions[rank]
    prefix = lane/mode
    prefix.mkdir(exist_ok=True)
    local_file = prefix/'audio.jsonl'
    write_rows(local_file,split)
    batch = positive_env('RSI_DECODE_BATCH',DECODE_BATCH[backend.expert])
    if split:
        decode(backend,decoder,local_file,prefix,mode,batch,attempt,adapter_hash)
    else:
        write_rows(prefix/f'{mode}_predictions.jsonl',[])
    local_output = prefix/f'{mode}_predictions.jsonl'
    digests = [None] * world
    dist.all_gather_object(digests,visible(lambda: sha(local_output)),group=gang_collectives.control)

    def merge():
        combined = {}
        for k,expected_hash in enumerate(digests):
            path = lane.parent/f'rank{k}'/mode/local_output.name
            def read_shard():
                check_digest(path,expected_hash)
                with path.open() as stream:
                    values = [json.loads(line) for line in stream if line.strip()]
                if (len(values) != len(partitions[k]) or
                    {r['sample_id'] for r in values} != {r['sample_id'] for r in partitions[k]} or
                    not all(isinstance(r['prediction'],str) for r in values)):
                    raise ValueError(f'incorrect prediction coverage in {path}')
                return values
            for r in visible(read_shard):
                combined[r['sample_id']] = r
        ordered = [combined[r['sample_id']] for r in source]
        publish_predictions(worker,mode,manifest,backend.expert,adapter_hash,source,ordered)
    coordinator(rank,merge)


def resolve_training(worker,base,requested_batch,world):
    """An existing optimizer run keeps its logical batch when a queue profile changes."""
    trained = read_json(worker/'training.json') if (worker/'training.json').is_file() else None
    complete = read_json(worker/'complete.json') if (worker/'complete.json').is_file() else None
    if trained is None:
        recover_final = (base.get("protocol") and (worker/"checkpoints/step_000450/snapshot.json").is_file())
        if complete is not None or not recover_final and any((worker/name).is_file() for name in
                                       ('adapter.pt','decision.json','validation_predictions.jsonl')):
            raise UnpublishedVersion('completed expert lacks its training receipt')
        if requested_batch < world:
            raise ValueError(f'new distributed training requires a global batch of at least {world}')
        return dict(base,train_batch=requested_batch), None, False
    saved_batch = trained['binding']['train_batch']
    binding = dict(base,train_batch=saved_batch)
    if type(saved_batch) is not int or saved_batch < 1 or trained['binding'] != binding:
        raise ValueError('saved optimizer run belongs to different training inputs')
    if complete is not None and complete['binding'] != binding:
        raise ValueError('completion and training receipts disagree')
    if sha(worker/'adapter.pt') != trained['adapter_sha256']:
        raise UnpublishedVersion('saved adapter does not match its training receipt')
    return binding, trained, complete is not None


def execute(args,model,local_rank,rank,world):
    import torch
    from rsi_expert_worker import Backend
    from backends import ExpertDecoder
    from rsi_gpu import phase, positive_env
    dest = dir_for(args.run,args.round)
    worker = dest/'experts'/args.expert
    worker.mkdir(parents=True,exist_ok=True)
    from formal_physical import rank_directory
    lane=rank_directory(worker,rank,world)
    lane.mkdir(parents=True,exist_ok=True)
    attempt = lane/'attempts'/uuid.uuid4().hex
    attempt.mkdir(parents=True)
    current_phase = args.phase_dir or os.getenv('RSI_GANG_PHASE_DIR')
    if current_phase:
        os.environ['RSI_PHASE_FILE'] = str(Path(current_phase)/f'rank{local_rank}.json')
    from gang_artifacts import reusable_predictions
    def reuse(mode, adapter_hash, required):
        manifest = dest/('validation.jsonl' if mode=='validation' else 'refresh_audio.jsonl')
        def verify():
            available = reusable_predictions(worker,mode,manifest,args.expert,adapter_hash,rows(manifest),world)
            if required and not available:
                raise UnpublishedVersion(f'{mode} predictions are referenced but not visible')
            return available
        return visible(verify)

    def finish(binding,decision,refresh,complete=False):
        marker = dict(binding=binding,decision=decision,refresh=refresh,world_size=world)
        if complete:
            saved = visible(lambda: read_json(worker/'complete.json'))
            if any(saved.get(key) != value for key,value in marker.items()):
                raise ValueError('completion receipt disagrees with verified outputs')
        else:
            dump(worker/'complete.json',marker)

    def choose(complete=False):
        stored = read_json(worker/'decision.json') if (worker/'decision.json').is_file() else None
        if complete and stored is None:
            raise UnpublishedVersion('completed expert decision is not yet visible')
        expected = select_expert(args.run,args.round,args.expert,publish=False)
        if stored is not None and stored != expected:
            raise ValueError('saved validation decision disagrees with verified hypotheses')
        if stored is None:
            dump(worker/'decision.json',expected)
        return expected

    phase(lane,'load')
    with contextlib.ExitStack() as stack:
        def initial_plan():
            lock = stack.enter_context((worker/'run.lock').open('a'))
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            prepared = visible(lambda: read_json(dest/'prepared.json'))
            parent = '' if args.round == 1 else visible(lambda: read_json(
                dir_for(args.run,1)/'iteration.json'))['accepted_adapters'][args.expert]
            visible(lambda: check_digest(dest/'train.jsonl',prepared['train_sha256']))
            base = dict(expert=args.expert,model=str(model),parent_sha256=visible(lambda: sha(parent)) if parent else None,
                        train_sha256=prepared['train_sha256'],seed=20261202+args.round,iteration=args.round)
            from formal_train import formal_binding
            base = visible(lambda: formal_binding(args.run,dest,base))
            batch = base.get('logical_batch') or positive_env('RSI_TRAIN_BATCH',8)
            binding,record,complete = visible(lambda: resolve_training(worker,base,batch,world))
            if base.get('logical_batch') and binding['train_batch'] != base['logical_batch']:
                raise ValueError('saved optimizer batch differs from the formal protocol')
            decision,done = None,False
            if record and reuse('validation',record['adapter_sha256'],complete or (worker/'decision.json').is_file()):
                decision = visible(lambda: choose(complete))
                refresh = decision['accepted'] if args.round==1 else bool(decision['adapter'])
                adapter_sha = record['adapter_sha256'] if decision['accepted'] else base['parent_sha256']
                if not refresh or reuse('refresh',adapter_sha,complete):
                    finish(binding,decision,refresh,complete)
                    done = True
            if complete and not done:
                raise ValueError('completion receipt lacks matching prediction artifacts')
            return parent,binding,record,decision,done

        parent,binding,record,decision,done = coordinator(rank,initial_plan)
        if done:
            phase(lane,'complete')
            return
        torch.manual_seed(binding['seed'])
        random.seed(binding['seed'])
        if args.expert == 'hojo_asr_v1':
            import hojo_gen
            from hojo_stage import load_hojo
            from rsi_gpu import event
            emit = functools.partial(event,attempt)
            hojo_loader = patch.object(hojo_gen,'load',functools.partial(load_hojo,device=f'cuda:{local_rank}',log=emit))
        else:
            hojo_loader = contextlib.nullcontext()
        from hf_stage import stage_model, log as load_log
        from time import monotonic
        local_model = stage_model(args.expert, model)
        load_start = monotonic()
        load_log('expert_load_start', expert=args.expert, rank=rank, path=str(local_model))
        with hojo_loader:
            backend = Backend(args.expert,str(local_model))
        from nemo_runtime import use_local_encoder_lengths
        use_local_encoder_lengths(backend)
        torch.cuda.synchronize(local_rank)
        load_log('expert_load_complete', expert=args.expert, rank=rank, seconds=monotonic()-load_start)
        decoder = ExpertDecoder(args.expert,backend)
        if record is None:
            if parent and binding.get('init_policy') != 'base_restart':
                visible(lambda: check_digest(parent,binding['parent_sha256']))
                visible(lambda: backend.load_adapter(parent))
            train_rows = coordinator(rank,lambda: visible(lambda: rows(dest/'train.jsonl')))
            if binding.get('protocol'):
                from formal_train import train_formal
                record = train_formal(backend,decoder,train_rows,worker,lane,binding,rank,world,attempt)
                decision = coordinator(rank,lambda: visible(choose))
            else:
                record = train(backend,decoder,train_rows,worker,lane,binding,rank,world,attempt)
        if decision is None:
            visible(lambda: check_digest(worker/'adapter.pt',record['adapter_sha256']))
            visible(lambda: backend.load_adapter(worker/'adapter.pt'))
            distributed_decode(backend,decoder,dest/'validation.jsonl',worker,lane,'validation',
                               record['adapter_sha256'],attempt,rank,world)
            decision = coordinator(rank,lambda: visible(choose))
        refresh = decision['accepted'] if args.round==1 else bool(decision['adapter'])
        if refresh:
            adapter_sha = record['adapter_sha256'] if decision['accepted'] else binding['parent_sha256']
            visible(lambda: check_digest(decision['adapter'],adapter_sha))
            visible(lambda: backend.load_adapter(decision['adapter']))
            distributed_decode(backend,decoder,dest/'refresh_audio.jsonl',worker,lane,'refresh',
                               adapter_sha,attempt,rank,world)
        coordinator(rank,lambda: finish(binding,decision,refresh))
        phase(lane,'complete')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--round',type=int,choices=(1,2),required=True)
    p.add_argument('--expert',choices=EXPERTS,required=True)
    p.add_argument('--phase-dir',type=Path)
    p.add_argument('--physical-cards',type=int,choices=(4,8),default=8)
    args=p.parse_args()
    model=runtime(args.expert)
    import torch
    import torch.distributed as dist
    local_rank=int(os.environ['LOCAL_RANK'])
    rank=int(os.environ['RANK'])
    world=int(os.environ['WORLD_SIZE'])
    if (not torch.version.hip or world!=args.physical_cards or int(os.environ['LOCAL_WORLD_SIZE'])!=4
            or (world==4 and not (args.run/'formal_protocol.json').is_file())):
        raise RuntimeError('torchrun world differs from the training allocation')
    torch.cuda.set_device(local_rank)
    torch.set_num_threads(int(os.getenv('OMP_NUM_THREADS','2')))
    dist.init_process_group('nccl', init_method='env://',timeout=timedelta(minutes=25))
    try:
        if (args.run/'formal_protocol.json').is_file():
            gang_collectives.start()
        execute(args,model,local_rank,rank,world)
    finally:
        gang_collectives.close()
        dist.destroy_process_group()


if __name__=='__main__':
    main()
