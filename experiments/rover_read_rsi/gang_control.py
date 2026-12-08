"""Follow a round's single eight-card allocation through queueing, recovery and completion."""
from pathlib import Path
import json
import time

from gang_submit import submit, verified_resume
from formal_physical import nodes_from_receipt
from utilization_evidence import below_count,low_abort
from rsi_rounds import dump, sha
from queue_status import ACTIVE, CANCELED, FINISHED, QueueUnavailable, _snapshot, _system_interruption
from rsi_rounds import EXPERTS

def read(path):
    return json.loads(path.read_bytes())


def complete(run, iteration, attempt):
    root = attempt/'gpu'
    if (root/'abort.json').exists():
        return False
    submission=read(attempt/'submission.json')
    nodes=nodes_from_receipt(submission)
    if nodes==1 and (root/'node1').exists():
        raise ValueError('unexpected second node for a four-card allocation')
    hosts=set()
    for node in range(nodes):
        file = root/f'node{node}'/'summary.json'
        if not file.is_file():
            return False
        report = read(file)
        if report.get('stop_reason', True) is not None or report.get('worker_returncode') != 0:
            return False
        if sorted(c['global_rank'] for c in report.get('cards', [])) != list(range(4*node, 4*node+4)):
            return False
        if (run/'formal_protocol.json').is_file():
            cards=report['cards']
            if (len({c['pci'] for c in cards})!=4 or not all(c.get('pci') for c in cards) or
                not all(c.get('samples',0)>0 and c['missing']==0 and below_count(c)==0 for c in cards) or
                report['node_rank']!=node or not report.get('host') or
                (report['window_s'],report['interval_s'],report['warmup_after_first_compute_s'])!=(120,5,20)):
                raise ValueError(f'invalid physical monitor {file}')
            hosts.add(report['host'])
    if (run/'formal_protocol.json').is_file() and len(hosts)!=nodes:
        raise ValueError('one distinct host is required for each training node')
    return verify_experts(run, iteration, attempt, submission, nodes)


def verify_experts(run, iteration, attempt, submission, nodes):
    for expert in EXPERTS:
        marker = run/f'round{iteration}'/'experts'/expert/'complete.json'
        if not marker.is_file():
            return False
        record = read(marker)
        prior=submission.get('verified_complete',{}).get(expert)
        if prior and sha(marker)!=prior:
            raise ValueError(f'changed completed expert: {marker}')
        if (record.get('world_size') not in ((4,8) if prior else (nodes*4,)) or
                record.get('binding', {}).get('iteration') != iteration):
            raise ValueError(f'Incompatible training receipt: {marker}')
        if (run/'formal_protocol.json').is_file():
            trained = read(marker.parent/'training.json')
            protocol = read(run/'formal_protocol.json')
            if nodes==1 and not prior:
                report=read(attempt/'gpu/node0/summary.json')
                for rank,card in enumerate(report['cards']):
                    identity=read(attempt/'physical'/expert/f'rank{rank}.json')
                    if (identity['rank'],identity['host'],identity['pci'])!=(rank,report['host'],card['pci']):
                        raise ValueError(f'physical worker and monitor disagree: {expert}, rank {rank}')
            if (trained['binding'] != record['binding'] or trained['world_size'] not in (4,8)
                    or (trained['world_size']==4 and trained.get('logical_world_size')!=8)
                    or trained['rows'] != protocol['examples_per_round'] or trained['epochs'] != protocol['epochs']
                    or trained['steps'] != protocol['optimizer_steps'] or trained['samples_seen'] != 7200
                    or [x['step'] for x in trained['checkpoints']] != protocol['checkpoint_steps']):
                raise ValueError(f'Incomplete formal training budget or validation curve for {expert}')
    return True


def committed_terminal(run, iteration, attempt, status):
    """Release after the final commit when the utilization guard stopped teardown."""
    from formal_gang_recovery import offender, committed_before_stop
    failed=offender(attempt)
    if failed is None or failed[1]!={'complete'}:
        return False
    if not all((run/f'round{iteration}'/'experts'/e/'complete.json').is_file() for e in EXPERTS):
        return False
    if not committed_before_stop(run,iteration,attempt,failed[0]):
        return False
    submission=read(attempt/'submission.json')
    nodes=nodes_from_receipt(submission)
    summaries=[attempt/'gpu'/f'node{i}'/'summary.json' for i in range(nodes)]
    if not all(path.is_file() for path in summaries):
        return False
    abort=read(attempt/'gpu/abort.json')
    hosts=set()
    for i,path in enumerate(summaries):
        summary=read(path)
        cards=summary.get('cards',[])
        if (summary.get('node_rank')!=i or not summary.get('host')
                or sorted(c.get('global_rank') for c in cards)!=list(range(4*i,4*i+4))
                or len({c['pci'] for c in cards})!=4
                or any(c['missing'] or not c['samples'] for c in cards)
                or not (summary['stop_reason']==abort['reason']
                        or summary['stop_reason']==f"shared abort from node {abort['node_rank']}: {abort['reason']}"
                        or (i!=abort['node_rank'] and summary['stop_reason'] is None and summary['worker_returncode']==0))):
            return False
        hosts.add(summary['host'])
    if len(hosts)!=nodes:
        return False
    if not verify_experts(run,iteration,attempt,submission,nodes):
        return False
    outputs=verified_resume(run,iteration)
    if set(outputs)!=set(EXPERTS):
        return False
    record=dict(job=submission['job'],expert_completion_sha256=outputs,
                guard_passed=False,guard_stop=abort,
                guard_summary_sha256={path.parent.name:sha(path) for path in summaries})
    dump(attempt/'outputs_completed_before_guard_stop.json',record)
    status('training_outputs_completed_before_guard_stop',round=iteration,job=submission['job'],
           guard_passed=False,completed_experts=list(outputs))
    return True


def recovery(attempt, state, reason, previous_retries):
    readiness = attempt/'readiness.json'
    if readiness.is_file() and read(readiness).get('ready') is False:
        return 'early_allocation', {}
    if previous_retries >= 2:
        return None
    if _system_interruption(state, reason):
        return 'scheduler_interruption', read(attempt/'submission.json').get('settings', {})
    if low_abort(attempt) is False:
        return None
    previous = read(attempt/'submission.json').get('settings', {})
    batch = min(128, max(32, 2*previous.get('RSI_TRAIN_BATCH', 8)))
    decode = min(96, max(48, 2*previous.get('RSI_DECODE_BATCH', 24)))
    return 'low_utilization', dict(RSI_TRAIN_BATCH=batch, RSI_DECODE_BATCH=decode,
                                   RSI_DECODE_READERS=6, RSI_DECODE_PREFETCH=3)


def wait_round(run, iteration, status):
    run = Path(run)
    formal=(run/'formal_protocol.json').is_file()
    if not (run/f'round{iteration}'/'prepared.json').is_file():
        raise ValueError('Submit or retry training from this stage only after preparing the round')
    # For a new round, reuse the most recent profile that actually completed the previous round.
    previous_settings = (dict(RSI_TRAIN_BATCH=16, RSI_TRAIN_MICROBATCH=2, RSI_DECODE_READERS=4,
                              RSI_DECODE_PREFETCH=3) if (run/'formal_protocol.json').is_file() else {})
    if iteration > 1:
        prior = sorted((run/'queue').glob(f'gang-r{iteration-1}-*/submission.json'),
                       key=lambda path: path.stat().st_mtime)
        if prior and complete(run, iteration-1, prior[-1].parent):
            previous_settings = read(prior[-1]).get('settings', {})
    while True:
        try:
            receipt=submit(run,iteration,settings=previous_settings)
            break
        except QueueUnavailable as exc:
            status('training_allocation_wait',round=iteration,message=str(exc))
            time.sleep(40)
    misses = terminal_polls = 0
    while True:
        submission=read(receipt)
        job=submission['job']
        cards=4*nodes_from_receipt(submission)
        if complete(run, iteration, receipt.parent):
            return
        try:
            snapshot = _snapshot([receipt])
        except QueueUnavailable as exc:
            status('training_queue_query', round=iteration, job=job, message=str(exc))
            time.sleep(40)
            continue
        state, reason = snapshot.get(job, ('missing', ''))
        experts = run/f'round{iteration}'/'experts'
        trained = [e for e in EXPERTS if (experts/e/'training.json').is_file()]
        finished = [e for e in EXPERTS if (experts/e/'complete.json').is_file()]
        status('training_queue', round=iteration, job=job, cards=cards, state=state, queue_reason=reason,
               trained_experts=trained, completed_experts=finished)
        if state in CANCELED:
            raise RuntimeError(f'{cards}-card job {job} was {state}')
        if state in ACTIVE:
            misses = terminal_polls = 0
        elif state in FINISHED:
            misses = 0
            terminal_polls += 1
            if terminal_polls >= 3:
                if complete(run, iteration, receipt.parent):
                    return
                entries = sorted((run/'queue').glob(f'gang-r{iteration}-*/submission.json'))
                options={}
                if formal:
                    from formal_gang_recovery import decide
                    if committed_terminal(run, iteration, receipt.parent, status):
                        return
                    retry=decide(run,iteration,receipt.parent,state,reason,entries)
                    if retry:
                        cause,settings,next_cards=retry
                        options=dict(formal_physical_cards=next_cards,retry_cause=cause)
                else:
                    failed_threshold=low_abort(receipt.parent)
                    tuned=sum(low_abort(p.parent)==failed_threshold for p in entries
                              if p!=receipt and failed_threshold is not False)
                    retry=recovery(receipt.parent,state,reason,tuned)
                    if retry:
                        cause,settings=retry
                if not retry:
                    raise RuntimeError(f'{cards}-card job {job} ended {state}; see {receipt.parent}')
                status('training_requeue', round=iteration, previous_job=job, reason=cause,
                       cards=options.get('formal_physical_cards',cards),settings=settings)
                try:
                    receipt = submit(run, iteration, retry_from=job, settings=settings, **options)
                except QueueUnavailable:
                    time.sleep(40)
                    continue
                misses = terminal_polls = 0
        else:
            terminal_polls = 0
            misses += 1
            if misses >= 5:
                raise RuntimeError(f'Cannot locate or classify existing job {job}: {state}')
        time.sleep(40)
