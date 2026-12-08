"""Choose a new allocation after a measured stop in a formal RSI round."""
from datetime import datetime
import json

from expert_boundary import TRAIN_ORDER
from formal_physical import nodes_from_receipt
from utilization_evidence import low_abort
from queue_status import _system_interruption


def read(path):
    return json.loads(path.read_bytes())


def offender(attempt):
    """Read the expert and phase from the triggering node's physical samples."""
    if low_abort(attempt) is False:
        return None
    abort = read(attempt / 'gpu/abort.json')
    stream = attempt/'gpu'/f"node{abort['node_rank']}"/'samples.jsonl'
    if not stream.is_file():
        return None
    records = []
    with stream.open() as lines:
        for line in lines:
            if '"guard_error"' in line:
                row = json.loads(line)
                if row.get('guard_error') in abort['reason'] and row.get('expert') in TRAIN_ORDER:
                    records.append(row)
    names = {r['expert'] for r in records}
    if len(names) != 1:
        return None
    return names.pop(), {r['phase'] for r in records}


def committed_before_stop(run, iteration, attempt, expert):
    """Check that every physical rank reached the completed training receipt."""
    if not (run/f'round{iteration}'/'experts'/expert/'complete.json').is_file():
        return False
    stopped = datetime.fromisoformat(read(attempt/'gpu/abort.json')['utc']).timestamp()
    nodes = nodes_from_receipt(read(attempt/'submission.json'))
    folder = f'{TRAIN_ORDER.index(expert):02d}-{expert}'
    for i in range(nodes):
        directory = attempt/'gpu'/f'node{i}'/'phases'/folder
        if not (directory/'launch.json').is_file():
            return False
        if read(directory/'launch.json')['expert'] != expert or (directory/'skipped.json').exists():
            return False
        for local in range(4):
            path = directory/f'rank{local}.json'
            if not path.is_file():
                return False
            stage = read(path)
            if stage.get('phase') != 'complete' or stage['time'] > stopped:
                return False
    return True


def decide(run, iteration, attempt, state, reason, receipts):
    """Progress to new work after completion, or concentrate useful work on 4 cards."""
    submission = read(attempt/'submission.json')
    cards = nodes_from_receipt(submission)*4
    settings = dict(submission.get('settings', {}), RSI_TRAIN_BATCH=16)
    readiness = attempt/'readiness.json'
    if readiness.is_file() and read(readiness).get('ready') is False:
        return 'early_allocation', settings, cards
    if _system_interruption(state, reason):
        # Bound consecutive scheduler interruptions. Codes for other recoveries delimit a streak.
        by_job = {r['job']:r for r in map(read,receipts)}
        previous = submission
        for _ in range(2):
            if previous.get('retry_cause') != 'scheduler_interruption':
                return 'scheduler_interruption', settings, cards
            previous = by_job.get(previous.get('retry_from'), {})
        return None
    failed = offender(attempt)
    if failed is None:
        return None
    expert, phases = failed
    if committed_before_stop(run, iteration, attempt, expert):
        if any(not (run/f'round{iteration}'/'experts'/name/'complete.json').exists() for name in TRAIN_ORDER):
            return 'advance_completed_expert', settings, cards
        return None
    if cards == 8:
        # The 4 physical ranks consume the same 8 logical pairs, still 16 examples per update.
        return 'reduce_to_one_node', settings, 4
    if phases == {'decode'} and settings.get('RSI_DECODE_BATCH',0) < 96:
        settings.update(RSI_DECODE_BATCH=96, RSI_DECODE_READERS=6, RSI_DECODE_PREFETCH=3)
        return 'increase_decode_batch', settings, 4
    return None
