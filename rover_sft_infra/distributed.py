"""Node validation and retry-safe shared-filesystem coordination."""
import json
import os
import time
import uuid

from .config import _atomic_json


def resolve_distributed_rank(cfg, *, require_rendezvous=False):
    nodes = cfg.cluster.nnodes
    if nodes == 1:
        return 0
    if os.getenv('WORLD_SIZE') != str(nodes):
        raise RuntimeError(f'WORLD_SIZE must equal cluster.nnodes ({nodes})')
    try:
        rank = int(os.environ['RANK'])
    except (KeyError, ValueError) as exc:
        raise RuntimeError('RANK must be explicitly set to an integer') from exc
    if not 0 <= rank < nodes:
        raise RuntimeError(f'RANK must be in [0, {nodes})')
    if require_rendezvous and not (os.getenv('MASTER_ADDR') and os.getenv('MASTER_PORT')):
        raise RuntimeError('Training requires MASTER_ADDR and MASTER_PORT')
    return rank


def _wait_for(path, predicate):
    deadline = time.monotonic() + 24 * 3600
    while time.monotonic() < deadline:
        if path.is_file():
            data = json.loads(path.read_text())
            if predicate(data):
                return data
        time.sleep(2)
    raise TimeoutError(f'Timed out waiting for {path}')


def prepare_nodes(directory, rank, nodes, prepare):
    """Only node zero prepares shared outputs. Nonces prevent stale readiness on retries."""
    sync = directory / '.prepare'
    ready = sync / 'ready.json'
    if nodes == 1:
        prepare()
        return
    if rank:
        token = uuid.uuid4().hex
        previous = None
        challenge_path = sync / 'challenge.json'
        deadline = time.monotonic() + 24 * 3600
        while time.monotonic() < deadline:
            if challenge_path.is_file():
                challenge = json.loads(challenge_path.read_text())
                if challenge != previous:
                    _atomic_json(sync / f'{rank}.json', dict(challenge=challenge, token=token))
                    previous = challenge
            if ready.is_file():
                result = json.loads(ready.read_text())
                if result['tokens'].get(str(rank)) == token:
                    break
            time.sleep(2)
        else:
            raise TimeoutError(f'Timed out waiting for {ready}')
        if not result['ok']:
            raise RuntimeError('Preparation failed on node zero')
        return
    # Challenge each worker so that a previous run's token cannot satisfy the barrier.
    challenge = uuid.uuid4().hex
    _atomic_json(sync / 'challenge.json', challenge)
    tokens = {str(i): _wait_for(sync / f'{i}.json', lambda data: isinstance(data, dict) and data.get('challenge') == challenge)['token']
              for i in range(1, nodes)}
    ok = False
    try:
        prepare()
        ok = True
    finally:
        _atomic_json(ready, dict(tokens=tokens, ok=ok))


