"""Create this round's 12 × 500 ordinary Q-MMR proposals from raw upstream ASR.

Only the ranking audit contains the upstream ROVER proxy. The proposal handed to
the decoder/fuser carries a source address for GT, but no transcription or label.
"""
import fcntl
import json
import os
from pathlib import Path
import tempfile

from quotas import N_CLUSTERS, OFFERED
from prepare_pool import STORE, build, digest, read
from select_rsi_train import SAFE_FIELDS, iter_jsonl, select

HERE = Path(__file__).resolve().parent
PIPELINE = HERE.parents[1] / 'pipeline'
RANK_FIELDS = ('cluster', 'distances', 'selection_rank', 'selected', 'selection_method',
               'selection_lambda', 'selection_alpha', 'mmr_score', 'rover_quality_score')


def require(value, message):
    if not value:
        raise ValueError(message)


def bounded_workers(requested):
    limits = [int(requested), len(os.sched_getaffinity(0))]
    try:
        quota, period = Path('/sys/fs/cgroup/cpu.max').read_text().split()
        if quota != 'max':
            limits.append(max(1, int(quota) // int(period)))
    except FileNotFoundError:
        for path in (Path('/sys/fs/cgroup/cpu'), Path('/sys/fs/cgroup/cpu,cpuacct')):
            if (path / 'cpu.cfs_quota_us').exists():
                quota = int((path / 'cpu.cfs_quota_us').read_text())
                if quota > 0:
                    limits.append(max(1, quota // int((path / 'cpu.cfs_period_us').read_text())))
                break
    return max(1, min(limits))


def proposals(selected, out, k, per_cluster):
    seen, pcm, ranks = set(), set(), set()
    with out.open('w', encoding='utf-8') as stream:
        for row in iter_jsonl(selected):
            sid, checksum = row['sample_id'], row['pcm_float32_sha256']
            key = (row['cluster'], row['selection_rank'])
            require(row['split'] == 'train' and row['selected'] and row['eligible'] and
                    key not in ranks and sid not in seen and checksum not in pcm and
                    len(checksum) == 64 and row['source_manifest'] == row['merged_shard'] and
                    int(row['merged_line']) >= 1 and len(row['source_manifest_sha256']) == 64,
                    'invalid Q-MMR training source/rank: ' + sid)
            seen.add(sid); pcm.add(checksum); ranks.add(key)
            proposal = {f: row[f] for f in (*SAFE_FIELDS, *RANK_FIELDS) if f in row}
            stream.write(json.dumps(proposal, ensure_ascii=False, separators=(',', ':'), allow_nan=False) + '\n')
    require(ranks == {(c, rank) for c in range(k) for rank in range(1, per_cluster + 1)},
            'Q-MMR quota is incomplete')


def rank(pool, policy, folder, binding, *, workers, batch_size, seed,
         k=N_CLUSTERS, per_cluster=OFFERED, rows=960421):
    folder.mkdir(parents=True, exist_ok=True)
    final = folder / 'q_mmr'
    filename = 'proposals.jsonl'
    policy_sha = digest(policy)
    contract = dict(binding, policy_sha256=policy_sha, candidate_rows=rows,
                    method='q_mmr', k=k, per_cluster=per_cluster, lambda_=0.7, alpha=1., seed=seed)
    with (folder / 'select.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if final.exists():
            receipt = read(final / 'receipt.json')
            require(receipt['inputs'] == contract and
                    all(digest(final / name) == sha for name, sha in receipt['files'].items()),
                    'sealed Q-MMR inputs or output changed')
            return final / filename
        with tempfile.TemporaryDirectory(dir=folder, prefix='.q_mmr-') as temporary:
            staged = Path(temporary) / 'q_mmr'
            result = select(pool, policy, staged, k=k, per_cluster=per_cluster, seed=seed,
                            method='q_mmr', lambda_=0.7, alpha=1., workers=workers,
                            batch_size=batch_size, work_dir=Path(tempfile.gettempdir()), compress_audit=True)
            require(result['candidate_rows'] == rows and result['selected_rows'] == k*per_cluster and
                    result['candidate_manifest_sha256'] == binding['ranking_sha256'] and
                    result['reliability_manifest_sha256'] == policy_sha,
                    'Q-MMR inputs or candidate scope changed during selection')
            proposals(staged/'train.jsonl', staged/filename, k, per_cluster)
            files = {name: digest(staged/name) for name in
                     (filename, 'selection_contract.json', 'train.jsonl', *result['full_audit_files'])}
            receipt = dict(inputs=contract, selected=k*per_cluster, files=files,
                           purpose='rank-only proposals; verified GT is read after all five new decodes')
            (staged/'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n', encoding='utf-8')
            os.replace(staged, final)
    return final / filename


def build_preselection(cfg, policy, folder):
    require((cfg['selection_method'], cfg['selection_lambda'], cfg['selection_alpha']) ==
            ('q_mmr', 0.7, 1.0), 'ordinary Q-MMR settings changed')
    workers = bounded_workers(cfg['selection_workers'])
    path = build(workers)
    receipt = read(STORE/'receipt.json')
    pointer = receipt['source_locator']
    for key, name in [('train_candidates','manifest_sha256'), ('train_assignments','assignments_sha256'),
                      ('embeddings','catalog_sha256')]:
        require(digest(cfg[key]) == pointer[name], 'ranking source binding changed: ' + key)
    binding = dict(ranking_sha256=receipt['sha256'], ranking_receipt_sha256=digest(STORE/'receipt.json'),
                   code={p.name:digest(p) for p in (Path(__file__), HERE/'prepare_pool.py',
                         PIPELINE/'select_rsi_train.py', PIPELINE/'rsi_fusion.py', PIPELINE/'rsi_embeddings.py')})
    return rank(path, Path(policy), Path(folder), binding, workers=workers,
                batch_size=int(cfg['selection_batch_size']), seed=int(cfg['seed']))
