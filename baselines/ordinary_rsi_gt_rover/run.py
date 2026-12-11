"""Fresh ordinary RSI. Only train hypotheses receive a GT vote; Dev/Test are blind."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import sys
import time

REPO = Path('/hpc_stor01/home/huifei.wang_sx/RSI-sure-tagger-base')
HERE = REPO/'baselines/ordinary_rsi_gt_rover'
RUN = REPO/'runs/ordinary_rsi_gt_rover_fresh_20261211'
DEV = REPO.parent/'dataset/dev/dev_without_multispeaker'
UP = REPO/'runs/openasr_rsi_upstream_train_v1'
POOL = UP/'upstream_teachers/stratified_1m'
TEMPLATE = REPO/'pipeline/configs/ordinary_rsi_dev74k_fulltest_16dcu_epoch225_450.json'
sys.path.insert(0, str(REPO/'pipeline'))
from run_openasr_rsi_v1 import (active_parameters, backend_run, cached_decode, digest,
                                expert_parameters, frozen_json, load_predictions, load_test,
                                read_rows, train_settings, write_json, write_rows)
from rsi_fusion import EXPERTS as EXPERT_ORDER
from rsi_metrics import calibrate, official_aligner, score
from rsi_epoch_trial import run_epoch_trial
from quotas import OFFERED, KEEP

QWEN = 'qwen3_asr_1_7b_hf'
EXPERTS = (QWEN, *(e for e in EXPERT_ORDER if e != QWEN))
METRIC = 'macro_wer_9_datasets'
AUDIO_FIELDS = ('sample_id','dataset','family','split','audio','source_audio','audio_path','ark_path',
                'audio_container','audio_byte_offset','audio_format','pcm_float32_sha256','pcm_sha256',
                'sample_rate_hz','sample_rate','channels','start','end','duration_sec','start_sample_16k',
                'end_sample_16k','start_seconds','end_seconds','channel_policy','preprocessing_id')


def check(ok, message):
    if not ok: raise ValueError(message)


def log(message):
    print(time.strftime('%Y-%m-%dT%H:%M:%S%z'), message, flush=True)


def read(path):
    return json.loads(Path(path).read_bytes())


def audio_only(row):
    # Never put a reference, pseudo-label, teacher hypothesis or ranking in a decoder request.
    out = {k: row[k] for k in AUDIO_FIELDS if k in row}
    check(out.get('sample_id') and (out.get('audio') or out.get('source_audio') or out.get('audio_path')), 'audio identity missing')
    return out


def frozen_rows(path, rows):
    path = Path(path)
    if path.exists():
        import itertools
        check(all(x == y for x,y in itertools.zip_longest(read_rows(path), rows, fillvalue=object())),
              'existing manifest changed: '+str(path))
    else:
        write_rows(path, rows)
    return path


def fresh_config(root, shards):
    raw = read(TEMPLATE)
    # Whitelist static ordinary-RSI inputs; never inherit old outputs, adapters or caches.
    keys = ('experts','train_candidates','train_assignments','train_metadata','candidate_receipt','embeddings',
            'seed','selection_lambda','selection_method','selection_alpha','selection_workers','selection_batch_size',
            'audit_manifest','audit_assignments','test_metadata','train_lr_mode','threads_per_worker',
            'train_checkpoint_interval','decode_prep_workers','native_prep_workers','ark_prep_workers')
    cfg = {k:raw[k] for k in keys}
    cluster = REPO/raw['audit_assignments']
    cfg.update(run_root=str(root),cache_root=str(root/'decode_cache'),dev_manifest=str(DEV/'dev_scoring.jsonl'),
               dev_assignments=str(cluster),audit_manifest=str(REPO/raw['audit_manifest']),audit_assignments=str(cluster),
               train_checkpoint_schedule='epoch_only',legacy_cache_roots=[],reuse_base_cache_any_shards=False,
               eval_decode_shards=shards,duration_balanced_sharding=True,devices=['0'])
    code = [REPO/'pipeline'/f for f in ('run_openasr_rsi_v1.py','rsi_expert_worker.py','rsi_audio.py','run_rsi_expert.sh')]
    code.extend(sorted((REPO/'experiments/decode_v2').glob('*.py')))
    cfg['_code_sha256'] = {str(p.relative_to(REPO)):digest(p) for p in code}
    return cfg


def stage_inputs(root, cfg):
    dev = root/'inputs/dev_audio.jsonl'
    frozen_rows(dev, (audio_only(x) for x in read_rows(DEV/'dev.jsonl')))
    devrows = load_test(cfg, 'dev_manifest')
    check(len(devrows) == 73158 and sum(1 for _ in read_rows(dev)) == 73347, 'unexpected Dev scope')
    check(official_aligner()('This is a test.', 'this is a test') == (0,4), 'official scorer not available')
    with ThreadPoolExecutor(max_workers=5) as pool:
        hs = dict(zip(EXPERTS, pool.map(lambda e:digest(cfg['experts'][e]['model']), EXPERTS)))
    frozen_json(root/'inputs/model_sha256.json', hs)
    common = dict(models=hs,decode_code=cfg['_code_sha256'],training=train_settings(cfg),init_policy='base_restart',
                  dev_manifest_sha256=digest(dev),dev_scoring_sha256=digest(DEV/'dev_scoring.jsonl'),
                  dev_assignments_sha256=digest(cfg['dev_assignments']),metadata_sha256=digest(cfg['test_metadata']),
                  template_sha256=digest(TEMPLATE), train_pool_receipt_sha256=digest(cfg['candidate_receipt']),
                  train_pool_speaker_receipt_sha256=digest(POOL/'speaker_filter_receipt.json'),
                  train_candidates_sha256=digest(cfg['train_candidates']),rounds=2,
                  protocol='fresh_gt_rover_6000_epoch_end_v3',train_pool_size=960421,proposal_per_cluster=OFFERED,
                  max_retained_per_cluster=KEEP,shared_prior_run_results=False)
    check(read(cfg['candidate_receipt'])['rows']==960421, 'unexpected training pool size')
    seal_protocol(root,common)
    return dev,devrows,hs,common


def seal_protocol(root, common):
    path=root/'run_contract.json'
    # Both previous protocols had 400 proposals per cluster. Require exact equality
    # for every R0 dependency and preserve the original contract before migrating.
    v2=dict(common,protocol='fresh_gt_rover_capped_epoch_end_v2',proposal_per_cluster=400)
    v1=dict(v2,protocol='fresh_gt_rover_4800_3600_v1',
            training=dict(common['training'],checkpoint_schedule='half_epoch'))
    v1['retained_per_cluster']=v1.pop('max_retained_per_cluster')
    for version, expected in (('v1',v1),('v2',v2)):
        old=root/f'run_contract.{version}.json'
        if old.exists():
            check(read(old)==expected,'prior R0 binding differs')
        if path.exists() and read(path).get('protocol')==expected['protocol']:
            check(read(path)==expected and not old.exists() and not (root/'rounds_contract.json').exists()
                  and not any(root.glob('round_[0-9][0-9]')), 'unsafe migration beyond R0 or changed inputs')
            path.rename(old)
    frozen_json(path,common)


def decode(cfg, e, audio, adapter, model_hash, cache):
    path = cached_decode(cfg,e,str(audio),adapter or None,cache,model_hash)
    check(Path(path).resolve().is_relative_to(Path(cache).resolve()), 'foreign decode result: '+str(path))
    return path


def checked_report(rows, pred):
    subset = {x['sample_id']:pred[x['sample_id']] for x in rows}
    report = score(rows,subset)
    report['empty_rate']=sum(not x['prediction'].strip() for x in subset.values()) / len(subset)
    return report


def base_stage(root,cfg,dev,devrows,models):
    def one(e):
        log('R0 fresh Base Dev: '+e)
        preds = decode(cfg,e,dev,None,models[e],root/'decode_cache')
        pred = load_predictions(preds)
        check(len(pred)==73347,'Base decode coverage')
        report = checked_report(devrows,pred)
        check(report['reference_words']==1595436,'unexpected Dev scoring denominator')
        frozen_json(root/'base'/e/'dev.json',report)
        return e,dict(expert=e,checkpoint='R0',base_sha256=models[e],adapter=None,adapter_sha256=None,
                      dev_score=report[METRIC],dev_predictions=str(preds),dev_predictions_sha256=digest(preds))
    with ThreadPoolExecutor(max_workers=5) as pool:
        accepted=dict(pool.map(one,EXPERTS))
    frozen_json(root/'base/accepted.json',accepted)
    return accepted


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-root',type=Path,default=RUN)
    p.add_argument('--phase',choices=['base-dev','all'],default='all')
    p.add_argument('--shards',type=int,default=16)
    args=p.parse_args();os.chdir(REPO)
    check(args.run_root.resolve()==RUN.resolve(),'fresh route requires the dedicated run directory')
    check(1<=args.shards<=128,'invalid shard count')
    root=RUN; root.mkdir(parents=True,exist_ok=True)
    check(os.environ.get('RSI_EXECUTION_MODE')=='fleet','use the distributed ordinary RSI fleet')
    q=Path(os.environ['RSI_FLEET_QUEUE_DIR']);check(q.resolve().is_relative_to(root.resolve()),'foreign fleet queue')
    with (root/'controller.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        cfg=fresh_config(root,args.shards)
        log('pinning raw model weights and designated Dev/filtered training pool')
        dev,devrows,models,common=stage_inputs(root,cfg)
        accepted=base_stage(root,cfg,dev,devrows,models)
        if args.phase=='all':
            from rounds import advance
            advance(root,cfg,dev,devrows,models,common,accepted)


if __name__=='__main__':
    main()
