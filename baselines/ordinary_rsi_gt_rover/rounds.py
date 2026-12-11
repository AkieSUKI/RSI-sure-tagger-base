"""Two ordinary RSI training rounds. Keep the five-expert train-only vote separate from evaluation."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from multiprocessing import get_context
from pathlib import Path
import subprocess
import sys
import time

from quotas import N_CLUSTERS, KEEP, PROPOSALS
from run import (AUDIO_FIELDS, DEV, EXPERTS, HERE, METRIC, QWEN, REPO, active_parameters, audio_only,
                 backend_run, calibrate, check, checked_report, decode, digest, expert_parameters,
                 frozen_json, frozen_rows, load_predictions, load_test, log, read, read_rows,
                 run_epoch_trial, train_settings, write_json, write_rows)


# Two independent decode shards per card even when a single expert remains on the 32-card fleet.
CANDIDATE_DEV_SHARDS = 64


def _calibrate_expert(args):
    e, scoring, prediction_file = args
    ids = {row['sample_id'] for row in scoring}
    preds = {sid: row for sid, row in load_predictions(prediction_file).items() if sid in ids}
    # The ordinary estimator smooths each expert independently, including its own
    # complete-Earnings22 allocation and prior. Never average separate shards.
    return e, calibrate(scoring, {e: preds}, (e,))


def parallel_policy(scoring, states):
    keys = ('sample_id','dataset','reference','text','parent_id','chunk_index','cluster','duration_sec')
    compact = [{k: r[k] for k in keys if k in r} for r in scoring]
    with ProcessPoolExecutor(max_workers=len(EXPERTS), mp_context=get_context('spawn')) as pool:
        parts = dict(pool.map(_calibrate_expert, ((e, compact, states[e]['dev_predictions']) for e in EXPERTS)))
    first = parts[EXPERTS[0]]
    result = {k:v for k,v in first.items() if k not in ('weights','losses','support','global_support')}
    for key in ('weights','losses','support'):
        result[key] = {cluster: {e: parts[e][key][cluster][e] for e in EXPERTS} for cluster in first[key]}
    result['global_support'] = {e:parts[e]['global_support'][e] for e in EXPERTS}
    return result


def policy_for(folder, states, scoring, common):
    path=folder/'rover_policy.json'
    inputs=dict(dev_scoring_sha256=common['dev_scoring_sha256'],
                weights_sha256={e:s['adapter_sha256'] or s['base_sha256'] for e,s in states.items()},
                predictions_sha256={e:digest(s['dev_predictions']) for e,s in states.items()})
    check(inputs['predictions_sha256']=={e:s['dev_predictions_sha256'] for e,s in states.items()},
          'current expert predictions changed')
    if path.is_file():
        check(read(path)['inputs']==inputs,'round reliability inputs have changed')
    else:
        # Unscoreable partial Earnings22 meetings must not enter the dynamic vote weights.
        policy=parallel_policy(scoring,states)
        frozen_json(path, dict(**policy,inputs=inputs))
    return path


def train_one(root,folder,cfg,ridx,e,labels,dev_audio,dev_rows,model_hash,common):
    opts=train_settings(cfg)
    p,lr,epochs=expert_parameters(e,active_parameters(cfg),cfg)[0]
    seed=int(cfg['seed'])+ridx
    out=folder/'experts'/e
    receipt=read(labels.parent/'receipt.json')
    n=receipt['selected_count']
    batch=opts['batch_size']*opts['grad_accum']
    check(0<n<=3600 and batch==16 and epochs==2 and opts['checkpoint_schedule']=='epoch_only','invalid epoch budget')
    updates=(n+batch-1)//batch
    expected=[updates,2*updates]
    opts=dict(opts,checkpoint_interval=updates)
    contract=dict(expert=e,round=ridx,seed=seed,parameter_id=p,lr=lr,epochs=epochs,optimizer='AdamW',
                  base_sha256=model_hash,init='base_restart',training=opts,train_rows=n,expected_steps=expected,
                  labels_sha256=digest(labels),label_receipt_sha256=digest(labels.parent/'receipt.json'),
                  dev_audio_sha256=common['dev_manifest_sha256'],dev_score_sha256=common['dev_scoring_sha256'],
                  candidate_dev_shards=CANDIDATE_DEV_SHARDS,
                  training_code_sha256={f:digest(REPO/'pipeline'/f) for f in
                                         ('run_openasr_rsi_v1.py','rsi_epoch_trial.py','rsi_expert_worker.py',
                                          'rsi_tdt_loss.py','rsi_audio.py','run_rsi_expert.sh')})
    frozen_json(out/'candidate_contract.json',contract)
    binder=digest(out/'candidate_contract.json')
    timed=dict(cfg['experts'][e])
    timed['train']=['python3',str(HERE/'timed_train.py'),*timed['train']]
    train_cfg=dict(cfg,experts={**cfg['experts'],e:timed})
    def train(step,directory,prev,scale):
        log(f'R{ridx} {e}: ordinary base_restart train to {step}')
        backend_run(train_cfg,e,'train',dict(manifest=labels,output=directory,adapter='',seed=seed,lr=lr,epochs=epochs,
                    steps=expected[-1],stop_step=step,resume=prev,lr_scale=scale,contract_sha256=binder,**opts),
                    out/'logs'/f'train_{step:06d}.log')
    def evaluate(adapter):
        log(f'R{ridx} {e}: Dev decode {adapter.parent.name}')
        path=decode(dict(cfg,eval_decode_shards=CANDIDATE_DEV_SHARDS),e,dev_audio,str(adapter),model_hash,root/'decode_cache')
        pred=load_predictions(path)
        check(len(pred)==73347,'candidate dev decode coverage')
        rep=checked_report(dev_rows,pred)
        check(rep['items']==73158 and rep['reference_words']==1595436 and rep['dataset_count']==9,
              'candidate Dev scoring denominator differs from pinned Base')
        return path,rep
    s=run_epoch_trial(out,contract_sha256=binder,updates_per_epoch=updates,epochs=epochs,
                      checkpoint_interval=opts['checkpoint_interval'],checkpoint_schedule=opts['checkpoint_schedule'],
                      plateau_patience=opts['plateau_patience'],plateau_factor=opts['plateau_factor'],
                      min_lr_scale=opts['min_lr_scale'],train=train,evaluate=evaluate,digest=digest)
    check([c['step'] for c in s['checkpoints']]==expected,'checkpoint schedule mismatch')
    return e,dict(expert=e,checkpoint=f'R{ridx}:step_{s["best_step"]:06d}',base_sha256=model_hash,
                  adapter=s['adapter'],adapter_sha256=digest(s['adapter']),best_step=s['best_step'],
                  dev_predictions=s['dev_predictions'],dev_predictions_sha256=digest(s['dev_predictions']),
                  dev_score=s['best_dev_score'],training_summary=str(out/'training_summary.json'),
                  training_summary_sha256=digest(out/'training_summary.json'))


def training_round(root,folder,cfg,ridx,models,accepted,dev,devrows,common):
    from preselect import build_preselection
    from fuse_filter import build_labels
    frozen_json(folder/'input_experts.json',accepted)
    policy=policy_for(folder,accepted,devrows,common)
    log(f'R{ridx}: fresh ordinary Q-MMR over the filtered candidate pool')
    pick=Path(build_preselection(cfg,policy,folder/'preselection'))
    picks=list(read_rows(pick)); ids=[p['sample_id'] for p in picks]
    check(len(ids)==len(set(ids))==PROPOSALS,f'expected exactly {PROPOSALS} distinct selected examples')
    manifest=frozen_rows(folder/'train_decode_audio.jsonl',map(audio_only,picks))
    def train_decode(e):
        s=accepted[e]
        check(not s['adapter'] or digest(s['adapter'])==s['adapter_sha256'],'accepted weights changed')
        cache=folder/'train_decode_cache'  # fresh even if a later round retains the same weights and same audio
        path=decode(cfg,e,manifest,s['adapter'],models[e],cache)
        verified=load_predictions(path)
        check(list(verified)==ids, 'wrong train decode coverage/order')
        return e,path
    log(f'R{ridx}: decode {PROPOSALS} x 5 with this round\'s expert states')
    with ThreadPoolExecutor(max_workers=5) as pool:
        preds=dict(pool.map(train_decode,EXPERTS))
    frozen_json(folder/'train_decodes.json',dict(audio_sha256=digest(manifest),
                predictions={e:dict(path=str(p),sha256=digest(p),adapter_sha256=accepted[e]['adapter_sha256'],
                                    model_sha256=models[e]) for e,p in preds.items()}))
    labels=Path(build_labels(pick,preds,policy,folder/'labels'))
    rows=list(read_rows(labels))
    selected_ids=set(ids)
    receipt=read(labels.parent/'receipt.json')
    counts=Counter(r['cluster'] for r in rows)
    check(0<len(rows)==len({r['sample_id'] for r in rows})==receipt['selected_count']<=3600 and
          all(c in range(N_CLUSTERS) and n<=KEEP for c,n in counts.items()) and
          all(counts[c]==receipt['clusters'][str(c)].get('kept',0) for c in range(12)) and
          all(r['sample_id'] in selected_ids and r['label'].strip() and
              r['train_target_type']=='weighted_rover_pseudo_label' and r['human_gt_used_for_target'] is True
              for r in rows), 'training data incorrect')
    log(f'R{ridx}: {len(rows)} fused labels sealed; train five experts')
    def train(e):
        return train_one(root,folder,cfg,ridx,e,labels,dev,devrows,models[e],common)
    with ThreadPoolExecutor(max_workers=5) as pool:
        candidates=dict(pool.map(train,EXPERTS))
    frozen_json(folder/'candidates.json',candidates)
    chosen={e:candidates[e] if candidates[e]['dev_score']<accepted[e]['dev_score'] else accepted[e]
            for e in EXPERTS}
    frozen_json(folder/'accepted.json',chosen)
    frozen_json(folder/'dev_gate.json',dict(
        rule='strictly lower nine-domain Dev macro WER per expert; ordinary RSI checkpoint tie breakers',
        input_experts_sha256=digest(folder/'input_experts.json'),candidates_sha256=digest(folder/'candidates.json'),
        accepted_sha256=digest(folder/'accepted.json'),updates=[e for e in EXPERTS if chosen[e] is candidates[e]]))
    return candidates,chosen


def evaluate_test(root,cfg,dev,models,states):
    # Complete Test only after both rounds' Dev gates. Reuse solely this new run's verified identical audio.
    gatefiles=[root/f'round_{i:02d}'/'accepted.json' for i in (1,2)]
    frozen_json(root/'test/frozen_gates.json',{str(x):digest(x) for x in gatefiles})
    audit=load_test(cfg,'audit_manifest')
    drows=list(read_rows(dev))
    by_id={r['sample_id']:r for r in audit}; dev_ids={r['sample_id'] for r in drows}
    check(len(by_id)==len(audit)==75443 and len(dev_ids)==73347,'unexpected test split scope')
    for r in drows:
        a=by_id[r['sample_id']]
        check(a['pcm_sha256']==r['pcm_sha256'] and all(r.get(k)==a.get(k) for k in
              ('audio','start','end','duration_sec')),'Dev and Test waveform identity mismatch: '+r['sample_id'])
    extra=frozen_rows(root/'inputs/test_extra_audio.jsonl',
                      (audio_only(r) for r in audit if r['sample_id'] not in dev_ids))
    check(sum(1 for _ in read_rows(extra))==2096,'unexpected Test difference set')
    unique={s['checkpoint']:s for s in states.values()}
    def evaluate(item):
        name,s=item
        started=time.monotonic()
        fn=root/'test'/name.replace(':','_')
        check(digest(s['dev_predictions'])==s['dev_predictions_sha256'] and
              (not s['adapter'] or digest(s['adapter'])==s['adapter_sha256']),'sealed Qwen prediction or weights changed')
        rest=decode(cfg,QWEN,extra,s['adapter'],models[QWEN],root/'decode_cache')
        decoded=time.monotonic()
        more=load_predictions(rest);preds=load_predictions(s['dev_predictions'])
        check(set(preds)==dev_ids and set(more)==set(by_id)-dev_ids,'split prediction coverage mismatch')
        preds.update(more)
        combined=fn/'predictions.jsonl.gz'
        if not combined.is_file():
            write_rows(combined,(preds[r['sample_id']] for r in audit))
        else:
            check(load_predictions(combined)==preds,'sealed Test predictions mismatch')
        rep=checked_report(audit,preds)
        check(rep['items']==75443 and rep['reference_words']==1654518 and
              sum(x['units'] for x in rep['per_dataset'].values())==75108,'unexpected official Test denominator')
        frozen_json(fn/'test.json',dict(**rep,checkpoint=name,base_sha256=models[QWEN],adapter_sha256=s['adapter_sha256'],
                    predictions=str(combined),predictions_sha256=digest(combined),new_run_dev_rows=73347,test_extra=2096))
        # Wall times are observations, kept separate from immutable numerical scores;
        # retain the first complete observation across controller restarts.
        if not (fn/'timing.json').is_file():
            now=time.monotonic()
            write_json(fn/'timing.json',dict(test_report_sha256=digest(fn/'test.json'),
                reused_dev_rows=73347,extra_rows=2096,
                extra_decode_wall_seconds=decoded-started,merge_and_score_wall_seconds=now-decoded,
                total_wall_seconds=now-started))
        check(read(fn/'timing.json')['test_report_sha256']==digest(fn/'test.json'),'Test timing score binding')
        return name,str(fn/'test.json')
    with ThreadPoolExecutor(max_workers=len(unique)) as pool:
        paths=dict(pool.map(evaluate,unique.items()))
    return dict(model=QWEN,test={k:paths[s['checkpoint']] for k,s in states.items()},
                dev_decisions=list(map(str,gatefiles)),final_test=paths[states['R2_adopted']['checkpoint']])


def advance(root,cfg,dev,devrows,models,common,accepted):
    # Bind algorithm and orchestration separately from Base inference, so a
    # clean R0 decode never needs an old trial or a previously generated label.
    frozen_json(root/'rounds_contract.json', dict(
        code={str(p.relative_to(REPO)):digest(p) for p in
              [*(HERE/n for n in ('run.py','rounds.py','preselect.py','prepare_pool.py','fuse_filter.py','official_gt.py','timed_train.py','quotas.py')),
               *(REPO/'pipeline'/n for n in ('rsi_metrics.py','rsi_fusion.py','select_rsi_train.py','rsi_epoch_trial.py')),
               REPO/'docs/support/ordinary_rsi_gt_replay.py']},
        base_contract_sha256=digest(root/'run_contract.json'),base_states_sha256=digest(root/'base/accepted.json'),
        duration_balanced_shards=dict(base_dev=cfg['eval_decode_shards'],train_proposals=cfg['eval_decode_shards'],
                                      checkpoint_dev=CANDIDATE_DEV_SHARDS,test_extra=cfg['eval_decode_shards']),
        schedule='two rounds, up to 300 per cluster; each Base trains two epochs on actual retained rows; Dev once per epoch'))
    states={'R0':accepted[QWEN]}
    for idx in (1,2):
        folder=root/f'round_{idx:02d}'
        cand,accepted=training_round(root,folder,cfg,idx,models,accepted,dev,devrows,common)
        states.update({f'R{idx}_candidate':cand[QWEN],f'R{idx}_adopted':accepted[QWEN]})
    log('R1 and R2 Dev decisions frozen; decoding Qwen Test')
    report=evaluate_test(root,cfg,dev,models,states)
    frozen_json(root/'final_metrics.json',report)
    subprocess.run([sys.executable,str(HERE/'publish.py'),'--run-root',str(root)],check=True)
    log('Finished Qwen Test and published results')
