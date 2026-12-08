"""Report the formal run from receipts and checkpoints; never submit a job."""
import argparse
from datetime import datetime
import json
from pathlib import Path

from formal_evidence_control import live_metrics
from rsi_rounds import EXPERTS


def read(p):
    return json.loads(p.read_bytes())


def snapshot(run):
    protocol=read(run/'formal_protocol.json')
    progress=read(run/'progress.json') if (run/'progress.json').is_file() else {}
    observed=[]
    for f in (run/'queue').glob('*/submission.json'):
        req=read(f)
        if req.get('phase')!='confirmed' or not req.get('job'):
            continue
        out=f.parent
        summaries=[read(s) for s in sorted(out.glob('gpu/node*/summary.json'))]
        cards=[c for s in summaries for c in s['cards']]
        record=dict(job=req['job'],stage=req['stage'],round=req['round'],request_created_utc=req['utc'],
                    submitted_utc=req.get('submit_utc'),
                    queue_state_at_last_poll=progress.get('state') if progress.get('job')==req['job'] else None)
        if len(summaries)==req.get('nodes',2):
            record.update(guard_complete=True,guard_ok=all(
                s.get('stop_reason') is None and s.get('worker_returncode')==0 for s in summaries),
                minimum_pct_by_card=[c.get('min_stable_utilization_pct',50) for c in cards],
                first_guard_sample_utc=min(s['started_utc'] for s in summaries),
                stable_mean_pct=[c['stable_mean_pct'] for c in cards],
                lowest_120s_mean_pct=[c['min_120s_mean_pct'] for c in cards],
                full_120s_windows=[c['full_window_count'] for c in cards])
        else:
            record.update(guard_complete=False,last_card_samples=live_metrics(out))
        observed.append(record)
    observed.sort(key=lambda j:j['request_created_utc'])
    rounds=[]
    for i in (1,2):
        dest=run/f'round{i}'
        src=run/'data' if i==1 else run/'round1/next'
        pub={}
        for kind in ('read','sonar'):
            path=src/(kind+'_publication.json')
            if path.is_file():
                r=read(path)
                pub[kind]=dict(producer=r['producer'],job=r['job'],rows={n:x['rows'] for n,x in r['splits'].items()})
        fits=[]
        for p in (dest/'router').glob('tmp*/request.json'):
            try:
                fits.append(Path(read(p)['prefix']).name)
            except (FileNotFoundError,json.JSONDecodeError):
                pass
        per_expert={}
        for expert in EXPERTS:
            folder=dest/'experts'/expert
            if folder.exists():
                files=sorted((folder/'checkpoints').glob('step_*/snapshot.json'))
                per_expert[expert]=dict(last_saved_step=int(files[-1].parent.name.split('_')[1]) if files else None,
                    validations_complete=sum(1 for _ in (folder/'checkpoints').glob('step_*/dev.json')),
                    finished=(folder/'complete.json').is_file())
        prepared=dest/'prepared.json'
        rounds.append(dict(round=i,frozen_training_rows=protocol['examples_per_round'],
            published_evidence=pub,router_fit_requests=fits,router_fit_complete=(dest/'router/fit_complete.json').is_file(),
            candidate_read_complete=(dest/'candidate_read/frozen.json').is_file(),
            prepared_training_rows=read(prepared)['rows'] if prepared.is_file() else None,experts=per_expert,
            complete=(dest/'iteration.json').is_file()))
    return dict(observed_at=datetime.now().astimezone().isoformat(timespec='seconds'),
                configured_minimum_pct=read(run/'queue_policy.json')['min_stable_utilization_pct'],
                controller_last_update=progress.get('utc'),phase=progress.get('phase'),error=progress.get('error'),
                rounds=rounds,allocations=observed,final_audit_complete=(run/'final_report.json').is_file())


if __name__=='__main__':
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('--run',type=Path,default=Path(__file__).resolve().parents[2]/'runs/rover_read_rsi_3600_20261203')
    print(json.dumps(snapshot(arg.parse_args().run.resolve()),ensure_ascii=False,indent=2))
