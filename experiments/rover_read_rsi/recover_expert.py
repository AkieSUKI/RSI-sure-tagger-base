"""Retry only measured low utilization, at most twice, with larger real batches and prefetch."""
import argparse
from pathlib import Path
import json
import subprocess
import sys

from rsi_rounds import EXPERTS
from utilization_evidence import recorded

TRAIN = dict(zip(EXPERTS,(8,8,8,4,8)))
DECODE = dict(zip(EXPERTS,(24,24,24,48,32)))

def retry(run, iteration, expert):
    receipts=sorted((run/'queue').glob(f'expert-r{iteration}-{expert}-*/submission.json'),
                    key=lambda p:p.stat().st_mtime)
    current=receipts[-1].parent
    marker=current/'recovery.json'
    if marker.exists():
        return bool(json.loads(marker.read_text())['retried'])
    summary=current/'gpu/summary.json'
    if not summary.is_file() or len(receipts)>=3:
        return False
    stats=json.loads(summary.read_text())
    samples=[json.loads(line) for line in (current/'gpu/samples.jsonl').read_text().splitlines()]
    if not samples or stats['worker_returncode']==0 or stats['missing'] or not stats.get('stop_reason',''):
        return False
    if samples[-1].get('rolling_120s_mean',100)>=recorded(samples[-1]):
        return False
    multiplier=2**len(receipts)
    args=[sys.executable,str(Path(__file__).with_name('vc_stage.py')),'expert','--run',str(run),
          '--round',str(iteration),'--expert',expert,'--decode-batch',str(min(DECODE[expert]*multiplier,96)),
          '--decode-workers','8','--prefetch',str(min(4, 1+len(receipts)))]
    # If training already committed, keep its exact binding, including a prior larger batch.
    trained=run/f'round{iteration}'/'experts'/expert/'training.json'
    if trained.exists():
        batch=json.loads(trained.read_text())['binding']['train_batch']
    else:
        batch=min(TRAIN[expert]*multiplier,32) if samples[-1]['phase']=='train' else TRAIN[expert]
    args.extend(['--batch',str(batch)])
    submitted=subprocess.run(args,check=False,capture_output=True,text=True)
    marker.write_text(json.dumps(dict(retried=submitted.returncode==0,previous=str(summary),argv=args,
            stdout=submitted.stdout,stderr=submitted.stderr,returncode=submitted.returncode),indent=2)+'\n')
    return submitted.returncode==0

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',type=Path,required=True)
    p.add_argument('--round',type=int,required=True)
    p.add_argument('--expert',choices=EXPERTS,required=True)
    a=p.parse_args()
    sys.exit(0 if retry(a.run,a.round,a.expert) else 1)
