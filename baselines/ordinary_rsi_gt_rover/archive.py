"""After the attempt stops, archive only verified small reports in a separate local Git ref."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

from cluster_submit import ROOT, RUN

def git(*args, env=None, data=None):
    return subprocess.check_output(['git', '-C', str(ROOT), *args], input=data, env=env).decode().strip()

def archive(attempt, source, follow):
    source = git('rev-parse','--verify',source+'^{commit}')
    root = ROOT/RUN
    q = root/'fleet_queues'/attempt
    final = ROOT/'results'/root.name
    while not (q/'shutdown.flag').exists():
        if not follow: return False
        if (root/'cluster/active_attempt').read_text().strip() != attempt: return False
        time.sleep(30)
    # The primary sets shutdown only after publish.py returns, or if the controller exits in error.
    outcome = 'complete'
    files = {}
    if (root/'final_metrics.json').is_file() and (final/'summary.json').is_file():
        for name in ('metrics.csv','README.md','summary.json'):
            files[name] = (final/name).read_bytes()
        summary = json.loads(files['summary.json'])
        assert summary['model']=='qwen3_asr_1_7b_hf' and len(summary['results']) == 5
        for gate in (1,2):
            for name in ('dev_gate.json','accepted.json'):
                files[f'R{gate}_{name}'] = (root/f'round_{gate:02d}'/name).read_bytes()
    else:
        # Partial clusters are valid training data; only an entirely empty manifest is terminal.
        empty = [p for p in root.glob('round_*/labels/receipt.json')
                 if json.loads(p.read_bytes()).get('status')=='empty_training_set']
        if len(empty)!=1:
            print('No sealed terminal report to archive.',flush=True)
            return False
        receipt=empty[0].read_bytes()
        if json.loads(receipt)['selected_count']!=0: raise ValueError('invalid empty-set receipt')
        files[empty[0].parents[1].name+'_empty_training_set.json']=receipt
        outcome='empty'
    for name in ('run_contract.json','rounds_contract.json'):
        files[name]=(root/name).read_bytes()
    # Check the code that actually produced the results, independently of the active checkout.
    actual = {**json.loads(files['run_contract.json'])['decode_code'], **json.loads(files['rounds_contract.json'])['code']}
    for name, expected in actual.items():
        blob=subprocess.check_output(['git','-C',str(ROOT),'show',source+':'+name])
        if hashlib.sha256(blob).hexdigest()!=expected: raise ValueError('Git provenance mismatch: '+name)
    ref = 'refs/heads/results/'+root.name+'-'+attempt+'-'+outcome
    prefix = (Path('results')/root.name).as_posix()
    with tempfile.TemporaryDirectory() as d:
        env = dict(os.environ,GIT_INDEX_FILE=str(Path(d)/'index'))
        git('read-tree',source,env=env)
        for name,data in files.items():
            blob=git('hash-object','-w','--stdin',data=data)
            git('update-index','--add','--cacheinfo','100644',blob,prefix+'/'+name,env=env)
        tree=git('write-tree',env=env)
        existing=subprocess.run(['git','-C',str(ROOT),'rev-parse','-q','--verify',ref],capture_output=True)
        if existing.returncode==0:
            if git('rev-parse',ref+'^{tree}')!=tree: raise ValueError('result ref exists with other content')
        else:
            obj=git('commit-tree',tree,'-p',source,'-m','Archive ordinary RSI GT '+attempt+' '+outcome)
            git('update-ref',ref,obj,'0'*len(obj))
        print(ref,git('rev-parse',ref),flush=True)
    return True

if __name__ == '__main__':
    import re
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--attempt',required=True);p.add_argument('--source',required=True)
    p.add_argument('--follow',action='store_true')
    a=p.parse_args()
    if not re.fullmatch('[a-zA-Z0-9_-]+',a.attempt): p.error('invalid attempt')
    archive(a.attempt,a.source,a.follow)
