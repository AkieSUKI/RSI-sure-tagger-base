"""Run on the VC submission host. Drain surplus decode pods and refill from the live backlog."""
import argparse
from collections import defaultdict
import fcntl
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from cluster_submit import GROUP_SIZE, ROOT, RUN, submit

sys.path.insert(0, str(ROOT / 'experiments/rover_read_rsi'))
from utilization_window import UtilizationWindow

def read(path):
    return json.loads(path.read_bytes())

def scheduler():
    env = {k:v for k,v in os.environ.items() if k.lower() not in ('http_proxy','https_proxy','all_proxy')}
    rows = subprocess.run(['vc','list'], env=env, capture_output=True, text=True, check=True,
                          timeout=55).stdout.splitlines()
    fields = None
    jobs = {}
    for line in rows:
        cols = [c.strip() for c in line.split('|')]
        if cols[0] == 'Name':
            fields = cols
        if cols[0].startswith('job-'):
            if fields is None or len(cols) != len(fields):
                raise ValueError('unknown vc list table')
            row = dict(zip(fields,cols))
            if row['Status'] not in ('Completed','Canceled','Failed','Succeeded'):
                jobs[cols[0]] = row
    if fields is None or not {'Status','CPU','GPU','queue'} <= set(fields):
        raise ValueError('unknown vc list header')
    return jobs

def current_cards(q, now):
    cards = {}
    for f in (q/'utilization/latest').glob('*.json'):
        r = read(f)
        if -10 <= now-r['timestamp'] <= 25:
            cards[r['gpu_key']] = r
    return cards

def hardware_windows(q, live):
    # An independent all-card measure: include idle intervals, warmup, mixed jobs and zeros.
    # Read only the recent tail; both primary devices write to the same file.
    history = defaultdict(list)
    for f in (q/'utilization/samples').glob('*.jsonl'):
        if not any(k.startswith(f.stem) for k in live):
            continue
        with f.open('rb') as h:
            start = max(0, h.seek(0,2)-128*1024)
            h.seek(start)
            if start: h.readline()
            for line in h:
                if not line.endswith(b'\n'): continue
                r = json.loads(line)
                if r['gpu_key'] in live:
                    history[r['gpu_key']].append((r['timestamp'],r['util_pct']))
    out = {}
    for k, data in history.items():
        window = UtilizationWindow()
        fields = {}
        end = data[-1][0]
        last = float('-inf')
        for tick, val in data:
            if tick < end-135 or tick <= last: continue
            fields,_ = window.observe(tick,val)
            last = tick
        if 'rolling_120s_mean' in fields:
            out[k] = round(fields['rolling_120s_mean'],2)
    return out

def decisions(groups, cards, pending, quiet_s, capacity):
    retire = []
    available = 0
    for token, size, draining in groups:
        if draining: continue
        members = [r for k,r in cards.items() if k.startswith('aux_'+token+'_')]
        active = sum(bool(r['active_jobs']) for r in members)
        available += max(0,size-active)
        # Complete outstanding assignments. Each unoccupied task in the group can exit at once.
        if not pending and quiet_s >= 150 and len(members) == size and active < size:
            retire.append(token)
    local_idle = sum(not r['active_jobs'] for k,r in cards.items() if k.startswith('n0_g'))
    # Do not double-count pods already waiting in VC or recently submitted but still starting.
    return retire, max(0, min(capacity, pending-available-local_idle))

def remaining_capacity(jobs, recs):
    # VC Running rows can describe only the pods placed so far. Count all still
    # requested pods in this attempt even when --min-task allowed a partial start.
    reserved=set(jobs)
    gpus=sum(int(j['GPU']) for j in jobs.values())
    cpus=sum(int(j['CPU']) for j in jobs.values())
    for jid,r in recs:
        row=jobs.get(jid,{})
        reserved.add(jid)
        gpus+=max(0,r['cards']-int(row.get('GPU',0)))
        cpus+=max(0,r.get('cpus',8*r['cards'])-int(row.get('CPU',0)))
    cpu_free=max(0,256-cpus)
    return max(0,min(32-gpus,cpu_free//4,max(0,20-len(reserved))*GROUP_SIZE)),cpu_free


def manage(attempt):
    run = ROOT/RUN
    cluster = run/'cluster'
    q = run/'fleet_queues'/attempt
    lock = (cluster/'elastic.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    quiet = None
    last_live = time.monotonic()
    latest = cluster/('elastic_'+attempt+'.json')
    while (cluster/'active_attempt').read_text().strip() == attempt and not (q/'shutdown.flag').exists():
        try:
            now = time.time()
            info = read(q/'shared_workers_v1/relay.json')
            if info['attempt'] != attempt or info['status'] != 'running' or abs(now-info['timestamp']) > 45:
                raise ValueError('relay heartbeat stale')
            last_live = time.monotonic()
            jobs = scheduler()
            recs = []
            for f in sorted(cluster.glob('gtr-*.json')):
                r = read(f)
                if r['attempt'] != attempt or r['returncode'] != 0: continue
                jid = r['result'].strip()
                if not re.fullmatch(r'job-[a-z0-9-]+',jid): continue
                if jid in jobs or time.time()-r['time'] < 90:
                    recs.append((jid,r))
            if not any(j in jobs and r['role']=='primary' for j,r in recs):
                raise ValueError('primary is absent from the VC active list')
            free,cpu_free = remaining_capacity(jobs,recs)
            groups = [(r['job_description'].rsplit('-',1)[1],r['cards']) for j,r in recs if r['role']=='aux']
            groups = [(t,s,(q/'drain'/t).exists()) for t,s in groups]
            fleet = info['fleet']
            quiet = None if fleet['pending'] or not fleet['done'] and not fleet['claimed'] else quiet or time.monotonic()
            quiet_s = time.monotonic()-quiet if quiet is not None else 0.
            cards = current_cards(q,time.time())
            windows = hardware_windows(q,cards)
            retire, n = decisions(groups,cards,fleet['pending'],quiet_s,free)
            enrolled = sum(r['cards'] for _,r in recs)
            row = dict(timestamp=time.time(),attempt=attempt,fleet=fleet,allocated_or_pending=enrolled,
                       fresh_cards=len(cards),busy_cards=sum(bool(r['active_jobs']) for r in cards.values()),
                       window_cards=len(windows),all_allocated_windows_complete=enrolled==len(windows)==len(cards),
                       mean_120s_pct=round(sum(windows.values())/len(windows),2) if windows else None,
                       below_50_cards=sum(v<50 for v in windows.values()),per_card_120s_pct=windows,
                       drain_requests=retire,add_requested=n,quiet_seconds=int(quiet_s))
            tmp=latest.with_suffix('.tmp')
            tmp.write_text(json.dumps(row,indent=2)+'\n')
            tmp.replace(latest)
            with latest.with_suffix('.jsonl').open('a') as log: log.write(json.dumps(row)+'\n')
            if retire:
                (q/'drain').mkdir(exist_ok=True)
                for token in retire: (q/'drain'/token).touch()
            if n:
                with (cluster/'submit.lock').open('a') as submit_lock:
                    fcntl.flock(submit_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    for i in range(0,n,GROUP_SIZE):
                        if (q/'shutdown.flag').exists(): break
                        size=min(GROUP_SIZE,n-i)
                        cpus=min(8,cpu_free//(n-i))
                        submit('aux',attempt,1,size,True,'all',cpus)
                        cpu_free-=cpus*size
        except (OSError, ValueError, KeyError, subprocess.SubprocessError) as e:
            print(time.strftime('%F %T'), type(e).__name__, e, flush=True)
            # An abruptly terminated primary may leave no shutdown.flag. Never resubmit blindly.
            if time.monotonic()-last_live > 900: raise
        time.sleep(20)
    print('Elastic supervisor stopped:',attempt,flush=True)

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--attempt',required=True)
    a=p.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+',a.attempt): p.error('invalid attempt')
    manage(a.attempt)
