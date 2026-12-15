from guard import *
ids=registered()
assert ids and 'winner' in load('LOCK.json')
assert all(Path('jobs',s['name'],'done.json').exists() for s in load('jobs/ft.json'))
def relevant(raw):
 return [line for line in raw.splitlines() if line.split('|',1)[0].strip() in ids]
def terminal():
 rc,raw=vc('list','--show-all','--days','1');rows=relevant(raw)
 if rc or len(rows)!=len(ids):return
 stats=collections.Counter(x.split('|')[3].strip() for x in rows)
 if not set(stats)<={'Completed','Canceled','Terminated','Failed','Succeeded'}:return
 Path('jobs/terminal.txt').write_text('\n'.join(rows)+'\n')
 return stats
states=None
while time.time()<hard-120:
 states=terminal()
 if states:break
 time.sleep(6)
Path('jobs/close').touch()
while time.time()<hard-30:
 if list(read('jobs/guard.jsonl'))[-1]['event']=='clean':break
 time.sleep(3)
assert states and Path('jobs/STOP').is_file()
sweeps=[x for x in read('jobs/guard.jsonl') if x['event']=='queue_check']
assert len(sweeps)>=2 and all(x['code']==0 and not relevant(x['listing']) for x in sweeps[-2:])
rc,raw=vc('list');assert rc==0 and not relevant(raw)
receipt=dict(at=now(),registered=len(ids),states=states,active=0,stop=True,review_checks=3,latest=list(read('jobs/guard.jsonl'))[-1]['event'])
save('jobs/clean.json',receipt)
print(receipt)
