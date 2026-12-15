from guard import *
from plan import make
from submit import launch
subprocess.run([sys.executable,'-B','code/holdout.py'],check=True)
lock=load('LOCK.json');models=list(lock['models'])
assert models[:2]==[lock['winner'],lock['control']]
make('extra',models,2,'ft')
subprocess.run([sys.executable,'-B','code/batch_check.py','extra','ft'],check=True)
assert time.time()<hard-550
while time.time()<hard-550:
 rc,raw=vc('list')
 if rc==0 and sum(k in raw for k in registered())<=14:break
 time.sleep(5)
assert time.time()<hard-550
launch(load('jobs/ft.json'))
