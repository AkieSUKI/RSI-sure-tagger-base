from guard import *
from submit import launch
tag=sys.argv[1];specs=load('jobs/'+tag+'.json')
assert time.time()<explore and not Path('LOCK.json').exists()
models=specs[0]['models']
while not all(Path('weights',m[:2],'step'+m[2:]+'.json').exists() for m in models):
 if time.time()>=explore-300 or Path('jobs/STOP').exists() or Path('LOCK.json').exists():raise TimeoutError()
 time.sleep(3)
subprocess.run([sys.executable,'-B','code/bind.py',*models],check=True)
assert not Path('LOCK.json').exists() and time.time()<explore-300
launch(specs)
