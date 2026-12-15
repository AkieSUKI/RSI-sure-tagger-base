from guard import *
tag,after=sys.argv[1:3]
specs=load('jobs/'+after+'.json')
while not all(prefix+s['name'] in registered().values() for s in specs):
 assert time.time()<explore-880 and not Path('LOCK.json').exists() and not Path('jobs/STOP').exists()
 time.sleep(5)
subprocess.run([sys.executable,'-B','-u','code/fill.py',tag],check=True)
