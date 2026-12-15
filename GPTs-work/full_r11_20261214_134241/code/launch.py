from guard import *
from concurrent.futures import ThreadPoolExecutor
assert not registered() and not Path('jobs/STOP').exists()
def submit(j):return subprocess.run([sys.executable,'-B','code/submit.py',f'c{j:02}']).returncode
with ThreadPoolExecutor(4) as pool:
 codes=list(pool.map(submit,range(16)))
save('jobs/launch.json',dict(at=now(),codes=codes,ids=registered()))
assert not any(codes) and len(registered())==16
