from common import *
from concurrent.futures import ThreadPoolExecutor
assert load('jobs/clean.json')['active']==0 and load('results/verify.json')['mismatches']==0
assert Path('REPORT.md').is_file() and Path('weights/Qwen3-ASR-1.7B-SURE/TRAINING_COMPLETE.json').is_file()
paths=sorted(p for k in ['weights','data','jobs','results','code','logs'] for p in Path(k).rglob('*') if p.is_file() and not p.is_symlink() and '__pycache__' not in p.parts and not p.name.endswith(('.tmp','.lock')) and not p.name.startswith('checksum'))
paths+=sorted(p for p in Path('.').iterdir() if p.is_file() and p.suffix in ('.md','.json'))
def line(p):
 before=p.stat();t=sha(p);after=p.stat()
 assert before.st_mtime_ns==after.st_mtime_ns and before.st_size==after.st_size,p
 return t+'  '+str(p)+'\n'
with ThreadPoolExecutor(4) as tp,open('SHA256SUMS.tmp','w') as f:
 for r in tp.map(line,paths):f.write(r)
os.replace('SHA256SUMS.tmp','SHA256SUMS')
print(now(),len(paths),sum(p.stat().st_size for p in paths),sha('SHA256SUMS'))
