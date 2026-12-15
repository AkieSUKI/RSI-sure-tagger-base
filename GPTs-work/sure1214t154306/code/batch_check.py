from common import *
from qwen3_full_dev_worker import batches
phase=sys.argv[1]
if phase=='extra':assert Path('LOCK.json').exists()
src=EX/'test_only.jsonl' if phase=='extra' else D/'data/dev.jsonl'
n=8 if phase=='extra' else 16
s=[[] for _ in range(n)]
for j,x in enumerate(read(src)):s[j%n].append({k:x[k] for k in ['sample_id','duration_sec','audio','start','end','pcm_sha256','dataset']})
exact={(rank,i):b for rank,rows in enumerate(s) for i,b in enumerate(batches(rows,48,560))}
for tag in sys.argv[2:]:
 seen=set()
 for path in sorted(Path('data').glob(tag+'-*.plan')):
  for rank,i,b in read(path):
   assert exact[rank,i]==b and (rank,i) not in seen
   seen.add((rank,i))
 assert seen==exact.keys()
 print(tag,len(exact),sum(map(len,exact.values())),now())
