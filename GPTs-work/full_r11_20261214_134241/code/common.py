import os,sys,json,hashlib,time,gzip,collections,math,datetime
from pathlib import Path
W=Path(__file__).resolve().parents[1]; R=W.parents[1]; D=R/'runs/openasr_rsi_upstream_train_v1'
P=D/'upstream_teachers/stratified_1m_versions/20261210_speaker_filter/before_pool'
B=R/'runs/qwen3_base_dev74617_8dcu_20261130'
os.chdir(W);sys.path.insert(0,str(R/'pipeline'))
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(2**20),b''):h.update(b)
 return h.hexdigest()
def read(p):
 with (gzip.open if str(p).endswith('.gz') else open)(p,'rb') as f:
  for x in f:yield json.loads(x)
def load(p):return json.loads(Path(p).read_text())
def save(p,x):Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def lines(p,rows):
 with open(p,'w') as f:
  for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
def index(rows):
 out={}
 for r in rows:
  i=r['sample_id'];assert i not in out,i;out[i]=r
 return out
def quota(count,n):
 s=sum(count.values());q={k:v*n//s for k,v in count.items()}
 for k in sorted(q,key=lambda k:(-count[k]*n%s if count[k]*n%s else s,k))[:n-sum(q.values())]:q[k]+=1
 assert sum(q.values())==n
 return q
def h(seed,i):return hashlib.sha256(f'{seed}|{i}'.encode()).hexdigest()
def now():return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat()


OLD=W.parent/'sure5k_20261214_120531'
EX=R/'runs/qwen3_full_dev_test_gt_8dcu_20261201/eval'
