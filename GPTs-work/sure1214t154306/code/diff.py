from common import *
from export import header
import ctypes as c
measure=c.CDLL(str(W/'code/diff.so')).compare
measure.argtypes=[c.c_char_p]*3+[c.c_size_t,c.POINTER(c.c_double)]
base=Path(load('data/base_contract.json')['contract']['model'])
idx=load(base/'model.safetensors.index.json')['weight_map']
def reader(path):
 f=open(path,'rb');hdr,off=header(f)
 def get(k):
  s,e=hdr[k]['data_offsets'];assert hdr[k]['dtype']=='BF16'
  f.seek(off+s);data=f.read(e-s);assert len(data)==e-s;return data
 return hdr,get
orig={f:reader(base/f)[1] for f in set(idx.values())}
for model in sys.argv[1:]:
 alt=model[0]+'u'+model[2:]
 keys,a=reader(load('weights/'+model+'.json')['path'])
 keys2,b=reader(load('weights/'+alt+'.json')['path'])
 assert keys.keys()==keys2.keys()
 rows={};total=[0.]*7;count=0
 for k in sorted(keys):
  x=orig[idx[k]](k);y=a(k);z=b(k);n=len(x)//2
  assert len(x)==len(y)==len(z)
  v=(c.c_double*7)()
  assert measure(x,y,z,n,v)==0
  rows[k]=[n]+list(v);total=[p+q for p,q in zip(total,v)];count+=n
 p,q,r,d,e,f,g=total
 summary=dict(n=count,vs_base=int(p),uniform_vs_base=int(q),between=int(r),relative_l2=math.sqrt(e/d),uniform_relative_l2=math.sqrt(f/d),cosine=(e+f-g)/2/math.sqrt(e*f),matrices=len(keys),diff_matrices=sum(x[3]!=0 for x in rows.values()))
 print(now(),model,summary,flush=True)
 save('results/'+model+'/parameter_diff.json' if Path('results',model).exists() else 'weights/'+model+'.diff.json',dict(summary=summary,cols='n,changedS,changedU,SvsU,base2,dS2,dU2,SvsU2',rows=rows))
