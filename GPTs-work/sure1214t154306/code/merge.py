from common import *
import ctypes as c,struct
from export import header
merge=c.CDLL(str(W/'code/merge.so')).merge
merge.argtypes=[c.c_void_p]+[c.c_char_p]*4+[c.c_size_t]+[c.c_float]*3
def reader(p):
 f=open(p,'rb');hdr,off=header(f)
 def get(k):
  t=hdr[k];assert t['dtype']=='BF16'
  a,b=t['data_offsets'];f.seek(off+a);s=f.read(b-a);assert len(s)==b-a
  return s
 return hdr,get
src=Path(load('data/base_contract.json')['contract']['model'])
idx=load(src/'model.safetensors.index.json')['weight_map']
orig={k:reader(src/k) for k in set(idx.values())}
def build(suffix,label,coeff):
 assert not Path('LOCK.json').exists() and time.time()<load('clock.json')['train_end']
 begin=time.time();key=label+suffix+'224';path=Path(f'weights/{key}.safetensors')
 assert not path.exists()
 inputs=[tag+suffix+n for tag,n in [('A','384'),('B','224'),('C','224')]]
 sources=[reader(load('weights/'+m+'.json')['path']) for m in inputs]
 keys=sorted({k for (table,_),a in zip(sources,coeff) if a for k in table})
 head={};length=0
 for k in keys:
  d=orig[idx[k]][0][k];a,b=d['data_offsets']
  head[k]=dict(shape=d['shape'],dtype=d['dtype'],data_offsets=[length,length+b-a]);length+=b-a
 encoding=json.dumps(head,separators=(',',':')).encode()
 encoding+=b' '*(-len(encoding)%8)
 with open(path,'xb') as f:
  f.write(struct.pack('<Q',len(encoding)));f.write(encoding)
  for k in keys:
   ref=orig[idx[k]][1](k)
   vs=[get(k) if a and k in table else ref for (table,get),a in zip(sources,coeff)]
   assert all(len(e)==len(ref) for e in vs)
   out=c.create_string_buffer(len(ref))
   assert merge(out,ref,*vs,len(ref)//2,*coeff)==0
   f.write(out.raw)
 save('weights/'+key+'.json',dict(sha=sha(path),path=str(path),tensors=len(keys),weight='sure' if suffix=='s' else 'uniform',base_sha=sha('data/base_contract.json'),merge=dict(zip(inputs,coeff)),elapsed=time.time()-begin,at=now()))
 print(key,now(),len(keys),flush=True)
if __name__=='__main__':
 label=sys.argv[1];vals=list(map(float,sys.argv[2:]));assert len(vals)==3 and label in 'DEFG'
 for mode in ('s','u'):build(mode,label,vals)
