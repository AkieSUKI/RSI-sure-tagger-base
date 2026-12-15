from common import *
import shutil,struct
def header(f):
 n=int.from_bytes(f.read(8),'little')
 return json.loads(f.read(n)),8+n
def copy_bytes(src,dst,n):
 while n:
  x=src.read(min(2**22,n));assert x
  dst.write(x);n-=len(x)
def export(model):
 lock=load('LOCK.json');assert model==lock['winner']
 a=load('weights/'+model+'.json');assert a['sha']==lock['models'][model]['sha']==sha(a['path'])
 base=load('data/base_contract.json');src=Path(base['contract']['model'])
 dest=W/'weights'/'Qwen3-ASR-1.7B-SURE';dest.mkdir(exist_ok=True)
 for p in src.iterdir():
  if p.suffix in ('.json','.txt'):shutil.copyfile(p,dest/p.name)
 idx=load(src/'model.safetensors.index.json')['weight_map']
 with open(a['path'],'rb') as patch:
  tensors,off=header(patch);used=set()
  for name,expected in base['weights_sha256'].items():
   assert sha(src/name)==expected
   with open(src/name,'rb') as f,open(dest/(name+'.tmp'),'wb') as out:
    data,begin=header(f);f.seek(0)
    for k in sorted((x for x in tensors if idx[x]==name),key=lambda x:data[x]['data_offsets'][0]):
     row=data[k];new=tensors[k]
     assert row['shape']==new['shape'] and row['dtype']==new['dtype']=='BF16'
     u,v=row['data_offsets'];p,q=new['data_offsets'];assert q-p==v-u
     copy_bytes(f,out,begin+u-f.tell());f.seek(begin+v)
     patch.seek(off+p);copy_bytes(patch,out,q-p);used.add(k)
    shutil.copyfileobj(f,out,2**22)
   os.replace(dest/(name+'.tmp'),dest/name)
   assert (dest/name).stat().st_size==(src/name).stat().st_size
   with open(dest/name,'rb') as verify:
    for k in used:
     if idx[k]!=name:continue
     u,v=data[k]['data_offsets'];p,q=tensors[k]['data_offsets']
     verify.seek(begin+u);patch.seek(off+p)
     assert verify.read(v-u)==patch.read(q-p)
  assert used==tensors.keys()
 save(dest/'TRAINING_COMPLETE.json',dict(status='complete',at=now(),model=model,binding=a,replaced=len(used),files={p.name:sha(p) for p in dest.iterdir() if p.is_file() and p.name!='TRAINING_COMPLETE.json'}))
 print(dest,now())
if __name__=='__main__':export(load('LOCK.json')['winner'])
