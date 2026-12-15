from views import *
import random
def folds(meta):
 groups=collections.defaultdict(collections.Counter)
 for i,r in meta.items():groups[r['dataset']][r['group']]+=1
 mapping={}
 for d,c in groups.items():
  sizes=[0]*5
  for g in sorted(c,key=lambda x:(-c[x],h(1214120533,x))):
   k=sizes.index(min(sizes));k=mapping.setdefault(g,k);sizes[k]+=c[g]
 f={i:mapping[r['group']] for i,r in meta.items()}
 assert all(len({f[i] for i in meta if meta[i]['group']==g})==1 for g in mapping)
 return f
def targets(meta,rows):
 # Training-only reference alignment for cross-fitted routing, never candidate text/features.
 ref=index(read('data/test.jsonl'));labels={}
 for d,k,gt,items in m.scoring_units([r|meta[i] for i,r in ref.items()]):
  ids=[a['sample_id'] for a in items]
  base=[z[0] for i in ids for z in rows[i][1::2]]
  aligned=slots(base,norm(gt).split());offset=0
  for i in ids:
   labels[i]=aligned[offset:offset+len(rows[i])];offset+=len(rows[i])-1
   if len(ids)>1:labels[i][0]=labels[i][-1]=None
 return labels
def features(z,v,r,j,n,names):
 # Difference of candidate and anchor scores; no lexical identities.
 a=z[0];x={};ac={};d=r['dataset'];level=risk(r)
 def add(k,w):
  if w:x[k]=w
 def tag(k,w):
  if w:ac[k]=w
 gap=int(not v)-int(not a)
 edge=min(j,n-1-j)<3;long=int(len(v)>5)-int(len(a)>5)
 for k,t in [('gap',gap),('long',long),('num',int(any(c.isdigit() for c in v))-int(any(c.isdigit() for c in a))),('short',int(len(v)<=2)-int(len(a)<=2))]:
  add(k,t);add(d+k,t*.42);tag('risk'+str(level)+k,t*.35)
 add('edgegap',gap*edge);add('frontgap',gap*(j<3));add('tailgap',gap*(n-1-j<3))
 for idx,name in enumerate(names):
  s=int(z[idx]==v)-int(z[idx]==a)
  if not s:continue
  add(name,s);add(d+name,s*.4);add(name+'/edge',s*.45*edge)
  add(name+'/del',s*.35*(gap!=0));add(name+'/ins',s*.35*(gap<0))
  tag(name+'/cluster'+str(r['cluster']),s*.24)
  tag(name+'/risk'+str(level),s*.32)
  for key in ('multi_speaker','speaker_overlap','any_external_noise','music_present'):
   tag(name+'/'+key,s*.35*bool(r.get(key)))
  for key,mean,scale in [('snr_db',20,16),('dnsmos_sig',3.3,.65),('dnsmos_bak',3.5,.8),('nonspeech_ratio',.18,.3),('rt60_sec',.5,.55)]:
   t=r.get(key)
   if t is not None:tag(name+'/'+key,s*.28*max(-1.5,min(1.5,(t-mean)/scale)))
 return x,{k:v*.30 for k,v in ac.items()}
def dot(w,x):return sum(w.get(k,0)*v for k,v in x.items())
def fit(samples,held,reg=18):
 # L2 logistic with a diagonal preconditioner and fixed learning rate.
 w={};diag=collections.Counter()
 train=[(x,y) for f,x,y in samples if f!=held]
 for x,y in train:
  for k,v in x.items():diag[k]+=v*v*.25
 for _ in range(80):
  g={k:-reg*w.get(k,0) for k in diag}
  for x,y in train:
   err=y-1/(1+math.exp(-max(-35,min(35,dot(w,x)))))
   for k,v in x.items():g[k]+=v*err
  for k,v in g.items():w[k]=w.get(k,0)+.065*v/(reg+diag[k])
 return w
def run(version,aux,extra):
 start=time.time();tags=index(read('data/tags.jsonl'));meta=index(read('data/meta.jsonl'))
 names=['R0','pad','slow','fast']+extra+(['canary','parakeet','ark','hojo'] if aux else [])
 raw=views(names,tags);fold=folds(meta);save('cache/'+version+'_folds.json',fold)
 if extra:
  rows=load('cache/F4_slots.json');save('cache/'+version+'_slots.json',rows)
 else:rows=load('cache/'+('aux' if aux else 'single')+'.json')
 y=targets(meta,rows);samples=[];tests=[]
 for i,seq in rows.items():
  for j,z in enumerate(seq):
   if len(set(z))==1:continue
   for v in dict.fromkeys(z[1:]):
    if v==z[0]:continue
    x,ac=features(z,v,tags[i],j,len(seq),names);truth=y[i][j]
    if truth in (v,z[0]):samples.append((fold[i],x|ac,int(truth==v)))
    tests.append((i,j,v,x,ac))
 print(version,len(samples),len(tests),now(),flush=True)
 models=[]
 for k in range(5):
  models.append(fit(samples,k));print('fold',k,now(),flush=True)
 save('cache/'+version+'_models.json',models)
 train_s=time.time()-start
 for masked in (False,True):
  t=time.time();dec={};log=[]
  for i,j,v,x,ac in tests:
   w=models[fold[i]];val=dot(w,x)+(0 if masked else dot(w,ac))
   if val>dec.get((i,j),(0,None))[0]:dec[i,j]=(val,v)
  pred={}
  for i,seq in rows.items():
   pairs=[(z[0],dec.get((i,j),(0,z[0]))[1]) for j,z in enumerate(seq)]
   pred[i]=clean(render(pairs,raw['R0'][i]),tags[i],'always')
   log.append(dict(sample_id=i,fold=fold[i],group=meta[i]['group'],edits=[(j,b) for j,(a,b) in enumerate(pairs) if a!=b]))
  name=version+('_mask' if masked else '')
  lines('cache/'+name+'_decisions.jsonl',log)
  score(name,pred,dict(names=names,folds=5,reg=18,steps=80,rate=.065,tag_scale=.30,masked=masked,training_pairs=len(samples),training_with_prep_s=train_s,inference_s=time.time()-t))
if __name__=='__main__':run(sys.argv[1],sys.argv[1].startswith('F'),sys.argv[2:])
