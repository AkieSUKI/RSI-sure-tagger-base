from views import *
def riskvote(name,weights,extra,mask=False):
 t=time.time();tags=index(read('data/tags.jsonl'));names=['R0','pad','slow','fast']+extra
 raw=views(names,tags);rows=load('cache/single.json') if not extra else load('cache/'+extra[-1]+'_slots.json')
 pred={};evidence=[]
 for i,r in tags.items():
  level=risk(r) if not mask else 1
  w=weights[level];assert len(w)==len(names)
  seq=vote(rows[i],w);pred[i]=clean(render(seq,raw['R0'][i]),r,'always')
  evidence.append(dict(sample_id=i,risk=level,weights=w,slots_changed=sum(a!=b for a,b in seq)))
 lines('cache/'+name+'.weights.jsonl',evidence)
 score(name,pred,dict(names=names,weights=weights,mask=mask,inference_s=time.time()-t))
if __name__=='__main__':
 if len(sys.argv)==1:
  for name,w in [('R5',[1,1.24,.84,.84]),('R6',[1,1.95,.4,.4])]:
   riskvote(name,[w,[1.22,1,.84,.84],[1.22,1,.84,.84]],[])
 else:
  extra=sys.argv[1:];tags=index(read('data/tags.jsonl'));names=['R0','pad','slow','fast']+extra
  raw=views(names,tags);save('cache/'+extra[-1]+'_slots.json',cache(names,tags,raw))
  if len(extra)==1:
   w=[[1,1.3,.76,.76,.92],[1.22,1,.84,.84,.92],[1.25,.93,.86,.86,.76]]
   riskvote('R7_mask',w,extra,True);riskvote('R7',w,extra)
  else:
   w=[[.8,1.48,.68,.68,1.,1.1],[1.,1.,.8,.8,.9,1.2],[1.,1.,.9,.9,.72,1.12]]
   riskvote('R8_mask',w,extra,True);riskvote('R8',w,extra)
