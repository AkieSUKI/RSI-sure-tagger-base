from router import *
def apply(src,name,extra,scale):
 t=time.time();tags=index(read('data/tags.jsonl'))
 names=['R0','pad','slow','fast']+extra+['canary','parakeet','ark','hojo']
 raw=views(names,tags)
 rows=load('cache/'+src+'_slots.json' if extra else 'cache/aux.json')
 models=load('cache/'+src+'_models.json');fold=load('cache/'+src+'_folds.json')
 pred={};log=[]
 for i,seq in rows.items():
  pairs=[];w=models[fold[i]]
  for j,z in enumerate(seq):
   best=z[0];val=0
   for v in dict.fromkeys(z[1:]):
    if v==z[0]:continue
    x,ac=features(z,v,tags[i],j,len(seq),names)
    value=dot(w,x)+scale*dot(w,ac)
    if value>val:val=value;best=v
   pairs.append((z[0],best))
  pred[i]=clean(render(pairs,raw['R0'][i]),tags[i],'always')
  log.append(dict(sample_id=i,fold=fold[i],edits=[(j,b) for j,(a,b) in enumerate(pairs) if a!=b]))
 lines('cache/'+name+'_decisions.jsonl',log)
 score(name,pred,dict(names=names,source=src,scale=scale,inference_s=time.time()-t))
if __name__=='__main__':apply(sys.argv[1],sys.argv[2],sys.argv[3:],.2)
