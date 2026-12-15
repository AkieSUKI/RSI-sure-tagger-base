from views import *
def branch(i,raw):
 anchor=raw['joint'][i];base=norm(anchor).split()
 arrays=[slots(base,norm(raw[k][i]).split()) for k in ('joint','pad','prompt')]
 return render(vote(list(zip(*arrays)),[1.1,1,1]),anchor)
def run():
 t=time.time();tags=index(read('data/tags.jsonl'));raw=views(['joint','pad','prompt','R0'],tags)
 masked=index(read('results/R10_mask/predictions.jsonl'))
 pred={};log=[]
 for i,r in tags.items():
  swap=r['dataset'] not in ('ami_cleaned','earnings22_cleaned_aa_chunked') and risk(r)==0
  pred[i]=clean(branch(i,raw),r,'always') if swap else masked[i]['prediction']
  log.append(dict(sample_id=i,low_risk_branch=swap))
 lines('cache/R13_decisions.jsonl',log)
 score('R13',pred,dict(names=['R0','pad','slow','fast','context','joint','prompt'],inference_s=time.time()-t))
if __name__=='__main__':run()
