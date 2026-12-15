# Insert before the common weighting and provenance block of select_train.py.
quota={'sp_edit':320,'sp_repeat':192,'sp_keep':384,'giga_know':400,'giga_rep':448,'giga_restore':480,'giga_keep':288,'vox_restore':448,'vox_keep':320,'libri_keep':304}
assert sum(quota.values())==3584,sum(quota.values())
original=choose
def rep(x):return any(x[j:j+t]==x[j+t:j+2*t] for t in (1,2,3) for j in range(len(x)-2*t+1))
def choose(r):
 f=r['family'];gt=r['gt'].strip();b=r['base'].strip()
 x=words(b);y=words(gt)
 if not x or not y or len(b.split())>55 or r['duration_sec']>15.5:return
 if f=='gigaspeech' and L.distance(x,y)<=max(1,len(x)*.15):
  if 'you know' in ' '.join(x) and 'you know' in ' '.join(y):return 'giga_know',b
  if rep(x) and rep(y):return 'giga_rep',b
 v=original(r)
 if not v:return
 k,t=v
 if k in ['sp_edit','sp_repeat']:
  # External GT must differ only by deleted words; keep the other tokens and case in the teacher style.
  if L.distance(x,y)!=len(x)-len(y):return
  spans=list(re.finditer("[A-Za-z0-9'’]+",b))
  if len(spans)!=len(x):return
  t=b
  for op,i,j,m,n in reversed(list(L.opcodes(x,y))):
   if op!='delete':continue
   start=spans[i].start();end=spans[j].start() if j<len(x) else spans[j-1].end()
   t=t[:start]+t[end:]
  t=t.strip(' ,');t=t[:1].upper()+t[1:]
  if words(t)!=y:return
 if k=='sp_other':return
 return k,t
