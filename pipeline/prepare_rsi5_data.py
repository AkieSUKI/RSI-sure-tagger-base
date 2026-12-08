#!/usr/bin/env python3
"""Freeze disjoint RSI train/calibration/audit pools and exact ARK waveforms.

Selection is stratified by the existing K=12 assignments. No cluster is fitted.
The published ARK offset contains the exact mono PCM16 segment scored by the
experts; raw source files can be long/multichannel and are never used directly.
"""
from __future__ import annotations
import argparse, collections, concurrent.futures, gzip, glob, hashlib, heapq, io, json, random, re, struct, wave
from pathlib import Path

EXPERTS=("canary_qwen_2_5b","qwen3_asr_1_7b_hf","hojo_asr_v1","ark_asr_3b","parakeet_tdt_0_6b_v2")

def digest(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()

def canonical(path):
 return str(path)[len('/aistor'):] if str(path).startswith('/aistor/') else str(path)

def recording_group(row):
 src=row.get('source') or {}; aud=row.get('audio_source') or {}
 path=canonical(src.get('audio_path') or aud.get('source_path') or src.get('path') or row.get('audio') or '')
 stem=Path(path).stem
 dataset=str(src.get('dataset_name') or row.get('dataset') or '')
 # Utterance files from a known recording/session stay together.
 if 'voxpopuli' in dataset or 'voxpopuli' in path:
  stem=re.sub(r'_[a-z]{2}_\d+$','',stem)
  return 'voxpopuli|session|'+stem
 chapter=re.search(r'(\d+)[-_](\d+)[-_](\d+)$',stem)
 if chapter and any(x in (dataset+' '+path).lower() for x in ('libri','mls')):
  corpus='mls' if 'mls' in (dataset+' '+path).lower() else 'librispeech'
  return corpus+'|chapter|'+chapter[1]+'-'+chapter[2]
 if re.match(r'^(ES|IS|TS)\d{4}[a-d]',stem):
  return 'ami|session|'+stem[:7]
 # Canonical original recording path groups all its crops/channels together.
 if path:return 'recording|'+path
 return dataset+'|parent|'+str(row.get('parent_id') or src.get('sample_id') or row.get('sample_id'))

def iter_rows(paths):
 for p in paths:
  with gzip.open(p,'rt',encoding='utf-8') as f:
   for lineno,line in enumerate(f,1):
    if line.strip():yield p,lineno,json.loads(line)

def extract_segment(row,audio_dir):
 locator=row['ark_path']; path,offset=locator.rsplit(':',1)
 with open(canonical(path),'rb') as f:
  f.seek(int(offset)); header=f.read(12)
  if len(header)!=12 or header[:4]!=b'RIFF' or header[8:]!=b'WAVE':raise ValueError('ARK offset is not RIFF WAVE')
  n=struct.unpack('<I',header[4:8])[0]+8
  if not 44<=n<=64*1024*1024:raise ValueError('implausible RIFF length')
  data=header+f.read(n-12)
  if len(data)!=n:raise ValueError('truncated RIFF')
 with wave.open(io.BytesIO(data),'rb') as w:
  props=(w.getnchannels(),w.getframerate(),w.getsampwidth())
  if props!=(1,16000,2):raise ValueError('unexpected PCM properties '+repr(props))
  duration=w.getnframes()/w.getframerate();pcm=w.readframes(w.getnframes())
 if abs(duration-float(row['duration_sec']))>.025:raise ValueError('segment duration mismatch')
 sha=hashlib.sha256(pcm).hexdigest()
 if row.get('pcm16_sha256') and sha!=row['pcm16_sha256']:raise ValueError('published PCM16 hash mismatch')
 key=hashlib.sha256(row['sample_id'].encode()).hexdigest()
 dest=audio_dir/(key+'.wav')
 if dest.exists() and digest(dest)!=hashlib.sha256(data).hexdigest():raise ValueError('materialized file hash differs')
 if not dest.exists():dest.write_bytes(data)
 return dict(row,audio=str(dest.resolve()),decoded_duration_sec=duration,decoded_channels=1,decoded_sample_rate=16000,verified_pcm16_sha256=sha,materialized_sha256=hashlib.sha256(data).hexdigest())

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--input-glob',default='/aistor/hpc_stor01/home/tao.liu01/codes/asr/sure-tagger/workspace/runs/english_acoustic_full_20261017/merged/*.jsonl.gz')
 p.add_argument('--reference-dir',type=Path,default=Path('runs/first_v1/reference_v2'))
 p.add_argument('--output-dir',type=Path,default=Path('runs/rsi5_v1/data'))
 p.add_argument('--max-rows',type=int,default=1000000)
 p.add_argument('--train-per-cluster',type=int,default=40)
 p.add_argument('--calibration-per-cluster',type=int,default=20)
 p.add_argument('--audit-per-cluster',type=int,default=10)
 p.add_argument('--seed',type=int,default=20261115)
 p.add_argument('--max-duration',type=float,default=30.0)
 p.add_argument('--allow-review',action='store_true')
 p.add_argument('--exclude-manifest',type=Path,action='append',default=[],help='Exclude every recording/chapter group, ID and PCM in these prior manifests')
 a=p.parse_args();out=a.output_dir;out.mkdir(parents=True,exist_ok=True);audio_dir=out/'audio';audio_dir.mkdir(exist_ok=True)
 # Previous v3/v4 used a prefix of train_30s. Exclude every listed group,
 # including prior evaluation groups, for a conservative fresh experiment.
 excluded=set();old_paths=[]
 blocked_groups=set();blocked_ids=set();blocked_pcm=set()
 for path in a.exclude_manifest:
  for line in path.open():
   r=json.loads(line);blocked_groups.add(recording_group(r));blocked_ids.add(r['sample_id'])
   value=r.get('verified_pcm16_sha256') or r.get('pcm16_sha256')
   if value:blocked_pcm.add(value)
 for path in [Path('runs/first_v1/weighted_rover/train_30s.jsonl'),Path('runs/first_v1/weighted_rover/eval_30s.jsonl')]:
  if path.exists():
   old_paths.append(str(path))
   for line in path.open():
    r=json.loads(line);audio=canonical(r.get('audio',''));stem=Path(audio).stem
    if 'voxpopuli' in audio:excluded.add('voxpopuli|'+re.sub(r'_[a-z]{2}_\d+$','',stem))
    excluded.add('audio|'+audio)
 quotas={'train':a.train_per_cluster,'calibration':a.calibration_per_cluster,'audit':a.audit_per_cluster}
 rng=random.Random(a.seed);reservoir={s:{k:[] for k in range(12)} for s in quotas};seen_counts={s:collections.Counter() for s in quotas};stats=collections.Counter();seen_ids=set();seen_pcm=set();datasets=collections.Counter()
 with (a.reference_dir/'cluster_assignments.jsonl').open() as af:
  for index,(shard,line_no,r) in enumerate(iter_rows(sorted(glob.glob(a.input_glob)))):
   if a.max_rows and index>=a.max_rows:break
   line=af.readline()
   if not line:break
   ass=json.loads(line);sid=r.get('sample_id') or r.get('key')
   if sid!=ass.get('sample_id'):raise ValueError('assignment ID mismatch at '+str(index))
   stats['rows_joined']+=1
   if stats['rows_joined']%100000==0:print(json.dumps({'rows':stats['rows_joined'],'eligible':stats['eligible']}),flush=True)
   src=r.get('source') or {};audio=canonical(src.get('audio_path') or (r.get('audio_source') or {}).get('source_path') or '')
   group=recording_group(r);stem=Path(audio).stem
   if group in blocked_groups or sid in blocked_ids or r.get('pcm16_sha256') in blocked_pcm:stats['excluded_additional_holdout_group']+=1;continue
   old_group='voxpopuli|'+re.sub(r'_[a-z]{2}_\d+$','',stem)
   if ('audio|'+audio) in excluded or ('voxpopuli' in audio and old_group in excluded):stats['excluded_old_group']+=1;continue
   asr=r.get('asr') or {};status=r.get('asr_status') or {}
   if not all(str(asr.get(e) or '').strip() and status.get(e)=='ok' for e in EXPERTS):stats['excluded_missing_or_bad_expert']+=1;continue
   language=str(((r.get('tags') or {}).get('language_content') or {}).get('language') or '').lower()
   if language not in ('en','eng','english'):stats['excluded_not_english']+=1;continue
   if not a.allow_review and r.get('needs_review'):stats['excluded_review']+=1;continue
   d=float(r.get('duration_sec') or 0);cluster=int(ass['cluster']);max_d=40 if cluster in (10,11) else a.max_duration
   if not 2<=d<=max_d:stats['excluded_duration']+=1;continue
   if not r.get('ark_path'):stats['excluded_no_exact_ark']+=1;continue
   pcm=r.get('pcm16_sha256') or r.get('audio_sha256')
   if sid in seen_ids or (pcm and pcm in seen_pcm):stats['excluded_duplicate']+=1;continue
   seen_ids.add(sid)
   if pcm:seen_pcm.add(pcm)
   split_hash=int(hashlib.sha256((str(a.seed)+'|'+group).encode()).hexdigest()[:16],16)%10
   split='train' if split_hash<6 else ('calibration' if split_hash<8 else 'audit')
   item={'sample_id':sid,'key':r.get('key'),'cluster':cluster,'distances':ass.get('distances'),'support':ass.get('support'),'margin':ass.get('margin'),'dataset':r.get('dataset'),'group':group,'split':split,'duration_sec':d,'ark_path':r['ark_path'],'source':src,'audio_source':r.get('audio_source'),'parent_id':r.get('parent_id'),'audio_sha256':r.get('audio_sha256'),'pcm16_sha256':r.get('pcm16_sha256'),'experts':{e:asr[e] for e in EXPERTS},'expert_status':{e:status[e] for e in EXPERTS},'rover_proxy':r.get('rover_transcript'),'needs_review':r.get('needs_review'),'review_flags':r.get('review_flags'),'tags':r.get('tags'),'merged_shard':shard,'merged_line':line_no}
   stats['eligible']+=1;seen_counts[split][cluster]+=1;datasets[r.get('dataset')]+=1
   pool=reservoir[split][cluster];q=quotas[split]
   # Prefer <=12s, then sample uniformly within the two duration tiers.
   # A bounded heap keeps the worst retained priority at its root.
   entry=(-int(d>12),-rng.random(),stats['eligible'],item)
   if len(pool)<q:heapq.heappush(pool,entry)
   elif q and entry>pool[0]:heapq.heapreplace(pool,entry)
 raw=[entry[3] for s in quotas for k in range(12) for entry in reservoir[s][k]]
 (out/'selected_raw.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in raw),encoding='utf-8')
 results=[];errors=[]
 def materialize(r):
  try:return extract_segment(r,audio_dir),None
  except Exception as exc:return None,{'sample_id':r['sample_id'],'split':r['split'],'cluster':r['cluster'],'error':str(exc)}
 with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
  for r,e in pool.map(materialize,raw):
   if e:errors.append(e)
   else:results.append(r)
 for split in quotas:
  selected=[r for r in results if r['split']==split];rng.shuffle(selected)
  (out/(split+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in selected),encoding='utf-8')
 groups={s:{r['group'] for r in results if r['split']==s} for s in quotas}
 hashes={s:{r['verified_pcm16_sha256'] for r in results if r['split']==s} for s in quotas}
 overlaps={x+'__'+y:{'groups':len(groups[x]&groups[y]),'pcm16':len(hashes[x]&hashes[y])} for x,y in [('train','calibration'),('train','audit'),('calibration','audit')]}
 if any(v for o in overlaps.values() for v in o.values()):raise ValueError('split leakage detected '+str(overlaps))
 report={'seed':a.seed,'k':12,'frozen_assignment_join':'sample_id verified each row','reference_contract_sha256':digest(a.reference_dir/'cluster_contract.json'),'max_rows':a.max_rows,'stats':dict(stats),'quotas':quotas,'eligible_coverage':{s:dict(seen_counts[s]) for s in quotas},'selected_coverage':{s:dict(collections.Counter(r['cluster'] for r in results if r['split']==s)) for s in quotas},'selected_counts':{s:sum(r['split']==s for r in results) for s in quotas},'selected_datasets':dict(collections.Counter(r['dataset'] for r in results)),'duration_summary':{s:{'mean':sum(r['duration_sec'] for r in results if r['split']==s)/max(1,sum(r['split']==s for r in results)),'max':max([r['duration_sec'] for r in results if r['split']==s],default=0),'at_most_12s':sum(r['split']==s and r['duration_sec']<=12 for r in results)} for s in quotas},'sampling_priority':'Prefer <=12 seconds; uniform random priority within short/long tiers per cluster and split','split_overlap':overlaps,'excluded_previous_manifests':old_paths,'excluded_previous_groups':len(excluded),'audio_source':'exact published mono PCM16 RIFF at ark_path; hashes and durations verified','errors':errors,'note':'Group identity uses canonical raw recording path, VoxPopuli session, Libri chapter, AMI meeting. Speaker identity is unavailable in some source datasets; no speaker-disjointness claim. Human GT absent; rover_proxy is weak.'}
 (out/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
 report['additional_exclusion_manifests']={str(p):digest(p) for p in a.exclude_manifest}
 report['additional_excluded_groups']=len(blocked_groups)
 (out/'report.json').write_text(json.dumps(report,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
 print(json.dumps(report,ensure_ascii=False),flush=True)
 if errors:raise RuntimeError('materialization failures; see report')

if __name__=='__main__':main()
