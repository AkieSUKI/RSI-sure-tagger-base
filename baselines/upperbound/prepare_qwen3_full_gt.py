#!/usr/bin/env python3
"""Build the full Dev+Audit union from official labels; local, reproducible, no ASR.

The frozen Earnings22 chunks repeat a parent transcript. Use the publisher's
word timings where supported by the current audio; otherwise use monotone word
alignment of independent cached chunk hypotheses. Predictions never supply SFT
target tokens. Keep GT character spans and audit each inferred boundary.
"""
import argparse
import bisect
import csv
import gzip
import hashlib
import json
import re
from collections import Counter, defaultdict
from itertools import accumulate
import sys
from pathlib import Path
import statistics
import rapidfuzz
from rapidfuzz.distance import Levenshtein as Distance

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'pipeline'), str(HERE)]

SOURCES = ROOT / 'runs/openasr_rsi_upstream_train_v1'
DEFAULT = ROOT / 'runs/qwen3_full_dev_test_gt_8dcu_20261201'
DATASET = 'earnings22_cleaned_aa_chunked'
REV = 'c05ab6fd8b4b627d123c922a22a39e993dd37635'
REVDIGEST = {'4475604':'d271cba642df83f2a54909d1b98ea84a30c5825eafff02f73dbf6f83f22d2349',
 '4482968':'dc7f9e7fb7feafc6c2ba46631a2305bffac3207ee508c81937241dfeeec3ca0d',
 '4471586':'2cf6a449743dfb92b361abd1d0b30b76de4bcdab8b6f623697eb601bd9058996',
 '4474955':'ea6af551b70bd58f2bd7642896e24b1a1ff1d108c3b1a825bb200edd9066ea5c',
 '4483046':'020d7d04a031a0b86cf0577f8e4c3dc76db0f07ca9b6b3898dfa0f6b3c1ad887',
 '4468919':'64c1d9ab5b23e391fd1407e4579f7f50547294caeb5135d40d8f14e499260c6d'}

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as s:
        for chunk in iter(lambda:s.read(2**20),b''): h.update(chunk)
    return h.hexdigest()

def rows(p):
    with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as s:
        for line in s: yield json.loads(line)

def keys(words):
    return [re.sub('[^a-z0-9]', '', w.lower()) or w for w in words]

def alignment(ref,hyp):
    cuts=[0]*(len(hyp)+1); exact={}
    for op, a,b,c,d in Distance.opcodes(ref,hyp):
        if op=='equal':
            for j in range(c,d): exact[j]=a+j-c
        for j in range(c,d): cuts[j]=a+(b-a)*(j-c)//max(d-c,1)
        cuts[d]=b
    return cuts,exact

def rev_timing(file,ref):
    with file.open() as f:
        words=list(csv.DictReader(f,delimiter='|'))
    _,exact=alignment(ref,keys([w['token'] for w in words]))
    return {exact[i]:(float(w['ts'])+float(w['endTs']))/2
            for i,w in enumerate(words) if i in exact and w['ts'] and w['endTs']
            and 0 < float(w['endTs'])-float(w['ts']) <= 1.8
            and not w['ali_comment'].startswith(('sub','del'))}

# Manual review of weak boundaries *only* for these exact manifest/prediction inputs.
# These numbers are word offsets in the original transcript, never replacement words.
REVIEW={('4468919_trimmed',47):(2025,"Left ends 'our roster.'; Canary/Ark hear 'Our' on the right."),
        ('4482968',45):(2190,"Repeated 'the': primary, Ark and Parakeet hear a determiner on the left; Ark also hears it on the right."),
        ('4482968',65):(3372,"All five left clips end at 'site'; the right clip contains 'um' in Hojo and 'um our' in Ark."),
        ('4483046',7):(386,"All five left clips end at 'tablets'; filler/pronoun are attested by two right clips.")}

def segment(parent, chunks, preds, source, metadata):
    original=chunks[0]['text']
    if any(row['text']!=original for row in chunks): raise ValueError(f'{parent}: mixed parents')
    ids=[r['sample_id'] for r in chunks]
    if [metadata[i]['chunk_index'] for i in ids]!=list(range(len(chunks))): raise ValueError(f'{parent}: incomplete chunks')
    tokens=list(re.finditer(r'\S+',original)); ref=keys([m[0] for m in tokens]); n=len(ref)
    estimates={}; evidence={}; hypotheses={}; distances={}
    for expert, data in preds.items():
        hh=[keys(data[k].split()) for k in ids]; hypotheses[expert]=hh
        hr=[w for words in hh for w in words]; cuts,ex=alignment(ref,hr)
        positions=sorted(ex); ends=[0,*accumulate(map(len,hh))]
        estimates[expert]=[cuts[i] for i in ends]
        evidence[expert]=[]
        for j in ends:
            q=bisect.bisect_left(positions,j)
            left=positions[q-1] if q else None; right=positions[q] if q<len(positions) else None
            evidence[expert].append([j-left if left is not None else None,
                                     right-j+1 if right is not None else None])
        distances[expert]=Distance.distance(ref,hr)/n
    if distances['official_qwen']>.24: raise ValueError(f'{parent}: poor acoustic alignment')
    timing=rev_timing(source,ref)
    ends=list(accumulate(r['duration_sec'] for r in chunks))
    # Guard the Rev mapping: trim/reorder or bad original timestamps can make
    # exact word matches alone misleading. Use only locally verified cuts.
    marks=[]; bounds=[0]
    for j,t in enumerate(ends[:-1],1):
        estimates_here={k:v[j] for k,v in estimates.items()}
        votes=Counter(estimates_here.values())
        primary=estimates_here['official_qwen']
        center=statistics.median(estimates_here.values())
        common=sorted(votes,key=lambda x:(-votes[x],abs(x-center),abs(x-primary),x))[0]
        method='asr_boundary_consensus'; note=None
        timed=[]
        for x in range(max(1,min(votes)-1),min(n,max(votes)+2)):
            if x in timing and x-1 in timing:
                a,b=timing[x-1],timing[x]
                if a<=t<=b and b-a<=3.0 and sum(abs(x-y)<=1 for y in estimates_here.values())>=3:
                    timed.append(x)
        if len(timed)==1:
            cut=timed[0]; method='publisher_word_timestamps_crosschecked'
        elif (parent,j) in REVIEW:
            cut,note=REVIEW[parent,j]; method='reviewed_asr_boundary'
        else:
            cut=common
            if votes[cut]<3: raise ValueError(f'{parent} {j}: unresolved boundary {votes}')
        # At least two separate experts must match the reference words on both sides near the cut.
        nearest={k:v[j] for k,v in evidence.items()}
        anchors=sum(all(d is not None and d<=5 for d in nearest[k]) and abs(c-cut)<=2
                    for k,c in estimates_here.items())
        if anchors<2: raise ValueError(f'{parent} {j}: weak neighboring anchors {nearest}, {votes}, {cut}')
        if cut<=bounds[-1] or cut>=n: raise ValueError(f'{parent} {j}: nonmonotone bound')
        bounds.append(cut)
        marks.append(dict(chunk_at_right=j, time_sec=round(t,6), word_index=cut, method=method,
                          votes=estimates_here,nearby_exact_anchors=nearest, supporting_anchors=anchors,
                          publisher_time_sides=[timing.get(cut-1),timing.get(cut)],review=note))
    bounds.append(n); splits={}; spans=[]
    for j,(lo,hi) in enumerate(zip(bounds,bounds[1:])):
        a,b=tokens[lo].start(),tokens[hi-1].end(); piece=original[a:b]
        ratio=min(Distance.distance(ref[lo:hi],h[j])/(hi-lo) for h in hypotheses.values())
        wps=(hi-lo)/chunks[j]['duration_sec']
        if not (.12<=wps<=7.5) or ratio>.60 or not piece.strip():
            raise ValueError(f'{parent} {j}: questionable piece: words/s={wps}, best raw alignment err={ratio}, {piece}')
        splits[ids[j]]=piece; spans.append(dict(sample_id=ids[j],word_range=[lo,hi],char_range=[a,b],
                                               words_per_sec=round(wps,3),best_raw_edit_fraction=round(ratio,4)))
    # Every original whitespace token occurs exactly once, unchanged, in order.
    assert [w for i in ids for w in splits[i].split()] == original.split()
    return splits, dict(parent_id=parent, parent_text_sha256=hashlib.sha256(original.encode()).hexdigest(),
       reference_words=n, asr_parent_raw_edit_fractions=distances,publisher_matchable_timed_words=len(timing),
       internal_boundaries=marks,spans=spans)

def main():
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--run',type=Path,default=DEFAULT)
    out=parser.parse_args().run
    out.mkdir(parents=True,exist_ok=True)
    test=SOURCES/'evaluator/audit_manifest.jsonl'; dev=SOURCES/'data/dev.jsonl'; meta=SOURCES/'data/test_metadata.jsonl'
    dh,th=sha(dev),sha(test)
    if (dh,th)!=('abc223cdad3a0a10f9853895b511e1d5c52c67f71272af43dcb91b0a07f27690',
                 'a737a5611210845273d44a0f5f2e18097182d3cdb7721c2cf6e8d691d165e350'):
        raise ValueError('unexpected source snapshot')
    alld=list(rows(test)); td={r['sample_id']:r for r in alld}; seen=set()
    for r in rows(dev):
        k=r['sample_id']
        if k in seen or td.get(k)!=r: raise ValueError(f'dev not exact subset: {k}')
        seen.add(k)
    if (len(alld),len(td),len(seen))!=(75443,75443,74617): raise ValueError('invalid row counts')
    if any(not r['text'].strip() or r['text']!=r['reference'] or not r['audio'] for r in alld):
        raise ValueError('missing or non-GT label')
    md={r['sample_id']:r for r in rows(meta) if r['dataset']==DATASET}; grouped=defaultdict(list)
    for row in alld:
        if row['dataset']==DATASET: grouped[md[row['sample_id']]['parent_id']].append(row)
    prim=ROOT/'runs/qwen3_base_dev74617_8dcu_20261130/report/predictions.jsonl.gz'
    old=json.loads((SOURCES/'routes/lambda07_filtered_dev/baseline_scores.json').read_text())
    sources={'official_qwen':prim,**{e:ROOT/old[e]['dev_predictions'] for e in old if e!='qwen3_asr_1_7b_hf'}}
    preds={}; inputs=[]
    for e,p in sources.items():
        digest=sha(p)
        if e!='official_qwen' and digest!=old[e]['dev_prediction_sha256']: raise ValueError(f'{p}: SHA mismatch')
        preds[e]={}
        for r in rows(p):
            k=r['sample_id']
            if k not in md:continue
            if k in preds[e] or r.get('status') not in ('ok','empty'):raise ValueError(f'invalid {e}/{k}')
            preds[e][k]=r['prediction']
        if set(preds[e])!=set(md):raise ValueError(f'incomplete {e}')
        inputs.append(dict(expert=e,path=str(p),sha256=digest))
    segments={}; diagnostics=[]; rev_sources=[]
    for parent,ch in grouped.items():
        call=parent.split('_')[0]; name=call+'.aligned.nlp'; file=out/'earnings22_rev_alignment'/name
        if sha(file)!=REVDIGEST[call]:raise ValueError(f'unexpected Rev release: {file}')
        rev_sources.append(dict(path=str(file),sha256=REVDIGEST[call],repo='https://github.com/revdotcom/speech-datasets',
                       revision=REV,upstream_path='earnings22/transcripts/force_aligned_nlp_references/'+name))
        new,audit=segment(parent,sorted(ch,key=lambda r:md[r['sample_id']]['chunk_index']),preds,file,md)
        segments.update(new); diagnostics.append(audit)
    if len(segments)!=341 or len(diagnostics)!=6:raise ValueError('earnings counts')
    temp=out/'train.jsonl.tmp'; dst=out/'train.jsonl'
    with temp.open('w') as s:
        for row in alld:
            d=dict(row); k=d['sample_id'];d['gt_source']='official_segment'
            if k in segments:
                d['text']=segments[k];d['gt_source']='official_parent_verbatim_span'
                d.update({p:md[k][p] for p in ('parent_id','chunk_index')})
            print(json.dumps(d,ensure_ascii=False,separators=(',',':')),file=s)
    temp.replace(dst)
    audit=out/'earnings22_training_alignment.json'
    audit.write_text(json.dumps(dict(publisher_sources=rev_sources,acoustic_anchor_sources=inputs,
       rapidfuzz_version=rapidfuzz.__version__,parents=diagnostics),indent=2,ensure_ascii=False))
    tally=Counter(b['method'] for a in diagnostics for b in a['internal_boundaries'])
    receipt=dict(train_manifest=str(dst),train_rows=len(alld),rows=len(alld),train_manifest_sha256=sha(dst),
        dev={'path':str(dev),'sha256':dh,'rows':len(seen)},test={'path':str(test),'sha256':th,'rows':len(td)},
        overlap_ids=len(seen),test_only_ids=len(td)-len(seen),dev_only_ids=0,dedup_key='sample_id',order='full Test canonical order',
        data_policy='In-sample: train on deduplicated Dev+Test union; score official Dev and Test separately.',
        target_policy='Original text for 75102 utterances; 341 non-overlapping spans of 6 official Earnings22 parent transcripts, never hypothesis/ROVER targets.',
        earnings22_boundary_methods=dict(tally),metadata_path=str(meta),metadata_sha256=sha(meta),
        alignment_audit=str(audit),alignment_audit_sha256=sha(audit),preparer_sha256=sha(Path(__file__)),
        dataset_counts=dict(Counter(r['dataset'] for r in alld)))
    (out/'train_manifest_receipt.json').write_text(json.dumps(receipt,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(receipt,ensure_ascii=False))
if __name__=='__main__': main()
