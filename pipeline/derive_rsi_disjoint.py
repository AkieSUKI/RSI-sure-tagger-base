#!/usr/bin/env python3
"""Preserve a frozen audit and remove related Libri chapters from other pools."""
import argparse
import collections
import hashlib
import json
import os
import re
import shutil
from pathlib import Path


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--source',type=Path,default=Path('runs/rsi5_v1/data'))
    ap.add_argument('--output',type=Path,default=Path('runs/rsi5_v2/data'))
    a=ap.parse_args();a.output.mkdir(parents=True,exist_ok=True)
    pools={s:[json.loads(l) for l in (a.source/(s+'.jsonl')).open()] for s in ['train','calibration','audit']}
    for rs in pools.values():
        for row in rs:
            if 'libri' in str(row['dataset']).lower():
                m=re.search(r'(\d+)-(\d+)-(\d+)$',row['source']['sample_id'])
                if not m:raise ValueError('Unparsed Libri utterance ID')
                row['group']='librispeech|chapter|'+m[1]+'-'+m[2]
    audit=pools['audit'];audit_groups={r['group'] for r in audit}
    calibration=[r for r in pools['calibration'] if r['group'] not in audit_groups]
    held=audit_groups|{r['group'] for r in calibration}
    train=[r for r in pools['train'] if r['group'] not in held]
    selected={'train':train,'calibration':calibration,'audit':audit}
    overlaps={}
    for x,y in [('train','calibration'),('train','audit'),('calibration','audit')]:
        overlaps[x+'__'+y]={key:len({r[key] for r in selected[x]}&{r[key] for r in selected[y]}) for key in ['sample_id','group','verified_pcm16_sha256']}
        if any(overlaps[x+'__'+y].values()):raise ValueError('Cross-split overlap')
    hashes={}
    for split,rows in selected.items():
        text=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows)
        path=a.output/(split+'.jsonl')
        if path.exists() and path.read_text()!=text:raise ValueError('Existing frozen manifest differs: '+str(path))
        if not path.exists():path.write_text(text)
        hashes[split]=hashlib.sha256(text.encode()).hexdigest()
    if not (a.output/'audio').exists():os.symlink(os.path.relpath(a.source/'audio',a.output),a.output/'audio')
    for name in ['audit_librispeech_gt.jsonl','librispeech_gt_provenance.json']:
        source=a.source/name;dest=a.output/name
        if not source.exists():continue
        if name.endswith('.jsonl'):
            refs=[json.loads(l) for l in source.open()];byid={r['sample_id']:r for r in audit}
            for row in refs:row['group']=byid[row['sample_id']]['group']
            value=''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in refs)
            if dest.exists() and dest.read_text()!=value:raise ValueError('Existing reference differs')
            if not dest.exists():dest.write_text(value)
        elif not dest.exists():shutil.copy2(source,dest)
    report={'counts':{s:len(rs) for s,rs in selected.items()},
        'coverage':{s:dict(collections.Counter(r['cluster'] for r in rs)) for s,rs in selected.items()},
        'overlap':overlaps,'manifest_sha256':hashes,
        'source_sha256':{s:hashlib.sha256((a.source/(s+'.jsonl')).read_bytes()).hexdigest() for s in pools},
        'removed':{s:[r['sample_id'] for r in pools[s] if r['sample_id'] not in {x['sample_id'] for x in selected[s]}] for s in pools},
        'selection':'Audit fixed, then remove audit-related calibration chapters, then remove all held-out-related training chapters; no reference text used'}
    (a.output/'derivation_provenance.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='removed'},indent=2))


if __name__=='__main__':main()
