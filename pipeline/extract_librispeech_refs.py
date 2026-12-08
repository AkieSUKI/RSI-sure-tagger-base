#!/usr/bin/env python3
"""Match complete held-out Libri utterances to published source transcriptions."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--manifest',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--metadata',type=Path,default=Path('/hpc_stor08/ds/aispeech/g001/store001/ds_pool/aispeech_phy_en_librispeech_train_other_500/sample_files/v1.0.0/sample.jsonl'))
    a=ap.parse_args();rows=[json.loads(l) for l in a.manifest.open()]
    wanted={r['source']['sample_id']:r for r in rows if 'librispeech' in str(r['dataset']).lower()};found=[]
    for line in a.metadata.open():
        source=json.loads(line)
        if source['sample_id'] not in wanted:continue
        row=wanted[source['sample_id']];s=row['source'];annotations=source.get('annotation') or []
        if s['segmentation']['boundaries']!='original_file' or float(s['start_seconds'])!=0:raise ValueError('Reference covers a different segment')
        if abs(source['attribute']['duration']/1000-row['duration_sec'])>.025:raise ValueError('Reference duration differs')
        if len(annotations)!=1:raise ValueError('Ambiguous annotation')
        text=annotations[0]['transcription']['text']
        if not isinstance(text,list) or len(text)!=1:raise ValueError('Ambiguous transcription')
        found.append({'sample_id':row['sample_id'],'cluster':row['cluster'],'group':row['group'],
            'duration_sec':row['duration_sec'],'audio':row['audio'],'verified_pcm16_sha256':row['verified_pcm16_sha256'],
            'reference':text[0],'original_sample_id':source['sample_id'],
            'reference_type':'LibriSpeech published transcription in source dataset metadata','provenance':str(a.metadata)})
    if len(found)!=len(wanted):raise ValueError('Missing or duplicate references')
    a.output.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in found))
    report={'samples':len(found),'metadata_file':str(a.metadata),'metadata_sha256':hashlib.sha256(a.metadata.read_bytes()).hexdigest(),
        'manifest_sha256':hashlib.sha256(a.manifest.read_bytes()).hexdigest(),'exact_original_utterances':True,
        'usage':'Evaluation only after calibration selects the final model; no training, reliability or checkpoint selection'}
    a.output.with_name(a.output.stem+'_provenance.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report))


if __name__=='__main__':main()
