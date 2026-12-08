#!/usr/bin/env python3
"""Reuse current-model hypotheses only when a failed WER gate forces rollback.

No acceptance decision is changed. A candidate with worse calibration WER
cannot pass the runner's AND gate, regardless of audit or loss. Therefore its
successor must use the exact same accepted checkpoint as its input model.
"""
import argparse
import hashlib
import json
import time
from pathlib import Path
from rsi_fusion import score_rows


def read(path):return [json.loads(l) for l in path.open() if l.strip()]
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--run',type=Path,required=True)
    args=ap.parse_args();run=args.run
    while not (run/'contract.json').exists():time.sleep(2)
    contract=json.loads((run/'contract.json').read_text())
    if contract['acceptance']!='calibration corpus proxy WER <= accepted WER AND calibration token loss <= accepted loss * 1.02; audit never selects':
        raise ValueError('Unknown acceptance rule; cannot prove rollback')
    for split in ['train','calibration']:
        if digest(run/'data'/(split+'.jsonl'))!=contract['data_sha256'][split]:raise ValueError('Frozen data changed')
    train=read(run/'data/train.jsonl');cal=read(run/'data/calibration.jsonl')
    for attempt in range(1,contract['rounds']):
        rd=run/f'round_{attempt:02d}';next_dir=run/f'round_{attempt+1:02d}'
        while not (rd/'calibration_predictions.jsonl').exists():
            if (run/'results.json').exists():return
            time.sleep(2)
        before=json.loads((run/'round_00_base/metrics.json').read_text()) if attempt==1 else None
        if attempt==1:
            accepted_wer=before['calibration']['corpus_wer']
            accepted_state=run/'round_00_base/state.pt'
        else:
            previous=json.loads((run/f'round_{attempt-1:02d}'/'summary.json').read_text())
            accepted_state=Path(previous['accepted_state'])
            if not accepted_state.exists():accepted_state=run/accepted_state.parent.name/'state.pt'
            accepted_metrics=json.loads((accepted_state.parent/('metrics.json' if accepted_state.parent.name=='round_00_base' else 'summary.json')).read_text())
            if 'metrics' in accepted_metrics:accepted_metrics=accepted_metrics['metrics']
            accepted_wer=accepted_metrics['calibration']['corpus_wer']
        pred=read(rd/'calibration_predictions.jsonl')
        if [r['sample_id'] for r in pred]!=[r['sample_id'] for r in cal]:raise ValueError('Calibration identity mismatch')
        score=score_rows([r['rover_proxy'] for r in cal],[r['prediction'] for r in pred])
        if score['wer']<=accepted_wer+1e-10:
            while not (rd/'summary.json').exists():time.sleep(2)
            summary=json.loads((rd/'summary.json').read_text())
            if summary['accepted']:continue
            reason='Completed summary records rollback'
        else:reason='Candidate calibration WER exceeds accepted WER, so the fixed AND acceptance gate necessarily rejects it'
        source=rd/'current_train_predictions.jsonl'
        hypotheses=read(source)
        if [r['sample_id'] for r in hypotheses]!=[r['sample_id'] for r in train]:raise ValueError('Training identity mismatch')
        next_dir.mkdir(exist_ok=True);dest=next_dir/'current_train_predictions.jsonl'
        if not dest.exists():
            temp=dest.with_suffix('.unchanged.tmp');temp.write_bytes(source.read_bytes());temp.replace(dest)
            proof={'status':'exact_accepted_checkpoint_reuse','source_attempt':attempt,'target_attempt':attempt+1,
                'accepted_state':str(accepted_state),'accepted_state_sha256':digest(accepted_state),
                'data_sha256':contract['data_sha256']['train'],'hypotheses_sha256':digest(source),
                'candidate_calibration_wer':score['wer'],'accepted_calibration_wer':accepted_wer,'proof':reason,
                'effect':'No change to labels or scoring; deterministic hypotheses of the unchanged accepted model are reused'}
            (next_dir/'prediction_cache.json').write_text(json.dumps(proof,indent=2)+'\n')
            print(json.dumps(proof),flush=True)


if __name__=='__main__':main()
