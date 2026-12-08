"""Apply hash-bound sparse metadata while preserving frozen source manifests."""
from pathlib import Path
import json
from rsi_data import digest,iter_rows,groups
FIELDS=('group','groups','recording_id','session_id','speaker_id','parent_id','source_id')
def load_train_metadata(path,candidate_sha256):
    if path is None:return {}
    path=Path(path);report=json.loads(path.with_suffix(path.suffix+'.report.json').read_text())
    if report.get('candidate_manifest_sha256')!=candidate_sha256 or report.get('output_sha256')!=digest(path):
        raise ValueError('train metadata binding/hash mismatch')
    rows={}
    for row in iter_rows(path):
        sid=str(row.get('sample_id') or '')
        if not sid or sid in rows or not groups(row):raise ValueError('invalid/duplicate train metadata ID or group')
        rows[sid]={k:row[k] for k in FIELDS if k in row}
    if len(rows)!=report['sidecar_rows']:raise ValueError('train metadata count mismatch')
    return rows

def enrich_train(row,metadata):
    extra=metadata.get(str(row.get('sample_id')))
    if extra is None:return row
    if groups(row) and groups(row)!=groups(extra):raise ValueError('train metadata would overwrite an existing group')
    return dict(row,**extra)
