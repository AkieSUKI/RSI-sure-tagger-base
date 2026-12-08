"""Verified, compact audio embedding sidecars; IDs always follow input order."""
from __future__ import annotations
import functools,gzip,json
from pathlib import Path
from rsi_data import digest

@functools.lru_cache(maxsize=8)
def load_catalog(name):
    path=Path(name).resolve();value=json.loads(path.read_text())
    if value.get('format')!='rsi_audio_embeddings_v1' or value.get('status')!='complete':
        raise ValueError('incomplete/unrecognized audio embedding catalog')
    if value.get('dtype')!='<f2' or int(value.get('dimension',0))<=0:
        raise ValueError('invalid embedding storage contract')
    expected=0
    for part in value['parts']:
        if part['start']!=expected or part['rows']<=0:raise ValueError('embedding parts are not contiguous')
        expected+=part['rows']
    if expected!=value['rows']:raise ValueError('embedding part coverage mismatch')
    return path,value

@functools.lru_cache(maxsize=4)
def load_part(catalog_name,part_index):
    import numpy as np
    path,catalog=load_catalog(catalog_name);part=catalog['parts'][part_index]
    files={key:(path.parent/part[key]).resolve() for key in ('vectors','ids')}
    for key,file in files.items():
        if digest(file)!=part[key+'_sha256']:raise ValueError(f'embedding {key} checksum changed: {file}')
    dimension=catalog['dimension']
    if files['vectors'].stat().st_size!=part['rows']*dimension*2:raise ValueError('embedding vector size mismatch')
    values=np.memmap(files['vectors'],mode='r',dtype='<f2',shape=(part['rows'],dimension))
    with gzip.open(files['ids'],'rt') as f:ids=[json.loads(line) for line in f if line.strip()]
    if len(ids)!=part['rows'] or len(set(ids))!=len(ids):raise ValueError('embedding ID count/uniqueness mismatch')
    if not np.isfinite(values).all():raise ValueError('nonfinite embedding vectors')
    return values,ids

def iter_embedding_rows(path):
    path,catalog=load_catalog(str(Path(path).resolve()))
    for i,part in enumerate(catalog['parts']):
        _,ids=load_part(str(path),i)
        for offset,sid in enumerate(ids):
            yield {'sample_id':sid,'embedding_ref':{'catalog':str(path),'part':i,'offset':offset}}

def vector_for(row):
    import numpy as np
    if 'embedding_ref' in row:
        ref=row['embedding_ref'];values,ids=load_part(str(Path(ref['catalog']).resolve()),int(ref['part']))
        index=int(ref['offset'])
        if not 0<=index<len(ids) or ids[index]!=str(row.get('sample_id')):
            raise ValueError('embedding reference/sample ID mismatch')
        return np.asarray(values[index],dtype=np.float32)
    return np.asarray(row.get('embedding',row.get('audio_embedding')),dtype=np.float32)
