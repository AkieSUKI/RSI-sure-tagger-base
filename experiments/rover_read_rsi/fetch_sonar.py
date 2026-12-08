"""Fetch the three immutable SONAR assets and verify each published SHA256."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import urllib.request
import time

ASSETS = {
    'sonar_text_encoder.pt':(3064513202,'b46ffc66abd0519ce6693797eaf8b15da9011159eae18d99900c273a54208bf7'),
    'fairseq2_native/sonar_speech_encoder_eng.pt':(2632905845,'d3b2e96463fa3bce0bf4e957f9aac0c882e1b4dd7a6d2f8c8b9cc1f157af3e66'),
    'sentencepiece.source.256000.model':(4852054,'14bb8dfb35c0ffdea7bc01e56cea38b9e3d5efcdcb9c251d6b40538e1aab555a')}
REVISION='a9d142dcee9ef8b54635e859c4f843478c5d28bd'
BASE=f'https://modelscope.cn/models/facebook/SONAR/resolve/{REVISION}/'


def fetch(name, dest):
    size, digest=ASSETS[name]
    path=dest/Path(name).name
    if path.exists():
        with path.open('rb') as f:
            h=hashlib.sha256()
            for data in iter(lambda:f.read(8<<20),b''):h.update(data)
            if h.hexdigest()==digest:return
        raise ValueError(f'Invalid existing SONAR asset: {path}')
    step=16<<20
    parts=dest/(path.name+'.parts')
    parts.mkdir(parents=True,exist_ok=True)
    def piece(i):
        first=i*step; last=min(size,first+step)-1; out=parts/str(i)
        if out.exists() and out.stat().st_size==last-first+1:return out
        for retry in range(6):
            try:
                req=urllib.request.Request(BASE+name+f'?range={first}-{last}',headers={'Range':f'bytes={first}-{last}'})
                with urllib.request.urlopen(req,timeout=90) as r:
                    if r.status!=206 or r.headers.get('content-range')!=f'bytes {first}-{last}/{size}':
                        raise ValueError(f'{r.status} {r.headers.get("content-range")}')
                    data=r.read()
                if len(data)!=last-first+1:raise ValueError('short part')
                tmp=out.with_suffix('.tmp');tmp.write_bytes(data);tmp.replace(out)
                return out
            except Exception:
                if retry==5:raise
                time.sleep(2+2*retry)
    tmp=path.with_suffix(path.suffix+'.tmp')
    h=hashlib.sha256()
    with ThreadPoolExecutor(max_workers=5) as pool,tmp.open('wb') as f:
        for chunk in pool.map(piece, range((size+step-1)//step)):
            data=chunk.read_bytes();f.write(data);h.update(data)
    if h.hexdigest()!=digest:raise ValueError(f'bad model SHA256: {name}')
    tmp.replace(path)
    for p in parts.iterdir():p.unlink()
    parts.rmdir()
    print(f'Verified {path}',flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path); a=p.parse_args()
    with ThreadPoolExecutor(max_workers=3) as pool:
        list(pool.map(lambda n:fetch(n,a.output),ASSETS))
