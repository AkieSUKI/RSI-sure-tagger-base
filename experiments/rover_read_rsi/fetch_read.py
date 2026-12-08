"""Download the exact CosyVoice2 files, verify their SHA-256 and prepare the batch tokenizer."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import sys
import urllib.request

HERE = Path(__file__).resolve().parent
DEFAULT_ROOT = HERE.parents[1]/'runs/rover_read_rsi_20261202/read_assets'
SOURCE = 'https://www.modelscope.cn/models/iic/CosyVoice2-0.5B/resolve'


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets', type=Path, default=DEFAULT_ROOT)
    p.add_argument('--convert', action='store_true',
                   help='cache equivalent native tokenizer weights (requires s3tokenizer)')
    a = p.parse_args()
    manifest_file = HERE/'read_asset_versions.json'
    manifest = json.loads(manifest_file.read_text())
    a.assets.mkdir(parents=True,exist_ok=True)
    def fetch(meta):
        dest = a.assets / meta['Path']
        if dest.is_file() and sha256(dest) == meta['Sha256']:
            return
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix+f'.{os.getpid()}.part')
        url = f"{SOURCE}/{meta['Revision']}/{meta['Path']}"
        with urllib.request.urlopen(url,timeout=150) as stream,tmp.open('wb') as out:
            for chunk in iter(lambda:stream.read(4*1024*1024),b''):
                out.write(chunk)
        if tmp.stat().st_size != meta['Size'] or sha256(tmp) != meta['Sha256']:
            raise ValueError(f'Invalid download {url}')
        os.replace(tmp,dest)
    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(fetch,manifest))
    receipt = a.assets/'asset_versions.json'
    if not receipt.exists() or json.loads(receipt.read_text())!=manifest:
        receipt.write_text(manifest_file.read_text())
    if a.convert:
        sys.path.insert(0,str(a.assets/'python'))
        from s3tokenizer.utils import onnx2torch
        target = a.assets/'speech_tokenizer_v2.pt'
        tmp = target.with_suffix(f'.pt.{os.getpid()}.tmp')
        onnx2torch(str(a.assets/'speech_tokenizer_v2.onnx'), str(tmp), False)
        os.replace(tmp,target)


if __name__=='__main__':
    main()
