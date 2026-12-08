"""Download the pinned original archive with resume and published checksum.

No analysis or extraction is claimed by this utility. Network transfer is
optional when the verified archive is already available locally.
"""
from pathlib import Path
import argparse,hashlib,json,urllib.request
ROOT=Path(__file__).resolve().parents[1]
info=next(r for r in json.loads((ROOT/'resources/dataset_manifest.json').read_text())['files'] if r['name']=='spikeAndBehavioralData.zip')
parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--verify-only',action='store_true');args=parser.parse_args()
target=ROOT/'data/original'/info['name'];target.parent.mkdir(parents=True,exist_ok=True)
def md5(path):
    h=hashlib.md5()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
expected='e7b684888dfdc350e5b6a4baf04221e0'
if target.exists():
    if target.stat().st_size!=8862131563 or md5(target)!=expected:raise RuntimeError('Existing archive failed verification; preserved. Replace it deliberately after investigation.')
    print('Existing pinned archive MD5 verified.');raise SystemExit(0)
if args.verify_only:raise FileNotFoundError('Pinned original archive is missing; verification did not download or fabricate it.')
partial=target.with_suffix('.zip.part');offset=partial.stat().st_size if partial.exists() else 0
if offset>info['size']:raise RuntimeError('Partial archive exceeds expected size; preserved.')
req=urllib.request.Request(info['download_url'],headers={'Range':f'bytes={offset}-'} if offset else {})
with urllib.request.urlopen(req,timeout=90) as response:
    if offset and response.status==206:
        if not response.headers.get('Content-Range','').startswith(f'bytes {offset}-'):raise RuntimeError('Unexpected server resume range')
        mode='ab'
    elif response.status==200:mode='wb';offset=0
    else:raise RuntimeError('Unexpected download status '+str(response.status))
    with partial.open(mode) as f:
        reported=offset
        for b in iter(lambda:response.read(8*1024*1024),b''):
            f.write(b);offset+=len(b)
            if offset-reported>=128*1024*1024:print(f'{offset:,}/{info["size"]:,} bytes',flush=True);reported=offset
if partial.stat().st_size!=info['size'] or md5(partial)!=expected:raise RuntimeError('Incomplete/corrupt download; partial file preserved.')
partial.rename(target);print('Pinned archive downloaded and MD5 verified.')
