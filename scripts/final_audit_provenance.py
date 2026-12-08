"""Verify distributed source snapshots, including archives without .git."""
from pathlib import Path
import json,subprocess,hashlib
ROOT=Path(__file__).resolve().parents[1]

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()

def verify_references(root=ROOT):
    root=Path(root);spec=json.loads((root/'resources/reference_provenance.json').read_text())
    records={}
    for name,item in spec.items():
        folder=root/'references'/name
        for relative,expected in item['files'].items():
            path=folder/relative
            if not path.is_file() or digest(path)!=expected:
                raise RuntimeError(f'Source hash mismatch/missing: references/{name}/{relative}')
        mode='recorded pinned commit; distributed snapshot hashes verified (.git absent)'
        if (folder/'.git').exists():
            actual=subprocess.check_output(['git','-C',str(folder),'rev-parse','HEAD'],text=True).strip()
            if actual!=item['commit']:raise RuntimeError('Unexpected git commit: '+name)
            mode='git HEAD and distributed source hashes verified'
        records[name]={'commit':item['commit'],'url':item['url'],'files_verified':len(item['files']),'verification':mode}
    return records

if __name__=='__main__':print(json.dumps(verify_references(),indent=2))
