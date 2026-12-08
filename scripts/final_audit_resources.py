"""Retrieve public primary supporting assets and record successes and failures."""
from pathlib import Path
import concurrent.futures
import hashlib
import json
import urllib.request
import zipfile
import io

ROOT=Path(__file__).resolve().parents[1]
DEST=ROOT/'resources'/'final_audit'
DEST.mkdir(parents=True,exist_ok=True)
LOG=ROOT/'logs'/'final_audit';LOG.mkdir(parents=True,exist_ok=True)
urls={
 'supplementaryFiles.zip':'https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6913580/supplementaryFiles',
 'supplement1.docx':'https://static-content.springer-cdn.com/esm/art%3A10.1038%2Fs41586-019-1787-x/MediaObjects/41586_2019_1787_MOESM1_ESM.docx',
 'supplement1.pdf':'https://static-content.springer-cdn.com/esm/art%3A10.1038%2Fs41586-019-1787-x/MediaObjects/41586_2019_1787_MOESM1_ESM.pdf',
 'myGaussWin.m':'https://raw.githubusercontent.com/cortex-lab/spikes/fcea2b20e736b533e5baf612752b66121a691128/analysis/helpers/myGaussWin.m'}
def get(item):
    name,url=item
    try:
        req=urllib.request.Request(url,headers={'User-Agent':'Scientific reproduction audit; public research resources'})
        with urllib.request.urlopen(req,timeout=30) as f:data=f.read()
        good=data.startswith(b'PK') if name.endswith(('.zip','.docx')) else data.startswith(b'%PDF') if name.endswith('.pdf') else b'function gw' in data
        if not good:raise ValueError(f'Unexpected file signature: {data[:40]!r}')
        (DEST/name).write_bytes(data)
        if name.endswith('.zip'):
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                for member in z.infolist():
                    # Preserve only leaf files; do not trust archive paths.
                    if not member.is_dir():(DEST/Path(member.filename).name).write_bytes(z.read(member))
        return {'name':name,'url':url,'status':'downloaded','bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
    except Exception as e:return {'name':name,'url':url,'status':'unavailable','error':str(e)}
with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:result=list(pool.map(get,urls.items()))
(LOG/'resource_access.json').write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
