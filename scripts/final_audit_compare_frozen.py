"""Regression comparison only: never substitute expected values for new outputs."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
from PIL import Image,ImageChops
from pypdf import PdfReader
ROOT=Path(__file__).resolve().parents[1]
manifest=json.loads((ROOT/'reference_results/frozen_scientific_manifest.json').read_text())
records=[];failures=[]
for name,item in manifest.items():
    actual=ROOT/name;expected=ROOT/'reference_results/frozen'/name
    result={'file':name,'byte_identical':False,'max_abs_numerical_error':0.}
    try:
        if not actual.is_file() or not expected.is_file():raise FileNotFoundError(name)
        assert hashlib.sha256(expected.read_bytes()).hexdigest()==item['sha256'],'Frozen comparison asset changed'
        result['byte_identical']=hashlib.sha256(actual.read_bytes()).hexdigest()==item['sha256']
        if not result['byte_identical']:
            if actual.suffix=='.csv':
                a=pd.read_csv(actual);b=pd.read_csv(expected)
                pd.testing.assert_frame_equal(a,b,check_exact=False,atol=1e-10,rtol=1e-10)
                numeric=[c for c in a.columns if pd.api.types.is_numeric_dtype(a[c]) and a[c].dtype!=bool]
                errors=[np.nanmax(np.abs(a[c].to_numpy(dtype=float)-b[c].to_numpy(dtype=float))) for c in numeric if a[c].notna().any()]
                result['max_abs_numerical_error']=float(max(errors,default=0))
            elif actual.suffix=='.npz':
                with np.load(actual,allow_pickle=False) as a,np.load(expected,allow_pickle=False) as b:
                    assert set(a.files)==set(b.files)
                    for k in a.files:
                        if np.issubdtype(a[k].dtype,np.number):
                            np.testing.assert_allclose(a[k],b[k],atol=1e-10,rtol=1e-10,equal_nan=True)
                            if np.any(np.isfinite(a[k])):result['max_abs_numerical_error']=max(result['max_abs_numerical_error'],float(np.nanmax(abs(a[k]-b[k]))))
                        else:np.testing.assert_array_equal(a[k],b[k])
            elif actual.suffix=='.png':
                assert ImageChops.difference(Image.open(actual).convert('RGB'),Image.open(expected).convert('RGB')).getbbox() is None,'Figure pixels changed'
            elif actual.suffix=='.pdf':
                a=PdfReader(actual);b=PdfReader(expected);assert len(a.pages)==len(b.pages)
                assert all(x.get_contents().get_data()==y.get_contents().get_data() for x,y in zip(a.pages,b.pages)),'Figure PDF content streams changed'
                result['difference']='PDF metadata/serialization only; page drawing commands identical'
            else:raise AssertionError('Changed unsupported frozen asset: '+name)
        result['status']='passed'
    except Exception as exc:
        result['status']='failed';result['error']=str(exc);failures.append(name)
    records.append(result)
frozen=json.loads((ROOT/'reference_results/final_panel_manifest.json').read_text())
current=json.loads((ROOT/'logs/final_audit/final_panel_manifest.json').read_text())
identity=lambda d:[(r['panel'],r['session'],int(r['cluster_id']),int(r['original_id'])) for r in d['final_examples']]
if identity(frozen)!=identity(current):failures.append('selected neuron identities')
out={'status':'failed' if failures else 'passed','files_compared':len(records),'byte_identical':sum(r['byte_identical'] for r in records),
     'numerical_tolerance':{'atol':1e-10,'rtol':1e-10},'max_abs_numerical_error':max(r['max_abs_numerical_error'] for r in records),
     'neuron_identities_unchanged':identity(frozen)==identity(current),'failures':failures,'records':records,
     'scope':'Comparison against immutable v2 outputs. Expected data are used only for regression checks, never for fitting/matching or replacing failed outputs.'}
(ROOT/'logs/final_audit/frozen_results_comparison.json').write_text(json.dumps(out,indent=2))
print(json.dumps({k:v for k,v in out.items() if k!='records'},indent=2))
if failures:raise SystemExit(3)
