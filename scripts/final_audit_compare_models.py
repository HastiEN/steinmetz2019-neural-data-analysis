"""Optional audit: compare two fully computed native-bank directories.

Old intermediate banks are NOT a fitting dependency or bundled expectation.
Supply both directories explicitly; the primary release regression check is
final_audit_compare_frozen.py, which uses the included frozen output assets.
"""
from pathlib import Path
import argparse,json
import numpy as np
from scipy import io

def compare(reference,candidate):
    reference=Path(reference);candidate=Path(candidate)
    names={'rrr_full.mat':['full_cv','full_score','full_rank','predictable','folds','uids','cluster_ids','original_ids'],
           'rrr_kernels_full.mat':['K','Wfull','intercepts','baseline','cluster_ids','original_ids']}
    for group in ['Choice','Action','ContraVision','IpsiVision']:
        names[f'rrr_nested_{group}.mat']=['nested_cv','nested_score','nested_rank','selective','Wtest','folds','uids','cluster_ids','original_ids']
        names[f'rrr_residual_{group}.mat']=['R','Wno','cluster_ids','original_ids']
    folders=sorted(p.parent for p in candidate.glob('*/kernel_bank.mat'))
    if len(folders)!=39:raise RuntimeError('Comparison requires 39 complete native session banks; missing large intermediates are not silently skipped.')
    records=[];maximum=0.
    for folder in folders:
        for filename,keys in names.items():
            a=io.loadmat(folder/filename,variable_names=keys)
            b=io.loadmat(reference/folder.name/filename,variable_names=keys)
            error=0.
            for key in keys:
                assert a[key].shape==b[key].shape
                np.testing.assert_allclose(a[key],b[key],atol=1e-10,rtol=1e-10,equal_nan=True)
                if a[key].size:error=max(error,float(np.nanmax(abs(a[key].astype(float)-b[key].astype(float)))))
            maximum=max(maximum,error);records.append({'session':folder.name,'file':filename,'variables':keys,'max_abs_error':error})
    return {'status':'passed','sessions':39,'native_output_files_compared':len(records),'max_abs_numerical_error':maximum,
            'tolerance':{'atol':1e-10,'rtol':1e-10},'records':records,
            'scope':'Actual new full/exclusion/nested/kernel outputs compared with explicitly supplied reference banks. MAT timestamp headers excluded.'}

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reference-bank-dir',required=True,type=Path)
    parser.add_argument('--candidate-bank-dir',required=True,type=Path)
    parser.add_argument('--report',required=True,type=Path)
    args=parser.parse_args()
    try:result=compare(args.reference_bank_dir,args.candidate_bank_dir)
    except Exception as exc:
        result={'status':'failed','error':str(exc)}
        args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2),encoding='utf-8')
        raise
    args.report.parent.mkdir(parents=True,exist_ok=True);args.report.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k!='records'},indent=2))
