"""Export compact fitted parameters for every selected/requested example.

Large raw response/design/residual matrices remain in the local project.
These are copies of fitted parameters, not refits or synthetic data.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy import io

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'data'/'processed'/'final_audit'
DEST=ROOT/'deliverables'/'final_scientific_audit'/'model_parameters'
DEST.mkdir(exist_ok=True,parents=True)
table=pd.read_csv(ROOT/'figures'/'final_audit'/'heldout_model_validation.csv')
shared=io.loadmat(BASE/'rrr_bases.mat',variable_names=['Bfull'])
for filename in ['rrr_exclusion_bases.mat','rrr_residual_bases.mat']:
    shared.update({k:v for k,v in io.loadmat(BASE/filename).items() if not k.startswith('__')})
io.savemat(DEST/'shared_bases.mat',{k:v for k,v in shared.items() if not k.startswith('__')},do_compression=True)
rows=[]
for row in table.itertuples():
    folder=BASE/row.session;cid=int(row.cluster_id)
    f=io.loadmat(folder/'rrr_full.mat')
    fi=int(np.flatnonzero(f['cluster_ids'].ravel()==cid)[0])
    out={'cluster_id':cid,'original_id':int(row.original_id),'session':row.session,
         'full_score':f['full_score'].ravel()[fi],'full_rank':f['full_rank'].ravel()[fi]}
    kernels=io.loadmat(folder/'rrr_kernels_full.mat')
    match=np.flatnonzero(kernels['cluster_ids'].ravel()==cid)
    if len(match):
        ix=int(match[0])
        for key in ['K','Wfull']:out[key]=kernels[key][:,ix]
        for key in ['intercepts','baseline']:out[key]=kernels[key].ravel()[ix]
        for name in ['Choice','Action','ContraVision','IpsiVision']:
            nested=io.loadmat(folder/f'rrr_nested_{name}.mat')
            residual=io.loadmat(folder/f'rrr_residual_{name}.mat',variable_names=['Wno','cluster_ids'])
            ni=int(np.flatnonzero(nested['cluster_ids'].ravel()==cid)[0])
            ri=int(np.flatnonzero(residual['cluster_ids'].ravel()==cid)[0])
            out[f'{name}_Wtest']=nested['Wtest'][:,ni]
            out[f'{name}_Wno']=residual['Wno'][:,ri]
            for key in ['nested_score','nested_rank']:out[f'{name}_{key}']=nested[key].ravel()[ni]
            out[f'{name}_nested_cv']=nested['nested_cv'][:,ni]
    target=DEST/f'{row.session}__cluster_{cid}.mat'
    io.savemat(target,out,do_compression=True)
    rows.append({'session':row.session,'cluster_id':cid,'original_id':int(row.original_id),
                 'filename':target.name,'has_predictable_full_kernels':bool(len(match))})
pd.DataFrame(rows).to_csv(DEST/'model_parameter_index.csv',index=False)
(DEST/'README.txt').write_text(
    'Parameters copied from executed native MATLAB fits. Responses and kernel coefficients are in spikes/s; do not divide the coefficients by the 5-ms bin width again. '
    'Vision groups occupy rows 0:540, Action 540:595, Choice 595:650; row 650 is the constant predictor. '
    'The separate full-model glmnet intercept is also exported. Shared B matrices and tested/kept indices are provided. '
    'Python indices are zero-based. Discovery fits use odd task IDs only. See heldout_model_validation.csv for even-trial results. '
    'Large residuals, response matrices and all-cell kernels remain in the local project.\n',encoding='utf-8')
print('Exported fitted models:',len(rows))
