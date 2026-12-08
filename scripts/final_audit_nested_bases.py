"""Derive exclusion or residual RRR bases from discovery-only sufficient stats."""
import sys,json,argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import io
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from final_audit_core import covariance_basis
BASE=ROOT/'data'/'processed'/'final_audit'
groups={'Choice':np.arange(595,650),'Action':np.arange(540,595),
        'ContraVision':np.arange(270,540),'IpsiVision':np.arange(270)}
parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['exclude','residual']);args=parser.parse_args()
bank=io.loadmat(BASE/'rrr_bases.mat');cxx=bank['CXX'];cyx=bank['CYX']
folders=sorted(p.parent for p in BASE.glob('*/kernel_bank.mat'))
assert len(folders)==39 and all((p/'rrr_full.mat').exists() for p in folders),'Full-model CV incomplete'
predictable=[];records=[]
for p in folders:
    f=io.loadmat(p/'rrr_full.mat');good=f['predictable'].reshape(-1).astype(bool);predictable.extend(good)
    units=pd.read_csv(p/'units.csv');u=units[units.train_eligible].copy()
    assert np.array_equal(u.cluster_id,f['cluster_ids'].reshape(-1))
    u['full_cv_ev']=f['full_score'].reshape(-1);u['full_rank']=f['full_rank'].reshape(-1)
    u['full_model_predictable']=good;records.append(u)
pd.concat(records,ignore_index=True).to_csv(BASE/'full_model_results.csv',index=False)
predictable=np.asarray(predictable)
if args.stage=='exclude':
    output={}
    for name,test in groups.items():
        keep=np.setdiff1d(np.arange(651),test)
        b,s=covariance_basis(cxx[np.ix_(keep,keep)],cyx[predictable][:,keep],75)
        output[f'Bno_{name}']=b;output[f'keep_{name}']=keep;output[f'test_{name}']=test
    io.savemat(BASE/'rrr_exclusion_bases.mat',output,do_compression=False)
    print('Exclusion bases:',len(predictable),'discovery-eligible;',int(predictable.sum()),'full-CV predictable')
else:
    output={}
    for name,test in groups.items():
        cross=[]
        for p in folders:
            a=io.loadmat(p/'kernel_bank.mat',variable_names=['A','discovery'])
            residual=io.loadmat(p/f'rrr_residual_{name}.mat',variable_names=['R'])['R'].astype(np.float64)
            odd=a['discovery'].reshape(-1).astype(bool);x=a['A'][odd][:,test];y=residual[odd]
            n=len(y);sx=np.asarray(x.sum(axis=0)).ravel()
            cross.append((np.asarray(x.T@y).T-y.mean(0)[:,None]*sx)/(n-1))
        b,s=covariance_basis(cxx[np.ix_(test,test)],np.vstack(cross),18)
        output[f'Btest_{name}']=b;output[f'test_{name}']=test
    io.savemat(BASE/'rrr_residual_bases.mat',output,do_compression=False)
    print('Residual test bases complete for',list(groups))
