"""Supplementary VISpm late-response model; NOT the paper's pre-movement test.

Vision remains [-50,400) ms; Action/Choice extend to +150 ms. Fits stop at
400 ms after stimulus to avoid the >=500 ms cue/reward epoch. Odd trials only
learn bases/weights. This tests the late phenotype visible in Figure 2b.
"""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import sys,json,argparse,subprocess
from pathlib import Path
from final_audit_runtime import matlab_command
import numpy as np
import pandas as pd
from scipy import io,stats
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from final_audit_core import *
MAIN=ROOT/'data'/'processed'/'final_audit';BASE=MAIN/'late_vispm';BASE.mkdir(exist_ok=True)
LOG=ROOT/'logs'/'final_audit';groups={'Action':np.arange(540,620),'Choice':np.arange(620,700)}
parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['all','build','exclude','residual']);args=parser.parse_args()
if args.stage=='all':
    py=sys.executable
    for name,cmd in [('build',[py,__file__,'build']),
                     ('stage1',matlab_command(ROOT,'final_audit_late_vispm_native(1)')),
                     ('exclude',[py,__file__,'exclude']),
                     ('stage2',matlab_command(ROOT,'final_audit_late_vispm_native(2)')),
                     ('residual',[py,__file__,'residual']),
                     ('stage3',matlab_command(ROOT,'final_audit_late_vispm_native(3)'))]:
        with (LOG/f'late_vispm_{name}.log').open('w',encoding='utf-8') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
        print('Completed late VISpm',name,flush=True)
    raise SystemExit
if args.stage=='build':
    rows=[];cov=[];sx=0;xtx=0;nt=0
    for folder in sorted(MAIN.iterdir()):
        if not (folder/'units.csv').exists():continue
        u=pd.read_csv(folder/'units.csv');ids=u.loc[u.train_eligible&u.region.eq('VISpm'),'cluster_id'].to_numpy()
        if not len(ids):continue
        dest=BASE/folder.name;dest.mkdir(exist_ok=True)
        t=pd.read_csv(folder/'trials.csv');raw=ROOT/'data'/'original'/'sessions'/folder.name
        st=np.load(raw/'spikes.times.npy').reshape(-1);cl=np.load(raw/'spikes.clusters.npy').reshape(-1)
        nu=len(u);Ys=[];bins=[];tids=[];late=[];base=[];post_contra=[];post_ipsi=[]
        for j,r in t[t.valid].iterrows():
            g0=int(np.floor((r.stimulus-.4)/DT));g1=int(np.ceil((r.stimulus+.5)/DT))
            rate=sample_global_rates(st,cl,nu,g0,g1,ids=ids)
            jj=np.arange(int(np.ceil((r.stimulus-.05)/DT-.5)),int(np.floor((r.stimulus+.4)/DT-.5))+1)
            stamp=(jj+.5)*DT
            Ys.append(rate[jj-g0]);bins.append(jj);tids.append(np.full(len(jj),j))
            islate=np.zeros(len(jj),bool)
            if np.isfinite(r.movement):islate=(stamp>=r.movement)&(stamp<=min(r.movement+.15,r.stimulus+.4))
            late.append(islate)
            if j%2==1:
                br=interpolate_rates(rate,g0,r.stimulus+np.arange(-40,1)*DT).mean(axis=0);base.append(br)
                if r.initial_choice in [-1,1] and r.movement+.12<=r.stimulus+.4:
                    def count(a,b):
                        lo,hi=np.searchsorted(st,[a,b],side='left')
                        return np.bincount(cl[lo:hi],minlength=nu)[ids]/(b-a)
                    change=count(r.movement+.02,r.movement+.12)-count(r.stimulus-.2,r.stimulus)
                    (post_contra if r.initial_choice==-1 else post_ipsi).append(change)
        Y=np.vstack(Ys);bins=np.concatenate(bins);tid=np.concatenate(tids);baseline=np.mean(base,axis=0);Y-=baseline
        ev,vals,wins,nlags=session_events(t);wins[-2:]=[(-.25,.15)]*2;nlags[-2:]=[80,80]
        A=author_predictor(bins,ev,vals,wins,nlags)
        io.savemat(dest/'bank.mat',{'A':A,'Y':Y,'discovery':tid%2==1,'trial_id':tid,
              'eval_full':(bins+.5)*DT>=t.stimulus.to_numpy()[tid],
              'eval_late':np.concatenate(late),'cluster_ids':ids,'baseline':baseline},do_compression=False)
        x=A[tid%2==1];y=Y[tid%2==1].astype(float);n=len(y);s=np.asarray(x.sum(0)).ravel()
        xtx+=(x.T@x).toarray();sx+=s;nt+=n
        cross=(np.asarray(x.T@y).T-y.mean(0)[:,None]*s)/(n-1);cov.append(cross)
        ca=np.asarray(post_contra);ip=np.asarray(post_ipsi)
        with np.errstate(invalid='ignore',divide='ignore'):
            pc=stats.wilcoxon(ca,axis=0,alternative='greater',method='asymptotic').pvalue
            pi=stats.wilcoxon(ip,axis=0,alternative='greater',method='asymptotic').pvalue
        frame=u.iloc[ids][['session','cluster_id','original_id']].copy()
        frame['late_raw_contra_change']=ca.mean(0);frame['late_raw_ipsi_change']=ip.mean(0)
        frame['late_p_contra_increase']=np.nan_to_num(pc,nan=1.);frame['late_p_ipsi_increase']=np.nan_to_num(pi,nan=1.)
        frame['late_n_contra']=len(ca);frame['late_n_ipsi']=len(ip);rows.append(frame)
        np.savez(dest/'cross.npz',cyx=cross)
    cxx=(xtx-np.outer(sx,sx)/nt)/(nt-1);cyx=np.vstack(cov);B,s=covariance_basis(cxx,cyx,100)
    io.savemat(BASE/'bases.mat',{'Bfull':B,'CXX':cxx,'CYX':cyx},do_compression=False)
    pd.concat(rows,ignore_index=True).to_csv(BASE/'late_raw_discovery.csv',index=False)
elif args.stage=='exclude':
    b=io.loadmat(BASE/'bases.mat');cxx=b['CXX'];cyx=b['CYX'];good=[]
    for folder in sorted(p.parent for p in BASE.glob('*/bank.mat')):good.extend(io.loadmat(folder/'full.mat')['score'].ravel()>=.02)
    output={}
    for name,test in groups.items():
        keep=np.setdiff1d(np.arange(701),test)
        B,s=covariance_basis(cxx[np.ix_(keep,keep)],cyx[np.asarray(good)][:,keep],75)
        output[f'Bno_{name}']=B;output[f'keep_{name}']=keep;output[f'test_{name}']=test
    io.savemat(BASE/'exclusion.mat',output,do_compression=False)
else:
    b=io.loadmat(BASE/'bases.mat');cxx=b['CXX'];output={}
    for name,test in groups.items():
        cov=[]
        for folder in sorted(p.parent for p in BASE.glob('*/bank.mat')):
            d=io.loadmat(folder/'bank.mat',variable_names=['A','discovery']);odd=d['discovery'].ravel().astype(bool)
            x=d['A'][odd][:,test];y=io.loadmat(folder/f'residual_{name}.mat')['R'][odd].astype(float);n=len(y)
            cov.append((np.asarray(x.T@y).T-y.mean(0)[:,None]*np.asarray(x.sum(0)))/(n-1))
        B,s=covariance_basis(cxx[np.ix_(test,test)],np.vstack(cov),18)
        output[f'Btest_{name}']=B;output[f'test_{name}']=test
    io.savemat(BASE/'residual_bases.mat',output,do_compression=False)
print('Late VISpm preparation complete:',args.stage)
