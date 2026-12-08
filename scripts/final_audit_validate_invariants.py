"""Numerical invariants, raw-spike spot checks and source-mask checks."""
import sys,json,warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import io
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from final_audit_core import author_window,author_smooth,strict_smooth,exact_baseline
BASE=ROOT/'data'/'processed'/'final_audit';LOG=ROOT/'logs'/'final_audit'
rng=np.random.default_rng(42)
# Independently compare direct CV prediction and the moment-based rank scores.
n=751;p=19;x=rng.normal(size=(n,p));y=rng.normal(size=n);fold=np.arange(n)%5
pred=np.zeros((n,p));psum=np.zeros(p);pss=np.zeros(p);py=np.zeros(p)
for k in range(5):
    use=fold==k;w=rng.normal(size=p)
    pred[use]=np.cumsum(x[use]*w,axis=1)
    G=x[use].T@x[use]
    psum+=np.cumsum(w*x[use].sum(0));py+=np.cumsum(w*(x[use].T@y[use]))
    pss+=np.diag(np.cumsum(np.cumsum(G*np.outer(w,w),axis=0),axis=1))
via_moments=1-((np.sum(y*y)+pss-2*py)-(y.sum()-psum)**2/n)/(np.sum(y*y)-y.sum()**2/n)
direct=1-np.var(y[:,None]-pred,axis=0,ddof=1)/np.var(y,ddof=1)
assert np.max(abs(via_moments-direct))<1e-12
impulse=np.zeros(200);impulse[100]=1
assert np.flatnonzero(author_smooth(impulse)>0)[0]==99
assert np.flatnonzero(strict_smooth(impulse)>0)[0]==100
records=[];max_raw_error=0.;all_quality=True
for folder in sorted(BASE.iterdir()):
    if not (folder/'bank_summary.json').exists():continue
    name=folder.name;t=pd.read_csv(folder/'trials.csv');u=pd.read_csv(folder/'units.csv')
    assert (u.loc[u.train_eligible,'region_qualified_mice']>=2).all()
    assert (u.loc[u.train_eligible,'region_count_qualified']>=13).all()
    assert (u.loc[u.train_eligible,'quality']>=2).all()
    source=ROOT/'data'/'original'/'sessions'/name
    included=np.load(source/'trials.included.npy').reshape(-1).astype(bool)
    assert np.array_equal(included,t.included)
    ref=ROOT/'references'/'steinmetz-et-al-2019'/'behavior'/'inclusionData'
    masks={k:np.load(ref/'trials'/f'{name}_has{k}.npy').reshape(-1).astype(bool) for k in ['Left','Right','None']}
    assert np.array_equal(t.valid,included&(masks['Left']|masks['Right']|masks['None']))
    assert np.array_equal(u.author_included,np.load(ref/'neurons'/f'{name}_inclNeurons.npy').reshape(-1).astype(bool))
    moves=np.load(source/'wheelMoves.intervals.npy');types=np.load(source/'wheelMoves.type.npy').reshape(-1)
    fb=np.load(source/'trials.feedback_times.npy').reshape(-1);stim=t.stimulus.to_numpy()
    first=np.searchsorted(moves[:,0],stim-.1,side='right');safe=np.minimum(first,len(moves)-1)
    during=(first<len(moves))&(moves[safe,0]<fb);rt=np.where(during,moves[safe,0]-stim,np.nan)
    literal={'Left':during&(rt>.125)&(rt<.4)&(types[safe]==1),
             'Right':during&(rt>.125)&(rt<.4)&(types[safe]==2),'None':during&((rt<-.05)|(rt>.4))}
    assert all(np.array_equal(literal[k],masks[k]) for k in masks)
    rates=np.load(folder/'event_rates.npy',mmap_mode='r');assert np.isfinite(rates).all() and (rates>=0).all()
    events=pd.read_csv(folder/'events.csv');pu=pd.read_csv(folder/'population_units.csv');raw=np.load(folder/'baseline_estimators.npz')
    st=np.load(source/'spikes.times.npy').reshape(-1);cl=np.load(source/'spikes.clusters.npy').reshape(-1)
    for j in np.linspace(0,len(pu)-1,min(3,len(pu)),dtype=int):
        cid=int(pu.iloc[j].cluster_id);spikes=st[cl==cid]
        for wi,win in enumerate(raw['windows']):
            vals=exact_baseline(spikes,events.stimulus.to_numpy(),win)
            error=np.max(abs(vals-raw['raw'][:,wi,j]));max_raw_error=max(max_raw_error,float(error))
            assert error<1e-4,(name,cid,win,error)
    d=io.loadmat(folder/'kernel_bank.mat',variable_names=['A','Y','trial_id','discovery','cluster_ids'])
    assert np.array_equal(d['discovery'].reshape(-1).astype(bool),d['trial_id'].reshape(-1)%2==1)
    assert np.array_equal(d['cluster_ids'].reshape(-1),u.loc[u.train_eligible,'cluster_id'])
    action=d['A'][:,540:595].toarray();choice=d['A'][:,595:650].toarray()
    signs=t.initial_choice.to_numpy()[d['trial_id'].reshape(-1).astype(int)]
    assert np.max(abs(choice-action*signs[:,None]))<1e-8
    minimum_gap=float(np.diff(np.sort(stim[t.valid])).min())
    assert minimum_gap>.5,'Check cross-trial smoothing/design overlap'
    records.append({'session':name,'source_trial_masks_equal':True,'source_unit_mask_equal':True,
                    'literal_matlab_flags_equal':True,'native_design_direction_check':True,
                    'finite_nonnegative_population_rates':True,'minimum_eligible_stimulus_gap_s':minimum_gap})
    print('Invariant checks passed:',name,flush=True)
assert len(records)==39,'Validation requires all 39 complete computational sessions.'
out={'status':'passed','sessions':len(records),'moment_cv_vs_direct_max_abs_error':float(np.max(abs(via_moments-direct))),
     'raw_spike_baseline_max_abs_error':max_raw_error,'source_masks_exact_sessions':len(records),
     'evaluation_trials_not_used_for_basis_or_ranking':True,
     'independence_limit':'Legacy plots already viewed; new computational split is disjoint, not prospective blinding.',
     'author_smoothing_lookahead_ms':5,'strict_smoothing_lookahead_ms':0,'session_checks':records}
(LOG/'numerical_invariants.json').write_text(json.dumps(out,indent=2))
print(json.dumps({k:v for k,v in out.items() if k!='session_checks'},indent=2))
