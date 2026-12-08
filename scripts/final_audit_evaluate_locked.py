"""Evaluate frozen discovery-selected cells on even trials; never reselect."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import io
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from final_audit_core import variance_explained,exact_baseline,unit_table
BASE=ROOT/'data'/'processed'/'final_audit';OUT=ROOT/'figures'/'final_audit';LOG=ROOT/'logs'/'final_audit'
lock=(LOG/'example_selection_locked.json').read_bytes();lock_hash=hashlib.sha256(lock).hexdigest()
assert lock_hash==(LOG/'example_selection_lock_sha256.txt').read_text()
payload=json.loads(lock);selected=payload['selected']
requested=[('Moniz_2017-05-15',594),('Forssmann_2017-11-02',767),('Cori_2016-12-17',1097),
           ('Cori_2016-12-17',1145),('Richards_2017-11-01',791),('Radnitz_2017-01-12',1025)]
keys=sorted(set([(r['session'],int(r['cluster_id'])) for r in selected]+requested))
fullB=io.loadmat(BASE/'rrr_bases.mat')['Bfull'];testB=io.loadmat(BASE/'rrr_residual_bases.mat')
results=[];effects=[]
def ev(y,p):
    if len(y)<2 or np.var(y,ddof=1)<1e-10:return np.nan
    return float(1-np.var(y-p,ddof=1)/np.var(y,ddof=1))
def effect_row(spikes,anchors,baseline_anchors,window,baseline_window,metadata):
    response=exact_baseline(spikes,np.asarray(anchors),window)
    base=exact_baseline(spikes,np.asarray(baseline_anchors),baseline_window)
    delta=response-base
    if len(delta):
        rng=np.random.default_rng(20261208);boot=delta[rng.integers(len(delta),size=(5000,len(delta)))].mean(axis=1)
        return {**metadata,'n_trials':len(delta),'response_rate':float(response.mean()),'baseline_rate':float(base.mean()),
                'change':float(delta.mean()),'ci_low':float(np.quantile(boot,.025)),'ci_high':float(np.quantile(boot,.975))}
    return {**metadata,'n_trials':0,'response_rate':np.nan,'baseline_rate':np.nan,'change':np.nan,'ci_low':np.nan,'ci_high':np.nan}
last=None
for s,cid in keys:
    folder=BASE/s;raw=ROOT/'data'/'original'/'sessions'/s
    if s!=last:
        d=io.loadmat(folder/'kernel_bank.mat');K=io.loadmat(folder/'rrr_kernels_full.mat')
        full=io.loadmat(folder/'rrr_full.mat');t=pd.read_csv(folder/'trials.csv');units=unit_table(raw)
        st=np.load(raw/'spikes.times.npy').reshape(-1);cl=np.load(raw/'spikes.clusters.npy').reshape(-1)
        p=pd.read_csv(folder/'events.csv');p=p[p.context.eq('Passive')];last=s
    assert int(units.iloc[cid].original_id)==int(np.load(raw/'clusters.originalIDs.npy').reshape(-1)[cid])
    u=units.iloc[cid];spikes=st[cl==cid];odd=d['discovery'].ravel().astype(bool)
    j=np.flatnonzero(d['cluster_ids'].ravel()==cid)
    main=next((x for x in selected if x['session']==s and int(x['cluster_id'])==cid),None)
    row={'session':s,'cluster_id':cid,'original_id':int(u.original_id),'region':u.region,
         'selected_panel':main['panel'] if main else 'comparison_candidate','selection_locked_sha256':lock_hash,
         'source_author_included':bool(u.author_included)}
    if len(j):
        j=int(j[0]);y=d['Y'][:,j].astype(float);kf=np.flatnonzero(K['cluster_ids'].ravel()==cid)
        row['full_discovery_cv_ev']=float(full['full_score'].ravel()[j]);row['full_discovery_rank']=int(full['full_rank'].ravel()[j])
        if len(kf):
            pred=np.asarray(d['A']@K['K'][:,int(kf[0])]).ravel();mask=~odd&d['eval_full'].ravel().astype(bool)
            row['heldout_full_ev']=ev(y[mask],pred[mask]);row['heldout_full_rmse']=float(np.sqrt(np.mean((y[mask]-pred[mask])**2)))
            row['heldout_full_mean_error']=float(np.mean(pred[mask]-y[mask]))
            for name in ['Choice','Action','ContraVision','IpsiVision']:
                r=io.loadmat(folder/f'rrr_residual_{name}.mat');f=io.loadmat(folder/f'rrr_nested_{name}.mat')
                ix=int(np.flatnonzero(f['cluster_ids'].ravel()==cid)[0]);rank=int(f['nested_rank'].ravel()[ix])
                b=testB[f'Btest_{name}'][:,:rank];cols=testB[f'test_{name}'].ravel().astype(int)
                w=f['Wtest'][:rank,ix];pred=np.asarray(d['A'][:,cols]@(b@w)).ravel()
                mask=~odd&d['eval_nested'].ravel().astype(bool);residual=r['R'][:,ix].astype(float)
                row[f'discovery_{name}_ev']=float(f['nested_score'].ravel()[ix])
                row[f'heldout_{name}_ev']=ev(residual[mask],pred[mask])
    late=BASE/'late_vispm'/s
    if u.region=='VISpm' and late.exists():
        ld=io.loadmat(late/'bank.mat');lb=io.loadmat(BASE/'late_vispm'/'residual_bases.mat')
        for name in ['Action','Choice']:
            lr=io.loadmat(late/f'residual_{name}.mat');lf=io.loadmat(late/f'nested_{name}.mat')
            ix=np.flatnonzero(lf['cluster_ids'].ravel()==cid)
            if not len(ix):continue
            ix=int(ix[0]);rank=int(lf['rank'].ravel()[ix]);cols=lb[f'test_{name}'].ravel().astype(int)
            pred=np.asarray(ld['A'][:,cols]@(lb[f'Btest_{name}'][:,:rank]@lf['W'][:rank,ix])).ravel()
            mask=~ld['discovery'].ravel().astype(bool)&ld['eval_late'].ravel().astype(bool)
            row[f'heldout_late_{name}_ev']=ev(lr['R'][mask,ix],pred[mask])
    test=t[t.valid&t.trial_id.mod(2).eq(0)]
    for sign,label in [(-1,'contra'),(1,'ipsi')]:
        go=test[test.initial_choice.eq(sign)]
        e=effect_row(spikes,go.movement,go.stimulus,(-.1,0),(-.2,0),
             {'session':s,'cluster_id':cid,'region':u.region,'phenotype':f'pre_move_{label}','context':'Task even IDs'})
        effects.append(e);row[f'raw_pre_{label}_change']=e['change'];row[f'raw_pre_{label}_ci_low']=e['ci_low'];row[f'raw_pre_{label}_ci_high']=e['ci_high'];row[f'heldout_n_{label}']=len(go)
        late_go=go[go.movement+.12<=go.stimulus+.4]
        effects.append(effect_row(spikes,late_go.movement,late_go.stimulus,(.02,.12),(-.2,0),
             {'session':s,'cluster_id':cid,'region':u.region,'phenotype':f'late_move_{label}','context':'Task even IDs; late window before stimulus+400ms'}))
        for context,frame in [('Task Miss',test[test.initial_choice.eq(0)]),('Passive',p[p.trial_id.mod(2).eq(0)])]:
            unilateral=(frame.contrast_right>0)&frame.contrast_left.eq(0) if sign==-1 else (frame.contrast_left>0)&frame.contrast_right.eq(0)
            g=frame[unilateral]
            effects.append(effect_row(spikes,g.stimulus,g.stimulus,(.05,.15),(-.2,0),
                 {'session':s,'cluster_id':cid,'region':u.region,'phenotype':f'visual_{label}','context':context+' even IDs'}))
    row['heldout_Choice_above_2pct']=row.get('heldout_Choice_ev',-np.inf)>.02
    row['heldout_bilateral_raw_lower_CI_positive']=row.get('raw_pre_contra_ci_low',-np.inf)>0 and row.get('raw_pre_ipsi_ci_low',-np.inf)>0
    results.append(row)
f=pd.DataFrame(results);f.to_csv(OUT/'heldout_model_validation.csv',index=False)
pd.DataFrame(effects).to_csv(OUT/'heldout_raw_phenotypes.csv',index=False)
main=f[f.selected_panel.eq('figure_4e')]
summary={'status':'completed','selection_lock_sha256':lock_hash,'selection_unchanged_after_evaluation':True,
         'figure4_selected':len(main),'figure4_heldout_Choice_above_2pct':int(main.heldout_Choice_above_2pct.sum()),
         'figure4_not_confirmed_heldout':main.loc[~main.heldout_Choice_above_2pct,['session','cluster_id','heldout_Choice_ev']].to_dict('records'),
         'note':'No reselection is permitted based on these evaluation results. Low or negative held-out EV remains a reported result; the paper false-positive rate is not transferred to this new split/cohort.'}
assert hashlib.sha256((LOG/'example_selection_locked.json').read_bytes()).hexdigest()==lock_hash
(LOG/'heldout_validation.json').write_text(json.dumps(summary,indent=2))
print(f[['region','session','cluster_id','selected_panel','heldout_full_ev','heldout_Choice_ev','raw_pre_contra_change','raw_pre_ipsi_change']].round(4).to_string(index=False))
print(json.dumps(summary,indent=2))
