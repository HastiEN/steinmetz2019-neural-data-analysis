"""Build raw-data kernel and population banks with independent odd/even trials."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
os.environ.setdefault('OMP_NUM_THREADS','2')
import sys,json,time,warnings,shutil
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import io,stats
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from final_audit_core import *
from final_audit_preprocess import preprocess_session
from final_audit_cache import check_bank,bank_signature,seal_bank,invalidate_models

OUT=ROOT/'data'/'processed'/'final_audit';OUT.mkdir(parents=True,exist_ok=True)
LOG=ROOT/'logs'/'final_audit';LOG.mkdir(parents=True,exist_ok=True)
TIME=np.arange(-80,80)*DT+DT/2
WINDOWS=[(-.25,-.05),(-.2,0),(-.1,0),(.05,.15)]
AREAS=['VISp','VISa','CP','GPe','SCm','MRN','CA1','MOs','LGd','LP','SUB','VISpm','ZI']

def build(path,signature=None):
    start=time.monotonic();dest=OUT/path.name;dest.mkdir(exist_ok=True)
    done=dest/'bank_summary.json'
    signature=signature or bank_signature(path)
    complete,reason=check_bank(dest,signature)
    if complete:return json.loads(done.read_text())
    print(f'Rebuilding {path.name}: {reason}',flush=True)
    times=np.load(path/'spikes.times.npy').reshape(-1)
    clusters=np.load(path/'spikes.clusters.npy').reshape(-1).astype(np.int32)
    assert len(times)==len(clusters) and np.all(np.diff(times)>=0)
    units=unit_table(path);nu=len(units)
    t=pd.read_csv(preprocess_session(path,ROOT))
    ref=ROOT/'references'/'steinmetz-et-al-2019'/'behavior'/'inclusionData'/'trials'
    masks={x:np.load(ref/f'{path.name}_has{x}.npy').reshape(-1).astype(bool) for x in ['Left','Right','None']}
    assert np.array_equal(t.valid,t.included&(masks['Left']|masks['Right']|masks['None']))
    pt=np.load(path/'passiveVisual.times.npy').reshape(-1)
    pcl=np.load(path/'passiveVisual.contrastLeft.npy').reshape(-1)
    pcr=np.load(path/'passiveVisual.contrastRight.npy').reshape(-1)
    moves=np.load(path/'wheelMoves.intervals.npy')
    author_ids=units.loc[units.author_included&units.region.isin(AREAS),'cluster_id'].to_numpy()
    pop_events=pd.concat([t.loc[t.valid,['trial_id','stimulus','contrast_left','contrast_right','initial_choice']].assign(context='Task'),
                          pd.DataFrame({'trial_id':np.arange(len(pt)),'stimulus':pt,'contrast_left':pcl,
                                        'contrast_right':pcr,'initial_choice':99,'context':'Passive'})],ignore_index=True)
    pop_events['event_id']=np.arange(len(pop_events))
    pop_events['baseline_quiet']=[not np.any((moves[:,0]<event-.05)&(moves[:,1]>event-.25)) for event in pop_events.stimulus]
    pop_events.to_csv(dest/'events.csv',index=False)
    pop_units=units.iloc[author_ids].copy();pop_units['session']=path.name;pop_units['mouse']=path.name.split('_')[0]
    pop_units.to_csv(dest/'population_units.csv',index=False)
    curves=np.lib.format.open_memmap(dest/'event_rates.npy',mode='w+',dtype='float32',shape=(len(pop_events),len(author_ids),len(TIME)))
    base_raw=np.zeros((len(pop_events),len(WINDOWS),len(author_ids)),np.float32)
    base_author=np.zeros_like(base_raw);base_strict=np.zeros_like(base_raw)
    pop_lookup={(str(r.context),int(r.trial_id)):int(r.event_id) for _,r in pop_events.iterrows()}
    metrics={key:np.full((len(t),nu),np.nan,dtype=np.float32) for key in ['baseline','trial','stim','movement','pre_move']}
    responses=[];global_bins=[];trial_ids=[];eval_full=[];eval_nested=[]
    all_events=[('Task',int(j),r.stimulus,r.movement) for j,r in t[t.valid].iterrows()]
    all_events += [('Passive',j,event,np.nan) for j,event in enumerate(pt)]
    for context,j,event,movement in all_events:
        g0=int(np.floor((event-.6)/DT));g1=int(np.ceil(max(event+.5,movement+.21 if np.isfinite(movement) else event+.5)/DT))
        rate=sample_global_rates(times,clusters,nu,g0,g1,smoothing=None)
        smooth=author_smooth(rate).astype(np.float32)
        event_id=pop_lookup[(context,j)]
        pop_curve=interpolate_rates(smooth[:,author_ids],g0,event+TIME).T
        curves[event_id]=pop_curve
        strict=strict_smooth(rate[:,author_ids]).astype(np.float32)
        strict_curve=interpolate_rates(strict,g0,event+TIME).T
        for wi,(a,b) in enumerate(WINDOWS):
            lo,hi=np.searchsorted(times,event+np.array([a,b]),side='left')
            base_raw[event_id,wi]=np.bincount(clusters[lo:hi],minlength=nu)[author_ids]/(b-a)
            m=(TIME>=a)&(TIME<b)
            base_author[event_id,wi]=pop_curve[:,m].mean(axis=1)
            base_strict[event_id,wi]=strict_curve[:,m].mean(axis=1)
        if context!='Task':continue
        for key,a,b in [('baseline',-.2,0),('trial',0,.4),('stim',.05,.15)]:
            sample=event+np.arange(round((b-a)/DT)+1)*DT+a
            metrics[key][j]=interpolate_rates(smooth,g0,sample).mean(axis=0)
        if np.isfinite(movement):
            for key,a,b in [('movement',-.1,.05),('pre_move',-.1,0)]:
                sample=movement+np.arange(round((b-a)/DT)+1)*DT+a
                metrics[key][j]=interpolate_rates(smooth,g0,sample).mean(axis=0)
        endpoint=min(event+.4,movement+.025) if np.isfinite(movement) else event+.4
        bins=np.arange(int(np.ceil((event-.05)/DT-.5)),int(np.floor(endpoint/DT-.5))+1)
        stamp=(bins+.5)*DT
        responses.append(smooth[bins-g0]);global_bins.append(bins);trial_ids.append(np.full(len(bins),j))
        full_end=min(event+.4,movement) if np.isfinite(movement) else event+.4
        eval_full.append((stamp>=event)&(stamp<=full_end))
        nested=(stamp>=event+.05)&(stamp<=full_end)
        if np.isfinite(movement):nested |= (stamp>=max(event,movement-.2))&(stamp<=movement)
        eval_nested.append(nested)
    del curves
    np.savez(dest/'baseline_estimators.npz',raw=base_raw,author=base_author,strict=base_strict,windows=WINDOWS,time=TIME)
    y=np.vstack(responses);bins=np.concatenate(global_bins);trid=np.concatenate(trial_ids)
    assert np.all(np.diff(bins)>0)
    A=author_predictor(bins,*session_events(t))
    discovery=t.valid.to_numpy()&(t.trial_id.to_numpy()%2==1)
    go=discovery&t.initial_choice.isin([-1,1]).to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        p1=signed_p(metrics['trial'][discovery],metrics['baseline'][discovery])
        p2=signed_p(metrics['stim'][discovery],metrics['baseline'][discovery])
        p3=signed_p(metrics['movement'][go],metrics['baseline'][go])
        contra=go&t.initial_choice.eq(-1).to_numpy();ipsi=go&t.initial_choice.eq(1).to_numpy()
        p4=stats.mannwhitneyu(metrics['movement'][contra],metrics['movement'][ipsi],axis=0,method='asymptotic').pvalue
    units['discovery_rate']=metrics['trial'][discovery].mean(axis=0)
    for k,p in enumerate([p1,p2,p3,p4],1):units[f'discovery_p{k}']=np.nan_to_num(p,nan=1.)
    quality=(units.quality>=2)&units.anatomy_valid&(units.discovery_rate>.1)
    counts=units.loc[quality].groupby('region').size()
    units['region_count_qualified']=units.region.map(counts).fillna(0)
    units['train_eligible']=quality&(units.region_count_qualified>=13)&(units[[f'discovery_p{k}' for k in range(1,5)]].min(axis=1)<.05)
    units['discovery_contra_change']=(metrics['pre_move'][contra]-metrics['baseline'][contra]).mean(axis=0)
    units['discovery_ipsi_change']=(metrics['pre_move'][ipsi]-metrics['baseline'][ipsi]).mean(axis=0)
    units['discovery_direction_delta']=units.discovery_contra_change-units.discovery_ipsi_change
    units['discovery_bilateral_min']=units[['discovery_contra_change','discovery_ipsi_change']].min(axis=1)
    units['session']=path.name;units['mouse']=path.name.split('_')[0]
    units.to_csv(dest/'units.csv',index=False)
    selected=units.loc[units.train_eligible,'cluster_id'].to_numpy()
    baseline=metrics['baseline'][discovery].mean(axis=0)
    y=y[:,selected]-baseline[selected]
    io.savemat(dest/'kernel_bank.mat',{'A':A,'Y':y,'trial_id':trid,
        'discovery':trid%2==1,'eval_full':np.concatenate(eval_full),'eval_nested':np.concatenate(eval_nested),
        'cluster_ids':selected,'original_ids':units.iloc[selected].original_id.to_numpy(),
        'regions':units.iloc[selected].region.to_numpy(dtype=object),'baseline':baseline[selected],
        'source_included':units.iloc[selected].author_included.to_numpy(),'bins':bins},do_compression=False)
    t.to_csv(dest/'trials.csv',index=False)
    np.savez_compressed(dest/'discovery_metrics.npz',**metrics)
    odd=trid%2==1;xo=A[odd];yo=y[odd].astype(np.float64)
    sx=np.asarray(xo.sum(axis=0)).ravel();n=xo.shape[0]
    xtx=(xo.T@xo).toarray()
    cyx=(np.asarray(xo.T@yo).T-yo.mean(axis=0)[:,None]*sx)/(n-1)
    np.savez(dest/'covariance.npz',n=n,sx=sx,xtx=xtx,cyx=cyx)
    summary={'session':path.name,'discovery_trials':int(discovery.sum()),'evaluation_trials':int((t.valid&~discovery).sum()),
             'train_eligible_units':len(selected),'source_included_units':int(units.author_included.sum()),
             'source_only_units':int((units.author_included&~units.train_eligible).sum()),
             'train_only_units':int((~units.author_included&units.train_eligible).sum()),
             'rows':len(y),'population_units':len(author_ids),'elapsed_seconds':round(time.monotonic()-start,2)}
    done.write_text(json.dumps(summary,indent=2));print(json.dumps(summary),flush=True)
    return summary

def filter_subject_coverage(summaries):
    tables=[pd.read_csv(OUT/s['session']/'units.csv') for s in summaries]
    all_units=pd.concat(tables,ignore_index=True)
    quality=(all_units.quality>=2)&all_units.anatomy_valid&(all_units.discovery_rate>.1)&(all_units.region_count_qualified>=13)
    coverage=all_units[quality].groupby('region').mouse.nunique()
    allowed=coverage[coverage>=2].index.to_list()
    coverage.rename('qualified_mice').to_csv(LOG/'regional_subject_coverage.csv')
    changed=False
    for s,u in zip(summaries,tables):
        dest=OUT/s['session']
        if s.get('subject_filter_applied'):continue
        old_ids=u.loc[u.train_eligible,'cluster_id'].to_numpy()
        u['train_eligible_before_subject_filter']=u.train_eligible
        u['region_qualified_mice']=u.region.map(coverage).fillna(0).astype(int)
        u['train_eligible']=u.train_eligible&u.region.isin(allowed)
        keep=u.iloc[old_ids].train_eligible.to_numpy()
        d=io.loadmat(dest/'kernel_bank.mat')
        d={k:v for k,v in d.items() if not k.startswith('__')}
        assert np.array_equal(d['cluster_ids'].reshape(-1),old_ids)
        d['Y']=d['Y'][:,keep]
        for key in ['cluster_ids','original_ids','regions','baseline','source_included']:d[key]=d[key][:,keep]
        io.savemat(dest/'kernel_bank.mat',d,do_compression=False)
        c=dict(np.load(dest/'covariance.npz'));c['cyx']=c['cyx'][keep]
        np.savez(dest/'covariance.npz',**c)
        u.to_csv(dest/'units.csv',index=False)
        s['train_eligible_units']=int(keep.sum());s['subject_filter_applied']=True
        s['source_only_units']=int((u.author_included&~u.train_eligible).sum())
        s['train_only_units']=int((~u.author_included&u.train_eligible).sum())
        (dest/'bank_summary.json').write_text(json.dumps(s,indent=2));changed=True
    if changed:
        # Coefficients depend on the shared population basis, so invalidate the
        # entire earlier fit cohort, preserving each known output for audit.
        invalidate_models(OUT,'Regional subject coverage reapplied; invalidate every dependent model stage.')
    return summaries

if __name__=='__main__':
    raw=sorted(p for p in (ROOT/'data/original/sessions').iterdir() if (p/'spikes.times.npy').is_file())
    assert len(raw)==39,'All 39 raw sessions are required.'
    signatures={p.name:bank_signature(p) for p in raw}
    invalid=[p.name for p in raw if not check_bank(OUT/p.name,signatures[p.name])[0]]
    if invalid:invalidate_models(OUT,'Incomplete/stale banks: '+', '.join(invalid))
    summaries=[build(p,signatures[p.name]) for p in raw]
    summaries=filter_subject_coverage(summaries)
    for path in raw:seal_bank(OUT/path.name,signatures[path.name])
    (LOG/'bank_summary.json').write_text(json.dumps(summaries,indent=2))
    sx=0;xtx=0;total=0;cyx=[];mapping=[]
    for s in summaries:
        p=OUT/s['session'];c=np.load(p/'covariance.npz')
        sx=sx+c['sx'];xtx=xtx+c['xtx'];total+=int(c['n']);cyx.append(c['cyx'])
        u=pd.read_csv(p/'units.csv');mapping.append(u[u.train_eligible])
    cxx=(xtx-np.outer(sx,sx)/total)/(total-1);cyx=np.vstack(cyx)
    b,sing=covariance_basis(cxx,cyx,200)
    keep=np.arange(595);bn,sn=covariance_basis(cxx[np.ix_(keep,keep)],cyx[:,keep],75)
    io.savemat(OUT/'rrr_bases.mat',{'Bfull':b,'BnoChoice':bn,'CXX':cxx,'CYX':cyx,'singular_values':sing},do_compression=False)
    pd.concat(mapping,ignore_index=True).to_csv(OUT/'kernel_unit_index.csv',index=False)
    print('All39 banks and discovery-only RRR bases complete.',flush=True)
