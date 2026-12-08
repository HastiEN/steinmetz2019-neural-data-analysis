"""Contrast, cohort, seed and raw-baseline sensitivity on fixed author neurons."""
import sys,json,time
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'data'/'processed'/'final_audit';OUT=ROOT/'figures'/'final_audit';OUT.mkdir(parents=True,exist_ok=True)
LOG=ROOT/'logs'/'final_audit';LOG.mkdir(parents=True,exist_ok=True)
CONDITIONS=['Go','Miss','Passive'];SEEDS=[2026]+list(range(20))
WINDOWS=['pretrial_250_50ms','engagement_200_0ms','legacy_100_0ms','visual_50_150ms']

def matching(events,seed,session,joint=False):
    rng=np.random.default_rng(seed+sum(session.encode()))
    groups={'Go':events.context.eq('Task')&events.initial_choice.isin([-1,1]),
            'Miss':events.context.eq('Task')&events.initial_choice.eq(0),
            'Passive':events.context.eq('Passive')}
    selected={c:[] for c in CONDITIONS};audit=[]
    keys=['contrast_right','contrast_left'] if joint else ['contrast_right']
    levels=events.loc[events.contrast_right>0,keys].drop_duplicates().sort_values(keys)
    for _,level in levels.iterrows():
        eligible=np.ones(len(events),bool)
        for key in keys:eligible &= events[key].to_numpy()==level[key]
        pool={c:np.flatnonzero(eligible&mask.to_numpy()) for c,mask in groups.items()}
        n=min(map(len,pool.values()))
        audit.append({**level.to_dict(),**{f'available_{c}':len(v) for c,v in pool.items()},'selected_each':n})
        for c,ids in pool.items():selected[c].extend(rng.choice(ids,n,replace=False).tolist())
    for c in CONDITIONS:selected[c]=np.sort(selected[c]).astype(int)
    assert len({len(v) for v in selected.values()})==1
    counts={c:events.iloc[v][keys].value_counts().sort_index().to_dict() for c,v in selected.items()}
    assert counts['Go']==counts['Miss']==counts['Passive']
    for ids in selected.values():assert len(ids)==len(np.unique(ids))
    return selected,audit

sessions=[];session_rows=[];draws={};unit_rows=[];distribution=[]
frozen_draws=json.loads((ROOT/'reference_results'/'matched_event_ids.json').read_text())
for folder in sorted(BASE.iterdir()):
    if not (folder/'bank_summary.json').exists():continue
    events=pd.read_csv(folder/'events.csv');units=pd.read_csv(folder/'population_units.csv')
    primary,a=matching(events,2026,folder.name);joint,b=matching(events,2026,folder.name,True)
    n=len(primary['Go']);nj=len(joint['Go'])
    old=frozen_draws[folder.name]['primary']
    mapped={c:events.iloc[ids].trial_id.to_list() for c,ids in primary.items()}
    assert all(mapped[c]==old[c] for c in CONDITIONS),(folder.name,mapped,old)
    row={'session':folder.name,'mouse':folder.name.split('_')[0],'matched_each':n,
         'primary_eligible':n>=10,'strict_gt10_sensitivity':n>10,
         'joint_matched_each':nj,'joint_eligible':nj>=10,
         'without_boundary_eligible':n>=10 and folder.name!='Radnitz_2017-01-08'}
    session_rows.append(row);sessions.append((folder,events,units,row))
    draws[folder.name]={'primary':{c:events.iloc[ids].trial_id.to_list() for c,ids in primary.items()},
                       'joint':{c:events.iloc[ids].trial_id.to_list() for c,ids in joint.items()},
                       'matching_primary':a,'matching_joint':b}
    for policy,sel,ok in [('primary',primary,n>=10),('joint',joint,nj>=10)]:
        if not ok:continue
        for c,ids in sel.items():
            for value,count in events.iloc[ids].contrast_left.value_counts().items():
                distribution.append({'session':folder.name,'policy':policy,'condition':c,'contrast_left':value,'trials':int(count)})
    for policy,ok in [('primary',n>=10),('without_boundary',row['without_boundary_eligible']),
                       ('joint',nj>=10),('primary_common_joint',n>=10 and nj>=10)]:
        if ok:unit_rows.append(units.assign(policy=policy))
session_table=pd.DataFrame(session_rows);session_table.to_csv(OUT/'session_inclusion.csv',index=False)
assert len(session_table)==39 and session_table.primary_eligible.sum()==35
assert session_table.strict_gt10_sensitivity.sum()==34
(LOG/'matched_event_ids.json').write_text(json.dumps(draws,indent=2))
unit_table=pd.concat(unit_rows,ignore_index=True);unit_table.to_csv(OUT/'population_unit_membership.csv',index=False)
pd.DataFrame(distribution).to_csv(OUT/'ipsilateral_contrast_counts.csv',index=False)

curve_output={};all_baselines=[];mouse_values=[]
for seed in SEEDS:
    start=time.monotonic();aggregates={};baseline_by_area={}
    for folder,events,units,row in sessions:
        primary,_=matching(events,seed,folder.name);joint,_=matching(events,seed,folder.name,True)
        if not row['primary_eligible']:continue
        rates=np.load(folder/'event_rates.npy',mmap_mode='r')
        base=np.load(folder/'baseline_estimators.npz')
        policies=[('primary',primary)]
        if row['without_boundary_eligible']:policies.append(('without_boundary',primary))
        if row['joint_eligible']:policies.extend([('joint',joint),('primary_common_joint',primary)])
        for policy,sel in policies:
            mean_curve=np.stack([rates[ids].mean(axis=0,dtype=np.float64) for ids in sel.values()])
            estimators={k:np.stack([base[k][ids].mean(axis=0,dtype=np.float64) for ids in sel.values()]) for k in ['raw','author','strict']}
            quiet={c:ids[events.iloc[ids].baseline_quiet.to_numpy()] for c,ids in sel.items()}
            quiet_rates=None
            if all(len(ids) for ids in quiet.values()):quiet_rates=np.stack([base['raw'][ids,0].mean(axis=0,dtype=np.float64) for ids in quiet.values()])
            for region,idx0 in units.groupby('region').groups.items():
                idx=np.asarray(list(idx0));key=(policy,region)
                val=mean_curve[:,idx,:]
                if key not in aggregates:aggregates[key]=[np.zeros_like(val[:,0]),np.zeros_like(val[:,0]),0,set(),set()]
                acc=aggregates[key];acc[0]+=val.sum(axis=1);acc[1]+=(val*val).sum(axis=1);acc[2]+=len(idx);acc[3].add(folder.name);acc[4].add(row['mouse'])
                records=baseline_by_area.setdefault(key,[])
                for ui in idx:
                    for ci,c in enumerate(CONDITIONS):
                        for wi,win in enumerate(WINDOWS):
                            records.append({'session':folder.name,'mouse':row['mouse'],'cluster_id':int(units.iloc[ui].cluster_id),
                                'condition':c,'window':win,'raw':estimators['raw'][ci,wi,ui],
                                'author':estimators['author'][ci,wi,ui],'strict':estimators['strict'][ci,wi,ui],
                                'raw_quiet':quiet_rates[ci,ui] if quiet_rates is not None and wi==0 else np.nan})
        del rates
    for (policy,region),(sums,ss,n,ssessions,mice) in aggregates.items():
        mean=sums/n;sem=np.sqrt(np.maximum(0,(ss-sums*sums/n)/(n-1))/n) if n>1 else np.zeros_like(mean)
        if seed==2026:
            curve_output[f'{policy}__{region}__mean']=mean
            curve_output[f'{policy}__{region}__sem']=sem
        frame=pd.DataFrame(baseline_by_area[(policy,region)])
        grouped=frame.groupby(['condition','window'])[['raw','author','strict','raw_quiet']].mean()
        for (c,win),values in grouped.iterrows():
            all_baselines.append({'seed':seed,'policy':policy,'region':region,'condition':c,'window':win,
                                  'neurons':n,'sessions':len(ssessions),'mice':len(mice),**values.to_dict()})
        if seed==2026:
            detailed=frame.assign(policy=policy,region=region)
            detailed.to_csv(OUT/f'baseline_neurons_{policy}_{region}.csv',index=False)
            mouse=frame.groupby(['mouse','condition','window'])[['raw','author','strict','raw_quiet']].mean().reset_index()
            mouse_values.append(mouse.assign(policy=policy,region=region))
    print(f'Population seed {seed}: {len(aggregates)} area/policy groups, {time.monotonic()-start:.1f}s',flush=True)
np.savez_compressed(OUT/'population_curves.npz',time=base['time'],conditions=CONDITIONS,**curve_output)
baseline=pd.DataFrame(all_baselines);baseline.to_csv(OUT/'baseline_seed_sensitivity.csv',index=False)
mouse=pd.concat(mouse_values,ignore_index=True);mouse.to_csv(OUT/'baseline_mouse_means.csv',index=False)
robust=baseline.groupby(['policy','region','condition','window'])[['raw','author','strict']].agg(['mean','min','max','std'])
robust.columns=['_'.join(x) for x in robust.columns];robust.reset_index().to_csv(OUT/'seed_robustness.csv',index=False)
delta=baseline[baseline.seed.eq(2026)].copy();delta['smoothing_bias']=delta.author-delta.raw;delta['strict_bias']=delta.strict-delta.raw
delta.to_csv(OUT/'raw_vs_smoothed_baselines.csv',index=False)
quiet=pd.DataFrame(distribution)
summary={'status':'passed','sessions_processed':39,'matched_primary_sessions':35,'matched_without_boundary_sessions':34,
         'joint_matched_sessions':int(session_table.joint_eligible.sum()),'seeds':SEEDS,
         'same_population_across_conditions':True,'sampling_without_replacement':True,
         'contrast_count_equality_checked_every_seed':True,'primary_seed_ids_equal_previous_verified_pipeline':True,
         'windows':dict(zip(WINDOWS,[[-.25,-.05],[-.2,0],[-.1,0],[.05,.15]])),
         'paper_session_count_reason':'Not established. Exactly-10 boundary is a sensitivity, not a justified exclusion.',
         'published_source_mask_use':'Exact released neuron masks for population figures; independent discovery-only eligibility for kernel example selection.'}
(LOG/'population_validation.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2),flush=True)
