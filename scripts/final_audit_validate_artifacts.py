"""Final cross-artifact identity, raw raster and independent CDF-rate audit."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import io
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from final_audit_core import author_window,unit_table,DT
BASE=ROOT/'data'/'processed'/'final_audit';OUT=ROOT/'figures'/'final_audit';LOG=ROOT/'logs'/'final_audit'
manifest=json.loads((LOG/'final_panel_manifest.json').read_text());final=manifest['final_examples']
table=pd.read_csv(OUT/'example_neurons.csv');evaluation=pd.read_csv(OUT/'heldout_model_validation.csv')
assert len(table)==11
identity=[]
for r in final:
    raw=ROOT/'data'/'original'/'sessions'/r['session'];cid=int(r['cluster_id']);units=unit_table(raw)
    assert int(units.iloc[cid].original_id)==int(r['original_id'])
    assert units.iloc[cid].region==r['region']
    match=table[table.panel.eq(r['panel'])&table.session.eq(r['session'])&table.cluster_id.eq(cid)]
    assert len(match)==1 and int(match.iloc[0].original_id)==int(r['original_id'])
    if r['panel']=='figure_4e':assert r['formal_choice_criterion'] and r['Choice_cv_ev']>.02
    identity.append({'panel':r['panel'],'region':r['region'],'session':r['session'],'cluster_id':cid,'original_id':int(r['original_id'])})
max_marker_error=0.;raster_rows=0
for suffix in ['', '_SUB767_alternative']:
    audit=pd.read_csv(OUT/f'raster_event_audit{suffix}.csv')
    for (s,cid),group in audit.groupby(['session','cluster_id']):
        raw=ROOT/'data'/'original'/'sessions'/s
        st=np.load(raw/'spikes.times.npy').reshape(-1);cl=np.load(raw/'spikes.clusters.npy').reshape(-1);spikes=st[cl==cid]
        t=pd.read_csv(BASE/s/'trials.csv');p=pd.read_csv(BASE/s/'events.csv');p=p[p.context.eq('Passive')].set_index('trial_id')
        for _,r in group.iterrows():
            row=t.iloc[int(r.trial_id)] if r.context=='Task' else p.loc[int(r.trial_id)]
            anchor=float(row['movement' if r.alignment=='movement' else 'stimulus'])
            assert abs(anchor-r.anchor_timestamp)<1e-8
            limits=np.array([-.4,.2] if r.alignment=='movement' else [-.2,.4])
            expected=np.diff(np.searchsorted(spikes,anchor+limits,side='left'))[0]
            assert expected==r.spike_count_in_window
            if r.context=='Task' and np.isfinite(row.movement):
                marker=float(row.stimulus-anchor if r.alignment=='movement' else row.movement-anchor)
                err=abs(marker-r.other_event_relative_time);max_marker_error=max(max_marker_error,err);assert err<1e-8
                assert .125<row.reaction_time<.4
            else:assert pd.isna(r.other_event_relative_time)
            raster_rows+=1
        for ri,g in group.groupby('condition_row'):
            g=g.sort_values('plotted_row');assert np.array_equal(g.plotted_row,np.arange(len(g)))
            if int(ri) in [0,1,6,7]:
                rt=t.iloc[g.trial_id.astype(int)].reaction_time.to_numpy();assert np.all(np.diff(rt)>=-1e-12)
            else:assert np.all(np.diff(g.trial_id)>=0)
curves=np.load(OUT/'figure_4e_curves.npz');tm=curves['time'];max_mean_error=0.;max_sem_error=0.
for r in final:
    if r['panel']!='figure_4e':continue
    s=r['session'];cid=int(r['cluster_id']);raw=ROOT/'data'/'original'/'sessions'/s
    st=np.load(raw/'spikes.times.npy').reshape(-1);cl=np.load(raw/'spikes.clusters.npy').reshape(-1);spikes=st[cl==cid]
    t=pd.read_csv(BASE/s/'trials.csv');t=t[t.valid&t.initial_choice.isin([-1,1])&t.trial_id.mod(2).eq(0)]
    for sign,label in [(-1,'Contra'),(1,'Ipsi')]:
        rows=[]
        for event in t.loc[t.initial_choice.eq(sign),'movement']:
            g0=int(np.floor((event-.5)/DT));g1=int(np.ceil((event+.2)/DT))
            # Independent CDF differences, not the pipeline's histogram function.
            edges=np.arange(g0,g1+2)*DT
            counts=np.diff(np.searchsorted(spikes,edges,side='right'))/DT
            w=author_window();smooth=np.convolve(counts,w,mode='full')[len(w)//2:len(w)//2+len(counts)]
            row=np.interp(event+tm,(np.arange(g0,g1+1)+.5)*DT,smooth);rows.append(row)
        a=np.asarray(rows);m=a.mean(0);sem=a.std(0,ddof=1)/np.sqrt(len(a))
        mean_error=float(np.max(abs(m-curves[f'{s}__{cid}__{label}__mean'])))
        sem_error=float(np.max(abs(sem-curves[f'{s}__{cid}__{label}__sem'])))
        max_mean_error=max(max_mean_error,mean_error);max_sem_error=max(max_sem_error,sem_error)
        assert mean_error<1e-4 and sem_error<1e-4,(s,cid,label,mean_error,sem_error)
f4=evaluation[evaluation.final_panel.eq('figure_4e')]
assert len(f4)==8 and f4.heldout_Choice_above_2pct.sum()==7
assert not bool(f4[f4.cluster_id.eq(1217)].iloc[0].heldout_Choice_above_2pct)
assert manifest['figure4_selection_unchanged_after_evaluation']
path=pd.read_csv(OUT/'lambda_path_sensitivity.csv')
path_delta=float((path.Choice_direct_EV-path.Choice_path_EV).abs().max())
assert ((path.Choice_direct_EV>.02)==(path.Choice_path_EV>.02)).all()
summary={'status':'passed','selected_identity_checks':identity,'raw_raster_rows_checked':raster_rows,
         'max_marker_time_error_s':max_marker_error,'independent_CDF_curve_mean_max_error':max_mean_error,
         'independent_CDF_curve_SEM_max_error':max_sem_error,'figure4_discovery_qualified':8,'figure4_evaluation_confirmed':7,
         'figure4_evaluation_failures':[{'session':'Hench_2017-06-18','cluster_id':1217,'heldout_Choice_ev':float(f4[f4.cluster_id.eq(1217)].iloc[0].heldout_Choice_ev)}],
         'figure4_evaluation_did_not_change_identities':True,'lambda_path_Choice_EV_max_difference':path_delta,
         'lambda_path_classifications_unchanged_for_checked_cells':True,
         'SUB_decision':'Retain594;767 alternative not established as scientifically superior',
         'VISpm_decision':'1145;late-window Action model supports the post-movement phenotype',
         'not_claimed':['exact final paper session/unit membership','original example cell recovery','original random matching draws',
                        'paper-wide .33% false-positive calibration','original nested ANOVA','prospective blinding','causality']}
(LOG/'final_artifact_validation.json').write_text(json.dumps(summary,indent=2))
source=json.loads((LOG/'source_integrity.json').read_text());numeric=json.loads((LOG/'numerical_invariants.json').read_text())
population=json.loads((LOG/'population_validation.json').read_text());heldout=json.loads((LOG/'heldout_validation.json').read_text())
full_results=pd.read_csv(BASE/'full_model_results.csv')
aggregate={'status':'scientific_analysis_completed_with_explicit_limits','raw_sessions':39,'mice':10,
           'train_only_eligible_units':len(full_results),'full_model_CV_predictable_units':int(full_results.full_model_predictable.sum()),
           'original_kernel_model':{'Vision_bins_each':90,'Vision_groups':6,'Action_bins':55,'Choice_bins':55,'bin_s':.005,
               'full_basis_fit_components':200,'full_CV_prefix_ranks':50,'exclusion_components':75,'residual_components':18,
               'full_folds':5,'nested_folds':10,'elastic_net_alpha':.5,'lambda':.5,
               'shared_basis_inner_CV':'not crossvalidated within odd trials, following author approach; even trials excluded'},
           'supplementary_VISpm_model':{'Action_Choice_window_s':[-.25,.15],'evaluation_window':'post-movement to +150ms, capped at stimulus+400ms','not_original_model':True},
           'source_integrity':source,'numerical_checks':{k:v for k,v in numeric.items() if k!='session_checks'},
           'population_checks':population,'artifact_checks':summary}
(LOG/'audit_summary.json').write_text(json.dumps(aggregate,indent=2))
print(json.dumps({k:v for k,v in summary.items() if k!='selected_identity_checks'},indent=2))
