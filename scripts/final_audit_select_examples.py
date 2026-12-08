"""Lock examples using discovery trials only; never inspect evaluation responses."""
import sys,json,hashlib,warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import io,stats
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from final_audit_core import MOVE_LAGS,VISUAL_LAGS
BASE=ROOT/'data'/'processed'/'final_audit';OUT=ROOT/'figures'/'final_audit';LOG=ROOT/'logs'/'final_audit'
groups=['Choice','Action','ContraVision','IpsiVision'];records=[]
pre=(MOVE_LAGS>=-.1-1e-10)&(MOVE_LAGS<0-1e-10)
visual=(VISUAL_LAGS>=.05-1e-10)&(VISUAL_LAGS<.15-1e-10)
folders=sorted(p.parent for p in BASE.glob('*/kernel_bank.mat'))
assert len(folders)==39 and all((p/'rrr_kernels_full.mat').exists() for p in folders)
for folder in folders:
    units=pd.read_csv(folder/'units.csv');t=pd.read_csv(folder/'trials.csv');full=io.loadmat(folder/'rrr_full.mat')
    ids=full['cluster_ids'].reshape(-1).astype(int);frame=units.iloc[ids].copy()
    frame['full_cv_ev']=full['full_score'].reshape(-1);frame['full_rank']=full['full_rank'].reshape(-1)
    for name in groups:
        nested=io.loadmat(folder/f'rrr_nested_{name}.mat')
        score=dict(zip(nested['cluster_ids'].reshape(-1).astype(int),nested['nested_score'].reshape(-1)))
        frame[f'{name}_cv_ev']=frame.cluster_id.map(score)
    kernels=io.loadmat(folder/'rrr_kernels_full.mat');K=kernels['K'];kids=kernels['cluster_ids'].reshape(-1).astype(int)
    km={int(cid):j for j,cid in enumerate(kids)}
    for key in ['model_contra_change','model_ipsi_change','model_contra_onset','model_ipsi_onset','visual_contra_high','visual_ipsi_high']:frame[key]=np.nan
    for i,r in frame.iterrows():
        if int(r.cluster_id) not in km:continue
        k=K[:,km[int(r.cluster_id)]];action=k[540:595];choice=k[595:650]
        frame.loc[i,'model_contra_change']=np.mean((action-choice)[pre])
        frame.loc[i,'model_ipsi_change']=np.mean((action+choice)[pre])
        at_zero=int(np.argmin(abs(MOVE_LAGS)))
        frame.loc[i,'model_contra_onset']=(action-choice)[at_zero]
        frame.loc[i,'model_ipsi_onset']=(action+choice)[at_zero]
        frame.loc[i,'visual_contra_high']=np.mean(k[450:540][visual])
        frame.loc[i,'visual_ipsi_high']=np.mean(k[180:270][visual])
    discovery=t.valid&(t.trial_id%2==1);contra=discovery&t.initial_choice.eq(-1);ipsi=discovery&t.initial_choice.eq(1)
    m=np.load(folder/'discovery_metrics.npz')
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for label,mask in [('contra',contra),('ipsi',ipsi)]:
            delta=m['pre_move'][mask][:,ids]-m['baseline'][mask][:,ids]
            frame[f'p_discovery_increase_{label}']=stats.wilcoxon(delta,axis=0,alternative='greater',method='asymptotic').pvalue
    c=(t.contrast_right>0)&t.contrast_left.eq(0);ip=(t.contrast_left>0)&t.contrast_right.eq(0)
    counts=[int((t.valid&c&t.initial_choice.eq(-1)&t.feedback.eq(1)).sum()),
            int((t.valid&ip&t.initial_choice.eq(1)&t.feedback.eq(1)).sum()),
            int((t.valid&c&t.initial_choice.eq(0)).sum()),int((t.valid&ip&t.initial_choice.eq(0)).sum())]
    frame['raster_n_correct_contra']=counts[0];frame['raster_n_correct_ipsi']=counts[1]
    frame['raster_n_miss_contra']=counts[2];frame['raster_n_miss_ipsi']=counts[3]
    frame['n_discovery_contra']=int(contra.sum());frame['n_discovery_ipsi']=int(ipsi.sum())
    records.append(frame)
table=pd.concat(records,ignore_index=True)
late_base=BASE/'late_vispm';late_raw=pd.read_csv(late_base/'late_raw_discovery.csv')
late_rows=[];late_times=-.25+np.arange(80)*.005;late_window=(late_times>=.02-1e-10)&(late_times<.1-1e-10)
for folder in sorted(p.parent for p in late_base.glob('*/full.mat')):
    full=io.loadmat(folder/'full.mat');K=full['K'];ids=full['cluster_ids'].ravel().astype(int)
    scores={g:io.loadmat(folder/f'nested_{g}.mat') for g in ['Action','Choice']}
    smap={g:dict(zip(d['cluster_ids'].ravel().astype(int),d['score'].ravel())) for g,d in scores.items()}
    for j,cid in enumerate(ids):
        action=K[540:620,j];choice=K[620:700,j]
        late_rows.append({'session':folder.name,'cluster_id':cid,'late_full_cv_ev':float(full['score'].ravel()[j]),
            'late_Action_cv_ev':float(smap['Action'].get(cid,np.nan)),'late_Choice_cv_ev':float(smap['Choice'].get(cid,np.nan)),
            'late_model_contra':float(np.mean((action-choice)[late_window])),
            'late_model_ipsi':float(np.mean((action+choice)[late_window]))})
late=pd.DataFrame(late_rows).merge(late_raw,on=['session','cluster_id'])
late.to_csv(OUT/'VISpm_late_model_results.csv',index=False)
table=table.merge(late.drop(columns=['original_id']),on=['session','cluster_id'],how='left')
table['formal_choice_criterion']=(table.full_cv_ev>=.02)&(table.Choice_cv_ev>.02)
table['bilateral_discovery']=(table.discovery_contra_change>0)&(table.discovery_ipsi_change>0)&(table.model_contra_onset>0)&(table.model_ipsi_onset>0)&(table.p_discovery_increase_contra<.05)&(table.p_discovery_increase_ipsi<.05)
table['direction_preference']=np.sign(table.model_contra_onset-table.model_ipsi_onset)
table['raster_count_ok']=table[['raster_n_correct_contra','raster_n_correct_ipsi','raster_n_miss_contra','raster_n_miss_ipsi']].min(axis=1)>=3
table['both_choices_sufficient']=(table.n_discovery_contra>=10)&(table.n_discovery_ipsi>=10)
table['SUB_role']=(table.region.eq('SUB')&(table.Action_cv_ev>.02)&(table.Choice_cv_ev<=.02)&(table.ContraVision_cv_ev<=.02)&(table.IpsiVision_cv_ev<=.02)&table.bilateral_discovery&table.raster_count_ok)
table['VISpm_role']=(table.region.eq('VISpm')&(table.ContraVision_cv_ev>.02)&(table.Choice_cv_ev<=.02)&table.raster_count_ok&(table.visual_contra_high>0)&(table.visual_contra_high>table.visual_ipsi_high)&(table.late_full_cv_ev>=.02)&(table.late_Action_cv_ev>.02)&(table.late_Choice_cv_ev<=.02)&(table.late_model_contra>0)&(table.late_model_ipsi>0)&(table.late_p_contra_increase<.05)&(table.late_p_ipsi_increase<.05)&(table.late_n_contra>=8)&(table.late_n_ipsi>=8))
table['ZI_role']=(table.region.eq('ZI')&table.formal_choice_criterion&table.raster_count_ok&(table.model_contra_change>0)&(table.model_ipsi_change<=.25*table.model_contra_change)&(table.ContraVision_cv_ev<=.02)&(table.IpsiVision_cv_ev<=.02))
table.to_csv(OUT/'neuron_selection_all_discovery.csv',index=False)
specified=[('SUB','Moniz_2017-05-15',594),('SUB','Forssmann_2017-11-02',767),
           ('VISpm','Cori_2016-12-17',1097),('VISpm','Cori_2016-12-17',1145),
           ('ZI','Richards_2017-11-01',791),('CP','Radnitz_2017-01-12',1025)]
specified_table=table[[any((r.region,r.session,int(r.cluster_id))==x for x in specified) for _,r in table.iterrows()]]
specified_table.to_csv(OUT/'requested_neuron_reevaluation.csv',index=False)
selected=[];failures=[]
for slot,region in enumerate(['SUB','VISpm','ZI']):
    pool=table[table[f'{region}_role']&table.both_choices_sufficient].copy()
    if region=='SUB':
        alt=pool[pool.session.eq('Forssmann_2017-11-02')&pool.cluster_id.eq(767)]
        if len(alt):pool=alt
        metric='Action_cv_ev'
    elif region=='VISpm':
        pool['joint_score']=np.minimum(pool.late_Action_cv_ev,pool.ContraVision_cv_ev);metric='joint_score'
    else:metric='Choice_cv_ev'
    if len(pool):
        r=pool.sort_values([metric,'session','cluster_id'],ascending=[False,True,True]).iloc[0].to_dict()
        r['panel']='figure_2abc';r['role']=region;r['slot']=slot;selected.append(r)
    else:failures.append({'panel':'figure_2abc','role':region,'slot':slot,'reason':'No neuron met all declared discovery criteria; no forced fallback.'})
used=set()
for slot,(region,pref) in enumerate([('MRN',1),('MRN',1),('SCm',1),('SCm',1),('MOs',1),('MOs',-1),('CP',1),('CP',-1)]):
    pool=table[table.region.eq(region)&table.formal_choice_criterion&table.both_choices_sufficient&table.direction_preference.eq(pref)].copy()
    if region in ['MOs','CP']:pool=pool[pool.bilateral_discovery]
    pool=pool[[f'{r.session}:{int(r.cluster_id)}' not in used for _,r in pool.iterrows()]]
    if not len(pool):
        failures.append({'panel':'figure_4e','role':f'{region}_{pref}','slot':slot,'reason':'No formally qualified neuron with the required discovery response pattern.'});continue
    r=pool.sort_values(['Choice_cv_ev','session','cluster_id'],ascending=[False,True,True]).iloc[0].to_dict()
    used.add(f"{r['session']}:{int(r['cluster_id'])}");r['panel']='figure_4e';r['role']=f'{region}_{pref}';r['slot']=slot;selected.append(r)
for r in selected:
    for key,value in list(r.items()):
        if isinstance(value,(np.integer,np.floating)):r[key]=value.item()
        if isinstance(r[key],float) and not np.isfinite(r[key]):r[key]=None
payload={'selection_trials':'odd zero-based task IDs only','evaluation_trials':'even task IDs reserved',
         'selection_revision':2,
         'criterion_revision_reason':'VISpm Figure 2 movement responses are late, outside the original +25ms kernel domain, so a separate +150ms supplementary model is used. Forebrain bilateral motor contributions are evaluated at movement onset, consistent with Figure 4f/g, rather than a -100ms mean.',
         'source_unit_mask_used_to_rank':False,'regional_eligibility':'>=13 quality/rate-qualified cells per session; >=2 mice',
         'formal_criterion':'full model CV EV >=.02 AND nested Choice residual CV EV >.02',
         'selected':selected,'unfilled_roles':failures,'evaluation_responses_used_by_selection_code':False,
         'historical_figures_previously_viewed':True,
         'independence_scope':'Model fitting, basis learning and deterministic new ranking use odd trials only. Legacy even-trial figures had previously been viewed; this is an exploratory audit, not a prospectively blinded validation study.'}
encoded=json.dumps(payload,indent=2,allow_nan=False)
frozen=json.loads((ROOT/'reference_results/example_selection_locked.json').read_text())
identity=lambda rows:[(r['panel'],r['session'],int(r['cluster_id'])) for r in rows]
if identity(payload['selected'])!=identity(frozen['selected']):
    raise RuntimeError('Discovery ranking changed frozen selections. No new identities will be silently substituted; investigate numerical/input differences.')
prior=LOG/'example_selection_locked.json'
if prior.exists() and not (LOG/'example_selection_pre_late_window.json').exists():
    (LOG/'example_selection_pre_late_window.json').write_bytes(prior.read_bytes())
(LOG/'example_selection_locked.json').write_text(encoded,encoding='utf-8',newline='\n')
(LOG/'example_selection_lock_sha256.txt').write_text(hashlib.sha256((LOG/'example_selection_locked.json').read_bytes()).hexdigest())
pd.DataFrame(selected).to_csv(OUT/'example_neurons.csv',index=False)
print(pd.DataFrame(selected)[['panel','region','session','cluster_id','Choice_cv_ev','Action_cv_ev','ContraVision_cv_ev']].to_string(index=False))
print('Unfilled roles:',failures)
