"""Transparent final panel decisions; Figure 4 selections remain immutable."""
from pathlib import Path
import json,hashlib
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];LOG=ROOT/'logs'/'final_audit';OUT=ROOT/'figures'/'final_audit'
lock=(LOG/'example_selection_locked.json').read_bytes();payload=json.loads(lock)
assert hashlib.sha256(lock).hexdigest()==(LOG/'example_selection_lock_sha256.txt').read_text()
table=pd.read_csv(OUT/'neuron_selection_all_discovery.csv');evaluation=pd.read_csv(OUT/'heldout_model_validation.csv')
final=[]
for r0 in payload['selected']:
    r=dict(r0)
    if r['panel']=='figure_2abc' and r['region']=='SUB':
        # The user specified replacement only if 767 better represented the
        # biological finding. Greater displayed n alone did not establish that.
        old=table[table.session.eq('Moniz_2017-05-15')&table.cluster_id.eq(594)].iloc[0].to_dict()
        old.update({'panel':'figure_2abc','role':'SUB','slot':0,
                    'selection_scope':'Existing example retained after explicit 594-versus-767 phenotype review; qualitative Figure 2, not independent post-selection confirmation.'})
        r=old
    else:r['selection_scope']='Discovery-only locked selection; evaluation did not change identity.'
    if r['panel']=='figure_4e':
        e=evaluation[evaluation.session.eq(r['session'])&evaluation.cluster_id.eq(int(r['cluster_id']))].iloc[0]
        r['heldout_choice_confirmed']=bool(e.heldout_Choice_above_2pct)
        r['validation_label']='Confirmed above 2% on even trials' if bool(e.heldout_Choice_above_2pct) else 'NOT CONFIRMED on even trials; retained as validation failure'
    for k,v in list(r.items()):
        if isinstance(v,float) and not pd.notna(v):r[k]=None
    final.append(r)
before=[(x['session'],x['cluster_id']) for x in payload['selected'] if x['panel']=='figure_4e']
after=[(x['session'],x['cluster_id']) for x in final if x['panel']=='figure_4e'];assert before==after
decisions=[
 {'case':'SUB 594 versus 767','decision':'Retain 594; show 767 as an evaluated alternative',
  'reason':'767 has more Correct contra trials (23 versus 5), but unique Action EV falls from 5.03% discovery to 0.55% evaluation; 594 has 7.65%/8.23%. 767 also has an uncertain/small-sample Miss visual response. Greater n did not establish a cleaner nonvisual Action phenotype.'},
 {'case':'VISpm 1097 versus 1145 and other eligible cells','decision':'Select 1145',
  'reason':'1145 passes the original contra-Vision criterion and the supplementary late Action criterion (11.04% discovery, 11.18% evaluation), with no detected late Choice contribution. 1097 late Action is 0%. The late model is explicitly outside the original pre-movement kernel specification.'},
 {'case':'ZI 791','decision':'Retain 791','reason':'Choice residual EV 15.95% discovery, 5.31% evaluation; raw contralateral movement response is large and ipsilateral response weak.'},
 {'case':'CP 1025','decision':'Reject as a validated bilateral Choice example','reason':'Choice EV 1.04% discovery, 1.62% evaluation, below the 2% criterion; contralateral raw activity is suppressed.'},
 {'case':'CP 1217','decision':'Keep its frozen Figure 4 slot explicitly marked NOT CONFIRMED',
  'reason':'It passed discovery Choice criterion (2.92%) but evaluation Choice EV is -0.56%. It is not counted among the seven confirmed examples and is not replaced after viewing evaluation data.'}]
pd.DataFrame(decisions).to_csv(OUT/'panel_decisions.csv',index=False)
pd.DataFrame(final).to_csv(OUT/'example_neurons.csv',index=False)
out={'source_discovery_lock_sha256':hashlib.sha256(lock).hexdigest(),'final_examples':final,'decisions':decisions,
     'figure4_selection_unchanged_after_evaluation':True,'figure2_selection_scope':'Comparative qualitative phenotype audit; SUB retains the existing example after the conditional replacement test failed.'}
(LOG/'final_panel_manifest.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf-8',newline='\n')
mapping={(r['session'],int(r['cluster_id'])):r['panel'] for r in final}
evaluation['final_panel']=[mapping.get((s,int(c)),'evaluated_alternative') for s,c in zip(evaluation.session,evaluation.cluster_id)]
evaluation.to_csv(OUT/'heldout_model_validation.csv',index=False)
print('Final panels:',[(r['panel'],r['region'],r['session'],int(r['cluster_id'])) for r in final])
print('Figure 4 locked identities unchanged; 7/8 evaluation-confirmed.')
