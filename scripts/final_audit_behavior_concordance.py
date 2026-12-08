"""Distinguish source first-onset labels from physical motion and final choice."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'data'/'processed'/'final_audit'
rows=[]
for folder in sorted(BASE.iterdir()):
    if not (folder/'trials.csv').exists():continue
    t=pd.read_csv(folder/'trials.csv');raw=ROOT/'data'/'original'/'sessions'/folder.name
    mv=np.load(raw/'wheelMoves.intervals.npy')
    overlap=np.array([np.any((mv[:,0]<s+.4)&(mv[:,1]>s-.05)) for s in t.stimulus])
    no=t.valid&t.initial_choice.eq(0);go=t.valid&t.initial_choice.isin([-1,1])
    ipsi=(t.contrast_left>0)&t.contrast_right.eq(0);contra=(t.contrast_right>0)&t.contrast_left.eq(0)
    initial_correct=(ipsi&t.initial_choice.eq(1))|(contra&t.initial_choice.eq(-1))
    unilateral=ipsi|contra
    passive=pd.read_csv(folder/'events.csv');passive=passive[passive.context.eq('Passive')]
    passive_overlap=np.array([np.any((mv[:,0]<s+.4)&(mv[:,1]>s-.05)) for s in passive.stimulus])
    rows.append({'session':folder.name,'included_trials':int(t.included.sum()),'valid_trials':int(t.valid.sum()),
      'source_NoGo_trials':int(no.sum()),'source_NoGo_with_interval_overlap':int((no&overlap).sum()),
      'source_Go_trials':int(go.sum()),'Go_final_choice_disagrees':int((go&t.initial_choice.ne(t.response_choice)).sum()),
      'positive_feedback_unilateral_Go':int((go&unilateral&t.feedback.eq(1)).sum()),
      'positive_feedback_initial_incorrect':int((go&unilateral&t.feedback.eq(1)&~initial_correct).sum()),
      'initial_correct_final_negative_feedback':int((go&initial_correct&t.feedback.ne(1)).sum()),
      'passive_events':len(passive),'passive_events_with_interval_overlap':int(passive_overlap.sum())})
assert len(rows)==39,'Behavior concordance requires all 39 sessions.'
f=pd.DataFrame(rows);f.to_csv(ROOT/'figures'/'final_audit'/'behavior_concordance.csv',index=False)
out={'totals':f.select_dtypes('number').sum().to_dict(),
     'interpretation':'Released first-onset conditions are preserved. Physical interval overlap and final registered choice are distinct diagnostics. Correct rasters require unilateral stimulus, initial movement in the correct direction and positive feedback; this stricter display conjunction is documented.'}
(ROOT/'logs'/'final_audit'/'behavior_concordance.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
