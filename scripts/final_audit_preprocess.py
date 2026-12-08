"""Create final trial tables directly from ALF arrays and released author masks.

No historical processed directory is read. The legacy_* columns are recomputed
raw diagnostics retained for table compatibility, never final inclusion rules.
"""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
RAW_NAMES=['trials.visualStim_times.npy','trials.visualStim_contrastLeft.npy','trials.visualStim_contrastRight.npy',
 'trials.included.npy','trials.response_choice.npy','trials.feedbackType.npy','trials.feedback_times.npy',
 'wheelMoves.intervals.npy','wheelMoves.type.npy']

def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def preprocess_session(path,root=ROOT):
    path=Path(path);root=Path(root)
    ref=root/'references/steinmetz-et-al-2019/behavior/inclusionData/trials'
    inputs=[path/name for name in RAW_NAMES]+[ref/f'{path.name}_has{x}.npy' for x in ['Left','Right','None']]
    signature=hashlib.sha256(''.join(digest(p) for p in inputs+[Path(__file__)]).encode()).hexdigest()
    dest=root/'data/processed/final_audit_preprocessing'/path.name;dest.mkdir(parents=True,exist_ok=True)
    table=dest/'trials.csv';meta=dest/'preprocessing.json'
    if table.exists() and meta.exists():
        try:
            prior=json.loads(meta.read_text())
            if prior['input_signature']==signature and prior['table_sha256']==digest(table):return table
        except (ValueError,KeyError,OSError):pass
    def a(name):return np.load(path/name,allow_pickle=False).reshape(-1)
    t=a('trials.visualStim_times.npy');included=a('trials.included.npy').astype(bool)
    moves=np.load(path/'wheelMoves.intervals.npy',allow_pickle=False);typ=a('wheelMoves.type.npy').astype(int)
    old_direction=np.full(len(t),99,dtype=int);old_move=np.full(len(t),np.nan)
    for j,event in enumerate(t):
        ix=np.flatnonzero((moves[:,0]<event+.4)&(moves[:,1]>event-.05))
        if not len(ix):old_direction[j]=0
        else:
            first=ix[0];rt=moves[first,0]-event
            if .125<=rt<=.4 and typ[first] in (1,2):
                old_direction[j]=1 if typ[first]==1 else -1;old_move[j]=moves[first,0]
    old_valid=included&np.isfinite(t)&(old_direction!=99)
    frame=pd.DataFrame({'trial_id':np.arange(len(t)),'stimulus':t,
        'contrast_left':a('trials.visualStim_contrastLeft.npy'),'contrast_right':a('trials.visualStim_contrastRight.npy'),
        'included':included,'valid':old_valid,'initial_choice':old_direction,'movement':old_move,
        'response_choice':a('trials.response_choice.npy').astype(int),'feedback':a('trials.feedbackType.npy').astype(int)})
    frame['reaction_time']=frame.movement-frame.stimulus
    masks={x:np.load(ref/f'{path.name}_has{x}.npy',allow_pickle=False).reshape(-1).astype(bool) for x in ['Left','Right','None']}
    assert all(len(v)==len(t) for v in masks.values()) and not np.any(sum(masks.values())>1)
    frame['legacy_valid']=old_valid;frame['legacy_initial_choice']=old_direction
    direction=np.full(len(t),99,dtype=int)
    for label,sign in [('Left',1),('Right',-1),('None',0)]:
        direction[masks[label]]=sign;frame[f'author_has{label}']=masks[label]
    frame['initial_choice']=direction;frame['valid']=included&(direction!=99);frame['movement']=np.nan
    feedback=a('trials.feedback_times.npy')
    for j in np.flatnonzero(frame.valid.to_numpy()&(direction!=0)):
        event=t[j];first=np.searchsorted(moves[:,0],event-.1,side='right')
        wanted=1 if direction[j]==1 else 2
        if first>=len(moves) or not (event+.125<moves[first,0]<event+.4 and moves[first,0]<feedback[j] and typ[first]==wanted):
            raise ValueError(f'Raw first movement disagrees with released flag: {path.name}:{j}')
        frame.loc[j,'movement']=moves[first,0]
    frame['reaction_time']=frame.movement-frame.stimulus
    frame.to_csv(table,index=False)
    meta.write_text(json.dumps({'session':path.name,'rows':len(frame),'valid':int(frame.valid.sum()),
        'input_signature':signature,'table_sha256':digest(table),'inputs':'raw ALF trial/wheel arrays plus released Left/Right/None masks'},indent=2))
    return table

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--session');args=parser.parse_args()
    sessions=sorted(p for p in (ROOT/'data/original/sessions').iterdir() if (p/'spikes.times.npy').is_file())
    if args.session:sessions=[p for p in sessions if p.name==args.session]
    if not sessions:raise FileNotFoundError('No requested raw sessions. Restore/extract the official dataset first.')
    if not args.session:assert len(sessions)==39,'The published dataset must contain all 39 sessions.'
    for path in sessions:print(preprocess_session(path),flush=True)
