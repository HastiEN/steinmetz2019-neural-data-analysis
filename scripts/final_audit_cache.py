"""Validate computational banks structurally and by hashes, not sentinel files."""
from pathlib import Path
import argparse,hashlib,json,shutil,time
import numpy as np
import pandas as pd
from scipy import io
from final_audit_preprocess import digest

ROOT=Path(__file__).resolve().parents[1]
BANK_FILES=['events.csv','population_units.csv','event_rates.npy','baseline_estimators.npz',
 'units.csv','kernel_bank.mat','trials.csv','discovery_metrics.npz','covariance.npz']
GROUPS=['Choice','Action','ContraVision','IpsiVision']

def bank_signature(raw):
    files=sorted(p for p in raw.iterdir() if p.suffix in ['.npy','.tsv'])
    ref=ROOT/'references/steinmetz-et-al-2019/behavior/inclusionData'
    files += [ref/'trials'/f'{raw.name}_has{x}.npy' for x in ['Left','Right','None']]
    files += [ref/'neurons'/f'{raw.name}_inclNeurons.npy',ROOT/'src/final_audit_core.py',
              ROOT/'scripts/final_audit_build_bank.py',ROOT/'scripts/final_audit_preprocess.py']
    return hashlib.sha256(''.join(digest(p) for p in files).encode()).hexdigest()

def check_bank(folder,signature=None,require_manifest=True):
    try:
        summary=json.loads((folder/'bank_summary.json').read_text())
        for name in BANK_FILES:
            if not (folder/name).is_file() or (folder/name).stat().st_size==0:raise ValueError('missing/empty '+name)
        t=pd.read_csv(folder/'trials.csv');u=pd.read_csv(folder/'units.csv');e=pd.read_csv(folder/'events.csv');pu=pd.read_csv(folder/'population_units.csv')
        assert summary['session']==folder.name and summary['population_units']==len(pu)
        assert summary['source_included_units']==int(u.author_included.sum())
        if summary.get('subject_filter_applied'):
            assert {'train_eligible_before_subject_filter','region_qualified_mice'}.issubset(u.columns)
        d=io.loadmat(folder/'kernel_bank.mat')
        for key in ['A','Y','trial_id','discovery','eval_full','eval_nested','cluster_ids','original_ids','regions','baseline','source_included','bins']:
            if key not in d:raise ValueError('missing MAT variable '+key)
        rows,n=d['Y'].shape
        assert d['A'].shape==(rows,651) and len(d['trial_id'].ravel())==rows
        assert np.array_equal(d['cluster_ids'].ravel(),u.loc[u.train_eligible,'cluster_id'])
        assert rows==summary['rows'] and n==summary['train_eligible_units']
        rates=np.load(folder/'event_rates.npy',mmap_mode='r',allow_pickle=False)
        assert rates.shape==(len(e),len(pu),160)
        with np.load(folder/'baseline_estimators.npz',allow_pickle=False) as b:
            for key in ['raw','author','strict']:assert b[key].shape==(len(e),4,len(pu))
            assert b['windows'].shape==(4,2) and len(b['time'])==160
        with np.load(folder/'discovery_metrics.npz',allow_pickle=False) as m:
            for key in ['baseline','trial','stim','movement','pre_move']:assert m[key].shape==(len(t),len(u))
        with np.load(folder/'covariance.npz',allow_pickle=False) as c:
            assert c['cyx'].shape==(n,651) and c['xtx'].shape==(651,651) and c['sx'].shape==(651,)
        if require_manifest:
            manifest=json.loads((folder/'bank_cache_manifest.json').read_text())
            if signature is not None:assert manifest['input_signature']==signature,'input/code signature changed'
            for name in BANK_FILES:assert manifest['files'][name]==digest(folder/name),'content changed: '+name
        return True,'complete'
    except Exception as exc:return False,f'{type(exc).__name__}: {exc}'

def seal_bank(folder,signature):
    ok,reason=check_bank(folder,require_manifest=False)
    if not ok:raise RuntimeError('Cannot mark incomplete bank complete: '+str(folder)+' '+reason)
    (folder/'bank_cache_manifest.json').write_text(json.dumps({'schema':1,'input_signature':signature,
        'files':{name:digest(folder/name) for name in BANK_FILES}},indent=2))

def invalidate_models(base,reason):
    files=sorted(base.glob('*/rrr_*.mat'))
    # Also invalidate the supplementary model, whose cohort/bases depend on banks.
    files += sorted((base/'late_vispm').rglob('*.mat')) if (base/'late_vispm').exists() else []
    if not files:return 0
    archive=ROOT/'work/final_audit_intermediate'/('invalidated_models_'+str(time.time_ns()))
    for p in files:
        target=archive/p.relative_to(base)
        if ROOT.resolve() not in target.resolve().parents or ROOT.resolve() not in p.resolve().parents:raise ValueError('Unsafe cache archive path')
        target.parent.mkdir(parents=True,exist_ok=True);shutil.move(str(p),str(target))
    archive.mkdir(parents=True,exist_ok=True);(archive/'reason.txt').write_text(reason)
    return len(files)

def phase_files(base,phase):
    folders=sorted(p.parent for p in base.glob('*/kernel_bank.mat'))
    if len(folders)!=39:raise RuntimeError(f'Expected 39 complete banks, found {len(folders)}')
    names={'full':['rrr_full.mat'],'exclude':[f'rrr_residual_{g}.mat' for g in GROUPS],
           'nested':[f'rrr_nested_{g}.mat' for g in GROUPS],'kernels':['rrr_kernels_full.mat']}[phase]
    return [p/name for p in folders for name in names]

def model_ok(path,phase):
    try:
        d=io.loadmat(path);ids=d['cluster_ids'].ravel();n=len(ids)
        expected=io.loadmat(path.parent/'kernel_bank.mat',variable_names=['cluster_ids','trial_id'])['cluster_ids'].ravel()
        assert set(ids).issubset(set(expected))
        keys={'full':['full_cv','full_score','full_rank','predictable','folds','uids'],
              'exclude':['R','Wno'],'nested':['nested_cv','nested_score','nested_rank','Wtest','selective','uids','folds'],
              'kernels':['K','Wfull','intercepts','baseline']}[phase]
        for k in keys:assert k in d and np.issubdtype(d[k].dtype,np.number) or k in d and d[k].dtype==bool
        for k in keys:assert np.isfinite(d[k]).all(),'non-finite model cache '+k
        if phase=='full':assert np.array_equal(ids,expected) and d['full_cv'].shape==(50,n)
        else:
            full=io.loadmat(path.parent/'rrr_full.mat')
            assert np.array_equal(ids,full['cluster_ids'].ravel()[full['predictable'].ravel().astype(bool)])
        if phase=='exclude':
            bank_rows=len(io.loadmat(path.parent/'kernel_bank.mat',variable_names=['trial_id'])['trial_id'].ravel())
            assert d['R'].shape==(bank_rows,n) and d['Wno'].shape[1]==n
        if phase=='nested':assert d['nested_cv'].shape[1]==n and d['Wtest'].shape[1]==n
        if phase=='kernels':assert d['K'].shape==(651,n) and d['Wfull'].shape==(200,n)
        return True
    except Exception:return False

def manage_phase(phase,seal=False,check_only=False):
    base=ROOT/'data/processed/final_audit';paths=phase_files(base,phase)
    dependencies={'full':['rrr_bases.mat'],'exclude':['rrr_exclusion_bases.mat'],
                  'nested':['rrr_residual_bases.mat'],'kernels':['rrr_bases.mat']}[phase]
    dep=[base/p for p in dependencies]+[ROOT/'scripts'/f'final_audit_rrr_phase{dict(full=1,exclude=2,nested=3,kernels=4)[phase]}.m']
    # MAT headers contain timestamps: signature the actual numerical dependency,
    # rather than timestamps from regenerated identical basis MAT files.
    h=hashlib.sha256()
    for p in dep:
        if p.suffix=='.mat':
            for k,v in sorted(io.loadmat(p).items()):
                if not k.startswith('__'):h.update(k.encode());h.update(np.asarray(v).tobytes())
        else:h.update(p.read_bytes())
    upstream={'exclude':'full','nested':'exclude','kernels':'full'}.get(phase)
    if upstream:h.update((base/f'cache_phase_{upstream}.json').read_bytes())
    signature=h.hexdigest();mp=base/f'cache_phase_{phase}.json'
    try:previous=json.loads(mp.read_text()) if mp.exists() else {}
    except (ValueError,OSError):previous={}
    if not seal:
        invalid=[p for p in paths if not model_ok(p,phase) or previous.get('dependency_signature')!=signature or previous.get('files',{}).get(p.relative_to(base).as_posix())!=digest(p)]
        if check_only:
            if invalid:raise RuntimeError(f'{phase}: {len(invalid)} missing/stale/corrupt native caches; run Resume.')
            return
        for p in invalid:
            if p.exists():p.unlink() # only a known individual derived MAT file
        (base/f'cache_plan_{phase}.json').write_text(json.dumps({'phase':phase,'validated_cached_outputs':len(paths)-len(invalid),
            'required_outputs_to_compute':len(invalid),'dependency_signature':signature},indent=2))
        print(f'{phase}: {len(paths)-len(invalid)} validated cached outputs; {len(invalid)} will be computed.')
    else:
        bad=[str(p) for p in paths if not model_ok(p,phase)]
        if bad:raise RuntimeError('Native stage incomplete/corrupt: '+str(bad[:5]))
        mp.write_text(json.dumps({'dependency_signature':signature,'files':{p.relative_to(base).as_posix():digest(p) for p in paths}},indent=2))
        print(f'{phase}: {len(paths)} complete native outputs sealed.')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['full','exclude','nested','kernels','banks']);parser.add_argument('--seal',action='store_true');args=parser.parse_args()
    if args.phase=='banks':
        folders=sorted(p.parent for p in (ROOT/'data/processed/final_audit').glob('*/bank_summary.json'))
        assert len(folders)==39,'All 39 banks are required.'
        bad=[(str(p),check_bank(p)[1]) for p in folders if not check_bank(p)[0]]
        if bad:raise RuntimeError('Incomplete computational banks: '+str(bad[:5]))
        print('All 39 computational banks validated.')
    else:manage_phase(args.phase,args.seal)
