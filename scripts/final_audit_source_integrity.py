"""Rehash the source archive, used arrays, and code; compare published counts."""
from pathlib import Path
import hashlib,json,subprocess
import pandas as pd
from final_audit_provenance import verify_references
ROOT=Path(__file__).resolve().parents[1];LOG=ROOT/'logs'/'final_audit'
LOG.mkdir(parents=True,exist_ok=True)
(ROOT/'figures/final_audit').mkdir(parents=True,exist_ok=True)
def digest(path,kind='sha256'):
    h=hashlib.new(kind)
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
archive=ROOT/'data'/'original'/'spikeAndBehavioralData.zip'
md5=digest(archive,'md5');assert md5=='e7b684888dfdc350e5b6a4baf04221e0'
print('Archive MD5 independently rechecked.',flush=True)
manifest={}
for path in sorted((ROOT/'data'/'original'/'sessions').glob('*/*')):
    if path.is_file() and path.suffix in ['.npy','.tsv']:
        manifest[path.relative_to(ROOT).as_posix()]={'bytes':path.stat().st_size,'sha256':digest(path)}
for folder in [ROOT/'references'/'steinmetz-et-al-2019',ROOT/'resources'/'final_audit']:
    for path in folder.rglob('*'):
        if path.is_file() and '.git' not in path.parts and path.suffix in ['.m','.npy','.docx','.jpg']:
            manifest[path.relative_to(ROOT).as_posix()]={'bytes':path.stat().st_size,'sha256':digest(path)}
expected=json.loads((ROOT/'resources/input_sha256_manifest.json').read_text())
for name,item in expected.items():
    if name not in manifest or manifest[name]!=item:raise RuntimeError('Published/distributed input hash mismatch: '+name)
references=verify_references(ROOT)
(LOG/'source_sha256_manifest.json').write_text(json.dumps(manifest,indent=2))
published={'VISp':716,'LGd':498,'LP':438,'SUB':549,'VISpm':294,'ZI':161,'MOs':1062,'CP':566,'MRN':674,'SCm':661}
units=pd.concat([pd.read_csv(p) for p in (ROOT/'data'/'processed'/'final_audit').glob('*/units.csv')])
counts=units[units.author_included].groupby('region').size()
rows=[{'region':r,'paper_ED6a_full_model_neurons':n,'released_mask_all39_neurons':int(counts[r]),
       'difference':int(counts[r])-n,'difference_percent':100*(int(counts[r])-n)/n,
       'reference_asset':'EMS84617-supplement-Extended_Data_Fig_6.jpg; panel a printed titles',
       'comparison_scope':'All39 released source-mask units vs printed full-model count, not the matched population cohort'}
      for r,n in published.items()]
pd.DataFrame(rows).to_csv(ROOT/'figures'/'final_audit'/'unit_mask_vs_paper_counts.csv',index=False)
info={'archive_md5_rechecked':md5,'files_hashed':len(manifest),
      'author_repository_commit':references['steinmetz-et-al-2019']['commit'],
      'glmnet_repository_commit':references['glmnet_matlab']['commit'],
      'reference_verification':references,'input_hashes_compared_with_pinned_snapshot':len(expected),
      'printed_paper_neuron_counts_identical_to_released_masks':False,
      'interpretation':'Released inclusion vectors are verified as source files, but do not by themselves establish identical final paper unit membership. Regional count discrepancies are retained and quantified.'}
(LOG/'source_integrity.json').write_text(json.dumps(info,indent=2))
print(json.dumps(info,indent=2),flush=True)
