"""Runtime paths only; no scientific parameters or model calculations."""
import os
import shutil
from pathlib import Path

def matlab_executable():
    configured=os.environ.get('IPM_MATLAB')
    if configured:
        candidate=shutil.which(configured) or configured
        if not Path(candidate).is_file():
            raise FileNotFoundError('IPM_MATLAB does not identify a MATLAB executable: '+configured)
        return str(candidate)
    discovered=shutil.which('matlab')
    if discovered:return discovered
    fallback=Path('C:/Program Files/MATLAB/R2024b/bin/matlab.exe')
    if fallback.is_file():return str(fallback)
    raise FileNotFoundError('Set IPM_MATLAB to your MATLAB executable or add matlab to PATH.')

def matlab_command(root,expression):
    scripts=(Path(root)/'scripts').resolve().as_posix().replace("'","''")
    return [matlab_executable(),'-batch',f"addpath('{scripts}'); {expression}"]

# This exact setup is shared by all three active notebooks.
NOTEBOOK_SETUP = '''from pathlib import Path
import os,json,hashlib,sys
import numpy as np
import pandas as pd
from IPython.display import display,Image
configured=os.environ.get('IPM_PROJECT_ROOT')
if configured:
    ROOT=Path(configured).expanduser().resolve()
else:
    candidates=[Path.cwd().resolve(),*Path.cwd().resolve().parents]
    ROOT=next((p for p in candidates if (p/'src'/'final_audit_core.py').is_file() and (p/'logs'/'final_audit'/'audit_summary.json').is_file()),None)
    if ROOT is None:raise FileNotFoundError('Open from the extracted project directory, or set IPM_PROJECT_ROOT.')
BASE=ROOT/'data'/'processed'/'final_audit'
FIG=ROOT/'figures'/'final_audit'
LOG=ROOT/'logs'/'final_audit'
RAW=ROOT/'data'/'original'/'sessions'
RAW_AVAILABLE=(RAW/'Cori_2016-12-17'/'spikes.times.npy').is_file()
RUN_MODE='full local data' if RAW_AVAILABLE else 'review bundle (raw checks explicitly skipped)'
sys.path.insert(0,str(ROOT/'src'))
pd.set_option('display.max_rows',35)
pd.set_option('display.max_columns',15)
audit=json.loads((LOG/'audit_summary.json').read_text())
panel_hash=hashlib.sha256((LOG/'final_panel_manifest.json').read_bytes()).hexdigest()
print('Project root:',ROOT)
print('Execution mode:',RUN_MODE)
print('Analysis profile: final_scientific_audit')
print('Final panel manifest SHA256:',panel_hash)
'''
