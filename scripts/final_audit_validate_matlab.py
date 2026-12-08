"""Independent numerical comparisons to native author MATLAB functions."""
import sys,json
from pathlib import Path
import numpy as np
from scipy import io
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from final_audit_core import covariance_basis,author_smooth,author_predictor,author_window
f=io.loadmat(ROOT/'logs'/'final_audit'/'matlab_reference_fixture.mat')
xs=[f['X1'],f['X2']];ys=[f['Y1'],f['Y2']]
cxx=np.cov(np.vstack(xs),rowvar=False)
cyx=np.vstack([(y-y.mean(0)).T@(x-x.mean(0))/(len(x)-1) for x,y in zip(xs,ys)])
b,s=covariance_basis(cxx,cyx,max_rank=5)
# Compare sign-invariant reconstructed regression coefficients.
k5=b@(cyx@b).T
rrr_error=float(np.max(np.abs(k5-f['K5'])))
smooth_error=float(np.max(np.abs(author_smooth(f['impulse'])-f['smoothImpulse'])))
events=[np.array([.503,1.207]),np.array([.653,1.407])]
pred=author_predictor(np.arange(400),events,[np.ones(2),np.array([1,-1])],[(-.05,.4),(-.25,.025)],[90,55]).toarray()
design_error=float(np.max(np.abs(pred-f['design'])))
print({'rrr_error':rrr_error,'smooth_error':smooth_error,'design_error':design_error})
assert rrr_error<1e-8 and smooth_error<1e-14 and design_error<1e-10
native_release=str(f['native_release'].ravel()[0]);assert native_release=='2024b'
out={'status':'passed','native_matlab_version':'R'+native_release,'native_matlab_full_version':str(f['native_version'].ravel()[0]),
     'rrr_rank5_max_abs_error':rrr_error,'smoothing_max_abs_error':smooth_error,
     'predictor_max_abs_error':design_error,
     'author_kernel_samples':len(author_window()),'smoothing_lookahead_ms':5,
     'glmnet_seconds_per_fit_after_warmup':float(f['ten_fit_seconds'].item()/10),
     'note':'The author even-length convolution has one bin of look-ahead. Rasters use unsmoothed spikes. Strictly causal smoothing is reported as a baseline sensitivity.'}
(ROOT/'logs'/'final_audit'/'matlab_equivalence.json').write_text(json.dumps(out,indent=2))
print(json.dumps(out,indent=2))
