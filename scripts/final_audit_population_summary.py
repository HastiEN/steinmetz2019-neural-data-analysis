"""Summarize population robustness and image-derived original ED6b curves."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from PIL import Image

ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'figures'/'final_audit';LOG=ROOT/'logs'/'final_audit'
baseline=pd.read_csv(OUT/'baseline_seed_sensitivity.csv')
mouse=pd.read_csv(OUT/'baseline_mouse_means.csv')
rows=[]
for (policy,region,win),g in mouse.groupby(['policy','region','window']):
    pivot=g.pivot(index='mouse',columns='condition',values='raw')
    for a,b in [('Miss','Passive'),('Go','Miss'),('Go','Passive')]:
        delta=(pivot[a]-pivot[b]).dropna().to_numpy();rng=np.random.default_rng(20261208)
        boot=delta[rng.integers(len(delta),size=(10000,len(delta)))].mean(axis=1)
        rows.append({'policy':policy,'region':region,'window':win,'comparison':f'{a}-{b}',
                     'mice':len(delta),'equal_mouse_mean_difference':delta.mean(),
                     'bootstrap_low':np.quantile(boot,.025),'bootstrap_high':np.quantile(boot,.975)})
pd.DataFrame(rows).to_csv(OUT/'mouse_cluster_bootstrap.csv',index=False)
primary=baseline[baseline.policy.eq('primary')].copy()
ordering=[]
for (policy,region,win),g in baseline.groupby(['policy','region','window']):
    p=g.pivot(index='seed',columns='condition',values='raw')
    ordering.append({'policy':policy,'region':region,'window':win,
                     'seeds':len(p),'fraction_passive_above_miss':float((p.Passive>p.Miss).mean()),
                     'fraction_go_above_miss':float((p.Go>p.Miss).mean()),
                     'Miss_minus_Passive_min':float((p.Miss-p.Passive).min()),
                     'Miss_minus_Passive_max':float((p.Miss-p.Passive).max())})
pd.DataFrame(ordering).to_csv(OUT/'seed_direction_robustness.csv',index=False)

# Coordinates calibrated from printed x ticks (0,.1,.2 s), y=0 and y=5 ticks.
# This is image-derived reference data, NOT released numerical source data.
source=ROOT/'resources'/'final_audit'/'EMS84617-supplement-Extended_Data_Fig_6.jpg'
im=np.asarray(Image.open(source).convert('RGB')).astype(float)
calibration={'VISp':{'x0':313,'pixels_per_second':500,'y0':3014,'y5':2872,'bounds':[288,2843,464,3014]},
             'LGd':{'x0':1681,'pixels_per_second':500,'y0':3014,'y5':2907,'bounds':[1655,2843,1831,3014]},
             'LP':{'x0':1929,'pixels_per_second':500,'y0':3014,'y5':2907,'bounds':[1903,2843,2079,3014]}}
curves=np.load(OUT/'population_curves.npz');time=curves['time'];digits=[];comparisons=[]
for region,c in calibration.items():
    xlo,ylo,xhi,yhi=c['bounds'];rgb=im[ylo:yhi+1,xlo:xhi+1]
    r,g,b=rgb[:,:,0],rgb[:,:,1],rgb[:,:,2]
    masks={'Go':(r>150)&(g>40)&(g<160)&(b<90)&(r>1.3*g),
           'Miss':(r<110)&(g>100)&(b>150)&(b>1.5*r),
           'Passive':(abs(r-g)<8)&(abs(g-b)<8)&(r>115)&(r<190)}
    for ci,label in enumerate(['Go','Miss','Passive']):
        xx=[];yy=[]
        for j in range(5,rgb.shape[1]-3):
            ys=np.flatnonzero(masks[label][:,j])
            if len(ys):xx.append(j+xlo);yy.append(float(np.median(ys)+ylo))
        tx=(np.asarray(xx)-c['x0'])/c['pixels_per_second']
        fy=(c['y0']-np.asarray(yy))/((c['y0']-c['y5'])/5)
        assert len(tx)>100,(region,label,len(tx))
        for x,y in zip(tx,fy):digits.append({'region':region,'condition':label,'time':x,'rate':y,'reference_type':'image-derived'})
        use=(time>=max(0,tx.min()))&(time<=min(.29,tx.max()))
        ref=np.interp(time[use],tx,fy)
        for policy in ['primary','without_boundary','joint','primary_common_joint']:
            pred=curves[f'{policy}__{region}__mean'][ci,use]
            comparisons.append({'region':region,'condition':label,'policy':policy,
                'reference_type':'image-derived; not exact source values','time_start':float(time[use].min()),'time_end':float(time[use].max()),
                'rmse_spikes_per_s':float(np.sqrt(np.mean((pred-ref)**2))),
                'pearson_r':float(np.corrcoef(pred,ref)[0,1]),
                'mean_bias_spikes_per_s':float(np.mean(pred-ref)),
                'approx_rate_uncertainty_per_pixel':5/(c['y0']-c['y5'])})
pd.DataFrame(digits).to_csv(OUT/'original_ED6b_digitized_curves.csv',index=False)
pd.DataFrame(comparisons).to_csv(OUT/'original_ED6b_curve_comparison.csv',index=False)
(LOG/'reference_digitization.json').write_text(json.dumps({'source':str(source),'calibration':calibration,
    'method':'Median color-specific trace pixels per column, calibrated against printed axis ticks; overlapping curves may interpolate across missing pixels.',
    'limitations':'Raster image estimates, approximately one to two pixels of tracing/calibration uncertainty; no original numerical curves or matched-session membership available.'},indent=2))
print('Bootstrap, seed directions and original-image curve comparisons saved.')
