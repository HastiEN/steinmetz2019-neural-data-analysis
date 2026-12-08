"""Audited primitives for Steinmetz 2019; explicit MATLAB indexing conventions."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse, signal, linalg, stats, ndimage

ROOT=Path(__file__).resolve().parents[1]
DT=.005
VISUAL_LAGS=-.05+np.arange(90)*DT
MOVE_LAGS=-.25+np.arange(55)*DT
NAMES=['ipsi_low','ipsi_medium','ipsi_high','contra_low','contra_medium','contra_high','Action','Choice']
SLICES=[slice(i*90,(i+1)*90) for i in range(6)]+[slice(540,595),slice(595,650)]

def author_window(sigma=.025,dt=DT):
    n=6*int(np.floor(sigma/dt+.5))
    # MATLAB gausswin(n,3), then exactly kernelFitBasic.m truncation.
    w=np.exp(-.5*(3*np.arange(-(n-1)/2,(n-1)/2+1)/((n-1)/2))**2)
    w[:int(np.floor(n/2+.5))-1]=0
    return w/w.sum()

def author_smooth(x,sigma=.025,axis=0):
    x=np.asarray(x)
    if not np.issubdtype(x.dtype,np.floating):x=x.astype(np.float64)
    w=author_window(sigma)
    # ndimage center is floor(n/2), matching MATLAB even-length conv2 'same'.
    return ndimage.convolve1d(x,w,axis=axis,mode='constant',cval=0.,origin=0)

def strict_smooth(x,sigma=.025,axis=0):
    x=np.asarray(x)
    if not np.issubdtype(x.dtype,np.floating):x=x.astype(np.float64)
    w=np.exp(-.5*(np.arange(round(5*sigma/DT)+1)*DT/sigma)**2);w/=w.sum()
    return ndimage.convolve1d(x,w,axis=axis,mode='constant',cval=0.,origin=-(len(w)//2))

def author_predictor(query_bins,events,values,windows,n_lags):
    """Literal KernelModel.generatePredictor at global bin rows (zero based)."""
    query_bins=np.asarray(query_bins,dtype=np.int64)
    assert np.all(np.diff(query_bins)>0)
    rows=[];cols=[];data=[];offset=0
    for event,value,window,nlag in zip(events,values,windows,n_lags):
        # MATLAB evInds is one based; positive-time round is floor(x+.5).
        start=np.floor((np.asarray(event)-DT/2+window[0])/DT+.5).astype(np.int64)-1
        assert len(np.unique(start))==len(start),'Two events overwrite one MATLAB event bin'
        rr=(start[:,None]+np.arange(nlag)).ravel()
        cc=np.tile(np.arange(nlag)+offset,len(start))
        vv=np.repeat(np.asarray(value),nlag)
        ix=np.searchsorted(query_bins,rr)
        ok=ix<len(query_bins)
        ix_safe=np.minimum(ix,len(query_bins)-1)
        ok &= query_bins[ix_safe]==rr
        rows.extend(ix[ok]);cols.extend(cc[ok]);data.extend(vv[ok])
        offset+=nlag
    rows.extend(np.arange(len(query_bins)));cols.extend(np.full(len(query_bins),offset));data.extend(np.ones(len(query_bins)))
    return sparse.csc_matrix((data,(rows,cols)),shape=(len(query_bins),offset+1),dtype=np.float64)

def session_events(t):
    stim=t.stimulus.to_numpy();valid=t.valid.to_numpy()
    events=[]
    for column in ['contrast_left','contrast_right']:
        levels=np.unique(t[column]);assert len(levels)==4 and levels[0]==0,(column,levels)
        events.extend([stim[valid&(t[column].to_numpy()==c)] for c in levels[1:]])
    go=valid&t.initial_choice.isin([-1,1]).to_numpy()
    movement=t.movement.to_numpy()[go]
    direction=t.initial_choice.to_numpy()[go]  # +1 ipsi left, -1 contra right.
    events.extend([movement,movement])
    values=[np.ones(len(e)) for e in events];values[-1]=direction
    return events,values,[(-.05,.4)]*6+[(-.25,.025)]*2,[90]*6+[55]*2

def canonical_region(s):
    if s.startswith(('SCig','SCiw','SCdg','SCdw')):return 'SCm'
    if s.startswith(('SCsg','SCop','SCzo')):return 'SCs'
    return s

def unit_table(path):
    def a(name):return np.load(path/name).reshape(-1)
    channel=pd.read_csv(path/'channels.brainLocation.tsv',sep='\t')
    peak=a('clusters.peakChannel.npy').astype(int)
    valid=(peak>=1)&(peak<=len(channel))
    region=np.full(len(peak),'unknown',object)
    region[valid]=channel.allen_ontology.iloc[peak[valid]-1].astype(str).to_numpy()
    units=pd.DataFrame({'cluster_id':np.arange(len(peak)),'original_id':a('clusters.originalIDs.npy').astype(int),
                        'quality':a('clusters._phy_annotation.npy').astype(int),'peak_channel_1based':peak,
                        'region_raw':region,'region':[canonical_region(s) for s in region]})
    units['anatomy_valid']=valid&~np.isin(region,['unknown','root','void'])
    ref=ROOT/'references'/'steinmetz-et-al-2019'/'behavior'/'inclusionData'/'neurons'/f'{path.name}_inclNeurons.npy'
    units['author_included']=np.load(ref).reshape(-1).astype(bool)
    return units

def signed_p(a,b):
    d=a-b
    with np.errstate(invalid='ignore',divide='ignore'):
        p=stats.wilcoxon(d,axis=0,zero_method='wilcox',method='asymptotic').pvalue
    return np.nan_to_num(p,nan=1.)

def sample_global_rates(times,clusters,n_units,g0,g1,ids=None,smoothing='author'):
    """Raw histograms use MATLAB ceil(t/dt), not event-relative bin resets."""
    n=g1-g0+1
    lo,hi=np.searchsorted(times,[g0*DT,(g1+1)*DT],side='right')
    st=times[lo:hi];cl=clusters[lo:hi]
    bins=np.ceil(st/DT).astype(np.int64)-1-g0
    if ids is None:
        good=(bins>=0)&(bins<n);c=cl;nu=n_units
    else:
        mapping=np.full(n_units,-1,dtype=np.int32);mapping[ids]=np.arange(len(ids))
        c=mapping[cl];nu=len(ids);good=(bins>=0)&(bins<n)&(c>=0)
    raw=np.bincount(bins[good]*nu+c[good],minlength=n*nu).reshape(n,nu).astype(np.float32)/DT
    if smoothing=='author':rate=author_smooth(raw).astype(np.float32)
    elif smoothing=='strict':rate=strict_smooth(raw).astype(np.float32)
    else:rate=raw
    return rate

def interpolate_rates(rate,g0,sample_times):
    x=np.asarray(sample_times)/DT-.5-g0
    lower=np.floor(x).astype(int);weight=x-lower
    assert lower.min()>=0 and lower.max()+1<len(rate)
    return rate[lower]*(1-weight[:,None])+rate[lower+1]*weight[:,None]

def covariance_basis(cxx,cyx,max_rank=200):
    """CanonCor2all.m from its sufficient statistics; no neuron normalization."""
    val,vec=linalg.eigh(cxx+np.eye(len(cxx))*1e-7)
    whitener=(vec*(1/np.sqrt(np.maximum(val,1e-12))))@vec.T
    _,sing,vh=linalg.svd(cyx@whitener,full_matrices=False)
    b=whitener@vh[:max_rank].T
    return b,sing

def exact_baseline(spikes,events,window):
    a,b=window
    return (np.searchsorted(spikes,events+b,side='left')-np.searchsorted(spikes,events+a,side='left'))/(b-a)

def variance_explained(actual,predicted):
    var=np.var(actual,axis=0,ddof=1)
    return np.divide(var-np.var(actual-predicted,axis=0,ddof=1),var,out=np.zeros_like(var),where=var>1e-10)
