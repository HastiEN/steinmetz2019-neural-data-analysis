"""Final high-resolution figures from the audited population/locked-example data."""
import sys,json,argparse
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parents[1];sys.path[:0]=[str(ROOT/'scripts'),str(ROOT/'src')]
from figure_style import apply_reference_font
from final_audit_core import sample_global_rates,interpolate_rates,DT,MOVE_LAGS,VISUAL_LAGS
apply_reference_font()
plt.rcParams.update({'font.size':9,'axes.spines.top':False,'axes.spines.right':False})
BASE=ROOT/'data'/'processed'/'final_audit';OUT=ROOT/'figures'/'final_audit';LOG=ROOT/'logs'/'final_audit'
COLORS={'Go':'#d95319','Miss':'#00a4d6','Passive':'#888888','Contra':'#e88428','Ipsi':'#3268b2'}
LABELS={'Go':'Task, Go trial','Miss':'Task, Miss trial','Passive':'Passive presentation'}

def save(fig,name):
    fig.savefig(OUT/f'{name}.png',dpi=300,bbox_inches='tight',facecolor='white')
    fig.savefig(OUT/f'{name}.pdf',bbox_inches='tight',facecolor='white')
    plt.close(fig)

def population_plot(regions,conditions,name,cols):
    data=np.load(OUT/'population_curves.npz');time=data['time']
    units=pd.read_csv(OUT/'population_unit_membership.csv');units=units[units.policy.eq('primary')]
    fig,axes=plt.subplots(int(np.ceil(len(regions)/cols)),cols,figsize=(11,3.2*int(np.ceil(len(regions)/cols))),squeeze=False)
    for ax,region in zip(axes.ravel(),regions):
        mean=data[f'primary__{region}__mean'];sem=data[f'primary__{region}__sem'];u=units[units.region.eq(region)]
        for condition in conditions:
            i=['Go','Miss','Passive'].index(condition)
            ax.plot(time,mean[i],color=COLORS[condition],label=LABELS[condition],lw=1.6)
            ax.fill_between(time,mean[i]-sem[i],mean[i]+sem[i],color=COLORS[condition],alpha=.18,lw=0)
        ax.axvline(0,color='#777777',ls='--',lw=.6)
        ax.set(xlim=(-.05,.3),ylim=(0,None),xlabel='Time from stimulus onset (s)',ylabel='Firing rate (spikes/s)',
               title=f'{region} | {len(u)} neurons | {u.mouse.nunique()} mice')
        ax.legend(frameon=False,fontsize=7.5)
    for ax in axes.ravel()[len(regions):]:ax.set_visible(False)
    fig.suptitle('Matched contralateral contrast responses' if len(conditions)==3 else 'Task Miss and Passive presentation',fontsize=14)
    fig.tight_layout();save(fig,name)

def source_comparison():
    source=pd.read_csv(OUT/'original_ED6b_digitized_curves.csv');data=np.load(OUT/'population_curves.npz');time=data['time']
    fig,axes=plt.subplots(1,3,figsize=(11,3.5))
    for ax,region in zip(axes,['VISp','LGd','LP']):
        for i,c in enumerate(['Go','Miss','Passive']):
            ref=source[source.region.eq(region)&source.condition.eq(c)]
            ax.plot(time,data[f'primary__{region}__mean'][i],color=COLORS[c],lw=1.7)
            ax.plot(ref.time,ref.rate,color=COLORS[c],lw=1.2,ls='--',alpha=.8)
        ax.set(xlim=(0,.29),xlabel='Time from stimulus onset (s)',ylabel='Firing rate (spikes/s)',title=region)
    axes[0].legend(handles=[Line2D([0],[0],color='black',label='Audited reproduction'),Line2D([0],[0],color='black',ls='--',label='Paper image estimate')],frameon=False,fontsize=8)
    fig.suptitle('Original ED6b comparison | image-derived references, not exact numerical source data',fontsize=12)
    fig.tight_layout();save(fig,'source_ED6b_comparison')

def sensitivity_plot():
    f=pd.read_csv(OUT/'baseline_seed_sensitivity.csv');f=f[f.window.eq('pretrial_250_50ms')]
    fig,axes=plt.subplots(1,3,figsize=(11,3.8))
    policies=['primary','without_boundary','primary_common_joint','joint']
    labels=['Primary 35','Without Radnitz','Common cohort','Joint contrasts']
    for ax,region in zip(axes,['VISp','LGd','LP']):
        for i,policy in enumerate(policies):
            g=f[f.region.eq(region)&f.policy.eq(policy)].pivot(index='seed',columns='condition',values='raw')
            d=g.Miss-g.Passive;val=float(d.loc[2026])
            ax.plot(np.full(len(d),i)+np.linspace(-.08,.08,len(d)),d,'o',color='#8ab2c5',ms=2,alpha=.6)
            ax.plot(i,val,'o',color='#173d52',ms=6)
        ax.axhline(0,color='black',lw=.7);ax.set(xticks=range(4),xticklabels=labels,ylabel='Raw pre-trial Miss - Passive (spikes/s)',title=region)
        ax.tick_params(axis='x',rotation=35,labelsize=8)
    fig.suptitle('Baseline sensitivity | dots span 21 matching seeds; fixed neurons within each policy',fontsize=12)
    fig.tight_layout();save(fig,'population_sensitivity')

def raster_groups(t,p):
    c=(t.contrast_right>0)&t.contrast_left.eq(0);i=(t.contrast_left>0)&t.contrast_right.eq(0)
    cc=t.valid&c&t.initial_choice.eq(-1)&t.feedback.eq(1);ci=t.valid&i&t.initial_choice.eq(1)&t.feedback.eq(1)
    return [t[cc],t[ci],t[t.valid&c&t.initial_choice.eq(0)],t[t.valid&i&t.initial_choice.eq(0)],
            p[(p.contrast_right>0)&p.contrast_left.eq(0)],p[(p.contrast_left>0)&p.contrast_right.eq(0)],t[cc],t[ci]]

def example_figures(alternative_sub=False):
    payload=json.loads((LOG/'final_panel_manifest.json').read_text());chosen=payload['final_examples']
    raster_stem='figure_2abc'
    if alternative_sub:
        proposal=json.loads((LOG/'example_selection_locked.json').read_text())['selected']
        alt=next(x for x in proposal if x['panel']=='figure_2abc' and x['region']=='SUB')
        chosen=[alt if x['panel']=='figure_2abc' and x['region']=='SUB' else x for x in chosen]
        raster_stem='figure_2abc_SUB767_alternative'
    evaluation=pd.read_csv(OUT/'heldout_model_validation.csv')
    plotted=[];raster_checks=[]
    fig,axes=plt.subplots(8,3,figsize=(10.5,13.2),squeeze=False)
    descriptions=['Correct contra','Correct ipsi','Miss contra','Miss ipsi','Passive contra','Passive ipsi','Correct contra','Correct ipsi']
    for col in range(3):
        r=next((x for x in chosen if x['panel']=='figure_2abc' and x['slot']==col),None)
        if r is None:
            for ax in axes[:,col]:ax.text(.5,.5,'No qualifying example',ha='center',transform=ax.transAxes);ax.set_axis_off()
            continue
        s=r['session'];cid=int(r['cluster_id']);raw=ROOT/'data'/'original'/'sessions'/s
        st=np.load(raw/'spikes.times.npy').reshape(-1);cl=np.load(raw/'spikes.clusters.npy').reshape(-1);spikes=st[cl==cid]
        t=pd.read_csv(BASE/s/'trials.csv');p=pd.read_csv(BASE/s/'events.csv');p=p[p.context.eq('Passive')]
        for ri,(ax,group) in enumerate(zip(axes[:,col],raster_groups(t,p))):
            aligned=ri>=6;window=(-.4,.2) if aligned else (-.2,.4)
            group=group.sort_values('reaction_time',kind='mergesort') if 'reaction_time' in group else group.sort_values('trial_id',kind='mergesort')
            anchor=group['movement' if aligned else 'stimulus'].to_numpy()
            color='#777777' if ri in [4,5] else COLORS['Contra' if ri%2==0 else 'Ipsi']
            for j,event in enumerate(anchor):
                lo,hi=np.searchsorted(spikes,event+np.array(window),side='left')
                ax.vlines(spikes[lo:hi]-event,j+.15,j+.85,color=color,lw=.42,rasterized=True)
                marker=np.nan
                if 'movement' in group:
                    marker=float(group.iloc[j]['stimulus' if aligned else 'movement']-event)
                    if np.isfinite(marker) and window[0]<=marker<=window[1]:ax.scatter(marker,j+.5,s=4,color='black',zorder=3)
                plotted.append({'panel':raster_stem,'region':r['region'],'session':s,'cluster_id':cid,'condition_row':ri,
                    'plotted_row':j,'trial_id':int(group.iloc[j].trial_id),'context':'Passive' if ri in [4,5] else 'Task',
                    'alignment':'movement' if aligned else 'stimulus','anchor_timestamp':float(event),
                    'spike_count_in_window':int(hi-lo),'other_event_relative_time':marker})
            ax.axvline(0,color='#777777',ls='--',lw=.6);ax.set(xlim=window,ylim=(0,max(len(group),1)))
            ax.text(.98,.9,f'n={len(group)}',ha='right',transform=ax.transAxes,fontsize=7)
            if col==0:ax.set_ylabel(descriptions[ri],fontsize=8)
            if ri not in [5,7]:ax.tick_params(labelbottom=False)
            else:ax.set_xlabel('Time from movement (s)' if aligned else 'Time from stimulus (s)')
            raster_checks.append({'session':s,'cluster_id':cid,'condition_row':ri,'trials':len(group),
                'sorting':'ascending reaction_time, stable; passive by original trial ID',
                'marker_definition':'task first directional onset relative to stimulus; stimulus relative to movement; no invented passive choice markers'})
        axes[0,col].set_title(f"{r['region']}\n{s}\ncluster {cid} | original {int(r['original_id'])}",fontsize=9)
    fig.suptitle('Alternative SUB 767 | evaluated, not retained as primary' if alternative_sub else 'Stimulus and movement aligned single neuron responses',fontsize=14,y=1.003)
    fig.tight_layout(h_pad=.8,w_pad=1.1);save(fig,raster_stem)
    suffix='_SUB767_alternative' if alternative_sub else ''
    pd.DataFrame(plotted).to_csv(OUT/f'raster_event_audit{suffix}.csv',index=False)
    pd.DataFrame(raster_checks).to_csv(OUT/f'raster_condition_counts{suffix}.csv',index=False)
    if alternative_sub:return
    fig,axes=plt.subplots(2,4,figsize=(11,6),sharex=True)
    tm=np.arange(-60,20)*DT+DT/2
    curves_out={'time':tm}
    for slot,ax in enumerate(axes.ravel()):
        r=next((x for x in chosen if x['panel']=='figure_4e' and x['slot']==slot),None)
        if r is None:ax.text(.5,.5,'No qualifying example',ha='center',transform=ax.transAxes);ax.set_axis_off();continue
        s=r['session'];cid=int(r['cluster_id']);raw=ROOT/'data'/'original'/'sessions'/s
        st=np.load(raw/'spikes.times.npy').reshape(-1);cl=np.load(raw/'spikes.clusters.npy').reshape(-1)
        nu=len(np.load(raw/'clusters._phy_annotation.npy').reshape(-1))
        t=pd.read_csv(BASE/s/'trials.csv');test=t[t.valid&t.initial_choice.isin([-1,1])&t.trial_id.mod(2).eq(0)]
        for direction,label in [(-1,'Contra'),(1,'Ipsi')]:
            group=test[test.initial_choice.eq(direction)];rates=[]
            for event in group.movement:
                g0=int(np.floor((event-.5)/DT));g1=int(np.ceil((event+.2)/DT))
                rate=sample_global_rates(st,cl,nu,g0,g1,ids=np.array([cid]))
                rates.append(interpolate_rates(rate,g0,event+tm)[:,0])
            rates=np.asarray(rates);mean=rates.mean(0);sem=rates.std(0,ddof=1)/np.sqrt(len(rates)) if len(rates)>1 else np.zeros(len(tm))
            ax.plot(tm,mean,color=COLORS[label],label=f'{label} (n={len(group)})',lw=1.5)
            ax.fill_between(tm,mean-sem,mean+sem,color=COLORS[label],alpha=.2,lw=0)
            curves_out[f'{s}__{cid}__{label}__mean']=mean;curves_out[f'{s}__{cid}__{label}__sem']=sem
        ev=evaluation[evaluation.session.eq(s)&evaluation.cluster_id.eq(cid)].iloc[0]
        ax.axvline(0,color='#777777',ls='--',lw=.6)
        ax.set(xlim=(-.22,.025),ylim=(0,None),title=f"{r['region']} cluster {cid}")
        ax.text(.02,.96,s,transform=ax.transAxes,fontsize=6,va='top')
        ax.text(.02,.87,f"Choice CV {100*r['Choice_cv_ev']:.1f}% | test {100*ev.heldout_Choice_ev:.1f}%",transform=ax.transAxes,fontsize=6,va='top')
        if not bool(ev.heldout_Choice_above_2pct):
            ax.text(.02,.77,'NOT CONFIRMED ON TEST TRIALS',transform=ax.transAxes,fontsize=6,va='top',color='#b32025',weight='bold')
        ax.legend(frameon=False,fontsize=7,loc='lower right')
    for ax in axes[:,0]:ax.set_ylabel('Firing rate (spikes/s)')
    for ax in axes[-1]:ax.set_xlabel('Time from movement onset (s)')
    fig.suptitle('Discovery-qualified examples | curves use only even trial IDs',fontsize=14)
    fig.tight_layout();save(fig,'figure_4e');np.savez_compressed(OUT/'figure_4e_curves.npz',**curves_out)

def kernel_plot():
    from scipy import io
    chosen=json.loads((LOG/'final_panel_manifest.json').read_text())['final_examples']
    selected=[r for r in chosen if r['panel']=='figure_4e']
    fig,axes=plt.subplots(len(selected),3,figsize=(11,2*len(selected)),squeeze=False)
    for row,r in enumerate(selected):
        k=io.loadmat(BASE/r['session']/'rrr_kernels_full.mat');j=np.flatnonzero(k['cluster_ids'].ravel()==int(r['cluster_id']))[0];K=k['K'][:,j]
        for side,offset,style in [('Ipsi',0,'--'),('Contra',270,'-')]:
            for c,color in enumerate(['#a8c9dc','#4f9ec4','#185f89']):axes[row,0].plot(VISUAL_LAGS,K[offset+90*c:offset+90*(c+1)],ls=style,color=color,lw=1)
        axes[row,1].plot(MOVE_LAGS,K[540:595],color='#e0a01e',label='Action')
        axes[row,1].plot(MOVE_LAGS,K[595:650],color='#8e44ad',label='Choice (+ipsi)')
        axes[row,2].plot(MOVE_LAGS,K[540:595]-K[595:650],color=COLORS['Contra'],label='Action - Choice')
        axes[row,2].plot(MOVE_LAGS,K[540:595]+K[595:650],color=COLORS['Ipsi'],label='Action + Choice')
        for ax in axes[row]:ax.axhline(0,color='#777777',lw=.6);ax.axvline(0,color='#777777',lw=.5,ls='--')
        axes[row,0].set_ylabel(f"{r['region']} {int(r['cluster_id'])}\nKernel (spikes/s)")
        if row==0:
            axes[row,0].set_title('Six Vision kernels | solid contra, dashed ipsi')
            axes[row,1].set_title('Action and signed Choice');axes[row,2].set_title('Direction-specific motor contribution')
        if row==0:axes[row,1].legend(frameon=False,fontsize=7);axes[row,2].legend(frameon=False,fontsize=7)
    for ax in axes[-1]:ax.set_xlabel('Time from kernel event (s)')
    fig.tight_layout();save(fig,'kernel_components')

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--population-only',action='store_true');args=parser.parse_args()
    population_plot(['VISp','VISa','CP','GPe','SCm','MRN','CA1','MOs'],['Miss','Passive'],'figure_5a',4)
    population_plot(['VISp','LGd','LP'],['Go','Miss','Passive'],'extended_data_6b',3)
    source_comparison();sensitivity_plot()
    if not args.population_only:example_figures();example_figures(True);kernel_plot()
    print('Audited high-resolution figures generated.')
