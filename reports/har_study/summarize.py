"""Verify the full grid, aggregate seeds within participants and draw vector figures."""
from .protocol import OUT, HERE, DEV
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

FIG=HERE.parent/'neurips_data/figures'
FIG.mkdir(exist_ok=True,parents=True)
def read(k):return pd.read_csv(OUT/f'{k}.csv')
def all_sids(k):
    return pd.concat([read(f'{k}_{sid}') for sid in DEV],ignore_index=True)
def multi(x):return x[x.held.between(103,107)]
def save(x,k):x.to_csv(OUT/f'{k}.csv',index=False)
def summary(x,keys,values,k):
    part=x.groupby(['held']+keys)[values].mean().reset_index()
    z=multi(part).groupby(keys)[values].agg(['mean','std','count'])
    z.columns=['_'.join(pair) for pair in z.columns]
    save(part,k+'_persons')
    save(z.reset_index(),k+'_loso')
    return part

# Compact, fully boxed axes. Panel labels sit below the axes and the key is shared.
# A consistent symbol supplements each color for monochrome copies.
BLUE, ORANGE, RED, GREEN = '#0000e5', '#f59300', '#ed240c', '#008000'
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 8.15, 'font.weight': 'normal',
    'axes.labelsize': 8.15, 'axes.labelweight': 'normal', 'axes.linewidth': .62,
    'axes.labelpad': 2.0, 'axes.edgecolor': 'black', 'axes.facecolor': 'white',
    'xtick.labelsize': 7.9, 'ytick.labelsize': 7.9, 'xtick.major.pad': 1.7,
    'ytick.major.pad': 1.7, 'xtick.major.size': 2.35, 'ytick.major.size': 2.35,
    'xtick.major.width': .55, 'ytick.major.width': .55, 'pdf.fonttype': 42,
    'legend.frameon': False, 'legend.fontsize': 8.1, 'legend.handlelength': 2.0,
    'legend.handletextpad': .55, 'legend.columnspacing': 1.55,
    'savefig.facecolor':'white', 'figure.facecolor':'white',
})

def style(ax, grid='both'):
    ax.set_axisbelow(True)
    ax.grid(axis=grid, linewidth=.43, linestyle=(0,(2.6,2.0)), color='#939393')
    ax.tick_params(direction='out', top=False, right=False)

def panels(fig, axes, names):
    for a,name in zip(axes,names):
        box=a.get_position()
        fig.text((box.x0+box.x1)/2, .034, name, ha='center', va='bottom',fontsize=8.4)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=len(labels), loc='upper center',
               bbox_to_anchor=(.5,.97), borderaxespad=0.,borderpad=.12)

def finish(fig,name):
    fig.savefig(FIG/(name+'.pdf'),metadata={'CreationDate': None})
    plt.close(fig)

def plots(f,m,ip):
    fig,ax=plt.subplots(1,2,figsize=(5.32,2.04),
                        gridspec_kw=dict(width_ratios=[.83,1.25]))
    fig.subplots_adjust(left=.098, right=.985, bottom=.243, top=.833, wspace=.36)
    t=read('activity_contrasts').query("contrast=='walk'")[['posture','active']].to_numpy()*100
    v=m.pivot(index='held',columns='model',values='activity_mae')[
        ['iid','markov','replay','motion']].to_numpy()*100
    for a,z,labels in zip(ax,[t,v],[['Posture','Walking'],['IID','Markov','Replay','Matched']]):
        style(a)
        x=np.arange(len(labels))
        for j,curve in enumerate(z):
            a.plot(x,curve, color='#888888',lw=.65,marker='x',ms=3.8,mew=.75,
                   label='Individual participant' if j==0 else '_nolegend_')
        a.plot(x,z.mean(axis=0),color=BLUE,lw=1.05,marker='o',ms=3.6,mew=.35,
               label='Mean across participants')
        a.set_xticks(x,labels)
    ax[0].set(ylabel='Affected windows (%)',xlim=(-.26,1.26),ylim=(0,100),
              yticks=[0,25,50,75,100])
    ax[1].set(ylabel='Incidence MAE (pp)',xlim=(-.32,3.46),ylim=(0,65),
              yticks=[0,15,30,45,60])
    panels(fig,ax,['(a) Recorded gaps','(b) Error by activity'])
    finish(fig,'mask_fidelity')

    fig,ax=plt.subplots(1,2,figsize=(5.32,2.22))
    fig.subplots_adjust(left=.092,right=.98,bottom=.315,top=.833,wspace=.36)
    dat=ip.groupby(['mode','method'])[['nrmse','tv']].mean()
    for a,col in zip(ax,['nrmse','tv']):
        style(a)
        for key,lab,c,mk,ls,ms in [
            ('mean','Training mean',RED,'x','-',4.0),
            ('forward','Forward fill',ORANGE,'^','-',4.0),
            ('linear','Linear',GREEN,'s','-',4.45),
            ('pchip','PCHIP',BLUE,'o',(0,(4,2.4)),2.8)]:
            z=dat[col].unstack().loc[['burst10','burst35','burst65'],key]
            a.plot([.2,.7,1.3],z,color=c,label=lab,marker=mk,ms=ms,
                   mec='white' if mk=='o' else c,mew=.5 if mk=='o' else .65,
                   lw=.8,linestyle=ls)
        a.set_xticks([.2,.7,1.3],['0.2','0.7','1.3'])
        a.set(xlabel='Gap duration (s)',xlim=(.12,1.38))
    ax[0].set(ylabel='Normalized RMSE',ylim=(.65,1.26),yticks=[.7,.8,.9,1,1.1,1.2])
    ax[1].set(ylabel='Spectral TV distance',ylim=(.04,.385),yticks=[.05,.15,.25,.35])
    panels(fig,ax,['(a) Signal reconstruction','(b) Spectral preservation'])
    finish(fig,'imputation')

    w=f.pivot(index=['held','case'],columns='block',values='macro')
    d=(w.axis_hybrid129-w.axis90).unstack()*100
    order=['impulse','stuck','rotate','clean','replay','burst65','local','failure','colored','white']
    labs=['Impulse','Frozen site','Rotation','Clean','Replay','1.3 s gap','Local white','Site failure','Local AR(1)','Global white']
    fig,a=plt.subplots(figsize=(5.4,2.32))
    fig.subplots_adjust(left=.169,right=.984,top=.98,bottom=.178)
    style(a,grid='x')
    a.axvline(0,color='black',lw=.62,zorder=1)
    for i,k in enumerate(order):
        v=d[k].to_numpy()
        y=len(order)-1-i
        c=BLUE if v.mean()>=0 else ORANGE
        a.barh(y,v.mean(),height=.58,color=c,edgecolor='none',zorder=2)
        a.plot([v.min(),v.max()],[y,y],color='#292929',lw=.58,zorder=3)
        a.scatter(v,np.full_like(v,y),s=11,facecolor='white',edgecolor='black',lw=.55,zorder=4)
        a.annotate(f'{v.mean():+.2f}',(v.max() if v.mean()>=0 else v.min(),y),
                   xytext=(4.7 if v.mean()>=0 else -4.7,0),textcoords='offset points',
                   va='center',ha='left' if v.mean()>=0 else 'right',fontsize=7.65,
                   bbox=dict(facecolor='white',edgecolor='none',pad=0.0))
    a.set(xlim=(-18.9,10.0),xticks=[-15,-10,-5,0,5,10],ylim=(-.62,9.62))
    a.set_yticks(np.arange(len(order))[::-1],labs)
    a.set_xlabel('Change in macro-F1 from Axis90 to Axis+H (pp)')
    finish(fig,'feature_tradeoff')

def main():
    features=all_sids('features')
    assert not features.duplicated(['held','case','block','seed']).any()
    assert len(features)==7*3*17*8 and features.macro.between(0,1).all()
    assert (features.query("case=='clean'").n_hit==0).all()
    a=all_sids('per_class')
    assert np.allclose(a.groupby(['held','case','block','seed']).f1.mean().sort_index(),
                       features.set_index(['held','case','block','seed']).macro.sort_index())
    f=summary(features,['case','block'],['macro','accuracy','drift','affected_drift','p95','n_hit'],'features')
    summary(a,['case','block','label'],['f1','recall','drift'],'class')
    summary(all_sids('quality'),['case','metric'],['auc','detection','clean_fpr','fpr_0','fpr_3','fpr_4','fpr_11'],'quality')
    l=all_sids('location').groupby(['held','case','seed'])[['correct','n']].sum().reset_index()
    l['accuracy']=l.correct/l.n
    summary(l,['case'],['accuracy'],'location')
    s=pd.concat([read('simulator'),read('simulator_motion')]).rename(columns={'subject':'held'})
    assert len(s)==7*3*4*3
    summary(s,['model'],['incidence_ref','incidence','incidence_AE','rate_ref','rate','rate_AE',
                         'duration_W1','gap_W1','window_W1'],'simulators')
    cond=read('conditioning')
    assert len(cond)==7*3*4
    m=summary(cond,['model'],['activity_mae','observed','sim','reference_delta','sim_delta'],'conditioning')
    interp=read('interpolation')
    assert len(multi(interp))==5*3*7*4
    ip=summary(interp,['mode','method'],['nrmse','mae','tv','intact_tv','peak_hz','centroid_hz','band_tv'],'interpolation')
    aug=read('augmentation')
    assert len(aug)==120
    save(aug.groupby(['source','condition']).macro.agg(['mean','std']).reset_index(),'augmentation_s101')
    w=multi(f).pivot(index=['held','case'],columns='block',values='macro')
    d=(w.axis_hybrid129-w.axis90).groupby('case').agg(['mean','std','min','max']).reset_index()
    save(d,'feature_contrasts')
    plots(multi(f),multi(m),multi(ip))
    print('Validated all',len(features),'fold x seed x condition x feature results and',len(interp),'imputation records.')
    print(multi(f).query("case=='motion'")[['block','macro','drift']].groupby('block').mean())
    print(multi(ip).query("mode=='motion'")[['method','nrmse','tv']].groupby('method').mean())

if __name__=='__main__':main()
