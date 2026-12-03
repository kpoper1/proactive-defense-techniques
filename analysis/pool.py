import pandas as pd, numpy as np, sys
from scipy.stats import wilcoxon
import os
H=os.environ.get('RESULTS_DIR','../results/')
T7=['lab','lab3','rgb','dct','pv_rgb','dct_p','pv_rgb_p']
rng=np.random.default_rng(0)
def boot(x,B=10000):
    x=np.asarray(x); idx=rng.integers(0,len(x),(B,len(x))); m=x[idx].mean(1); return np.percentile(m,[2.5,97.5])
def holm(ps):
    ps=np.asarray(ps,float); o=np.argsort(ps); m=len(ps); adj=np.empty(m); run=0
    for r,i in enumerate(o): run=max(run,(m-r)*ps[i]); adj[i]=min(1,run)
    return adj
def load(name,merged):
    pre=H+('merged/' if merged else '')
    return pd.concat([pd.read_csv(f'{pre}{name}_batch_{s}.csv') for s in ('pilot','main')]).drop_duplicates('key',keep='last')
def editor(m,merged=True):
    d=load(m,merged and m in('stargan','aggan','fpgan')); d=d[d.status=='ok']
    p='star' if m=='stargan' else 'ed'
    rel,succ,held=f'{p}_inloop_rel',f'{p}_success',f'{p}_heldattr_rel'
    w=d.pivot_table(index='image',columns=['tech','cond'],values=rel)
    rows=[]
    for t in T7:
        r=dict(model=m,tech=t)
        for c in('noise','blackbox','whitebox'): r[c]=w[(t,c)].mean(); r[c+'_n']=w[(t,c)].notna().sum()
        for c,k in(('blackbox','bl'),('whitebox','wh')):
            diff=(w[(t,c)]-w[(t,'noise')]).dropna(); r[k+'_minus_noise']=diff.mean(); r[k+'_ci']=boot(diff); r[k+'_p']=wilcoxon(diff).pvalue
        r['kappa%']=100*r['bl_minus_noise']/r['wh_minus_noise']
        g=d[d.tech==t].groupby('cond')
        r['psnr_wb']=g.psnr.mean()['whitebox']; r['lpips_wb']=g.lpips.mean()['whitebox']; r['psnr_bb']=g.psnr.mean()['blackbox']
        for c,k in(('blackbox','succ_bb'),('whitebox','succ_wb'),('noise','succ_noise')): r[k]=g[succ].apply(lambda s:s.astype(float).mean())[c]
        r['held_wb']=d[(d.tech==t)&(d.cond=='whitebox')][held].mean()
        rows.append(r)
    return rows
def swapper(m,col,d):
    d=d[d.status=='ok']; x=d[d[col+'_status']=='ok']
    w=x.groupby(['image','tech','cond'])[col+'_idsupp'].mean().unstack(['tech','cond'])
    rows=[]
    for t in T7:
        r=dict(model=m,tech=t)
        for c in('noise','blackbox','whitebox'): r[c]=w[(t,c)].mean(); r[c+'_n']=w[(t,c)].notna().sum()
        for c,k in(('blackbox','bl'),('whitebox','wh')):
            diff=(w[(t,c)]-w[(t,'noise')]).dropna(); r[k+'_minus_noise']=diff.mean(); r[k+'_ci']=boot(diff); r[k+'_p']=wilcoxon(diff).pvalue
        r['kappa%']=100*r['bl_minus_noise']/r['wh_minus_noise']
        g=d[d.tech==t].groupby('cond')
        r['psnr_wb']=g.psnr.mean()['whitebox']; r['lpips_wb']=g.lpips.mean()['whitebox']; r['psnr_bb']=g.psnr.mean()['blackbox']
        xb=x[x.tech==t]
        for c,k in(('blackbox','block_bb'),('whitebox','block_wb')): r[k]=xb[xb.cond==c][col+'_blocked'].astype(float).mean()
        e=d[d.tech==t].groupby(['cond','image']).enc_cos.mean()
        r['enc_bb']=e['blackbox'].mean(); r['enc_wb']=e['whitebox'].mean(); r['enc_n']=e['blackbox'].notna().sum()
        rows.append(r)
    return rows
def insw_fallback(d, ctl_name=None):
    """Replace InSwapper columns by the fallback re-score (q == none)."""
    ids=['image','partner','tech','cond']
    if ctl_name:   # control columns of the SimSwap / GHOST batch, re-scored for every source
        P=pd.concat([pd.read_csv(f'{H}{ctl_name}_inswctl_jpeg_{s}.csv') for s in ('pilot','main')])
    else:
        P=pd.concat([pd.read_csv(f'{H}inswapper_pad_jpeg_{s}.csv') for s in ('pilot','main')])
    P=P[P.q.astype(str)=='none'].drop(columns='q').drop_duplicates(ids,keep='last')
    cols=[c for c in P.columns if c.startswith('insw_')]
    d=d.merge(P,on=ids,how='left',suffixes=('','_fb'))
    has=d['insw_status_fb'].notna()
    for c in cols: d.loc[has,c]=d.loc[has,c+'_fb']
    return d.drop(columns=[c+'_fb' for c in cols]), has.sum()
def holm_fill(rows):
    df=pd.DataFrame(rows)
    for m,g in df.groupby('model'):
        ps=list(g.bl_p)+list(g.wh_p); a=holm(ps); n=len(g)
        df.loc[g.index,'bb_pholm']=a[:n]; df.loc[g.index,'wb_pholm']=a[n:]
    return df
def jpeg_rows(m, key, J, Bw, okcol=None):
    """J: jpeg rows (q in q90/q75/q50 or 90/75/50), Bw: per-source uncompressed wide table from the batch."""
    J=J.copy(); J['q']=J.q.astype(str)
    if okcol: J=J[J[okcol]=='ok']
    ids=['image','tech','cond','q']
    w=J.groupby(ids)[key].mean().unstack(['tech','cond','q'])
    rows=[]
    for t in T7:
        for c in('blackbox','whitebox'):
            g0=Bw[(t,c)].mean()-Bw[(t,'noise')].mean()
            for q in('q90','q75','q50'):
                if (t,c,q) not in w.columns: continue
                diff=(w[(t,c,q)]-w[(t,'noise',q)]).dropna()
                gq=w[(t,c,q)].mean()-w[(t,'noise',q)].mean()
                rows.append(dict(model=m,tech=t,q=q,cond=c,n=len(diff),gain0=g0,gain_q=gq,ci=boot(diff),kept=100*gq/g0,p=wilcoxon(diff).pvalue,val_q=w[(t,c,q)].mean(),noise_q=w[(t,'noise',q)].mean()))
    return rows
def jpeg_rows_sw(m, col, d, J):
    """Swappers: per q, pairs valid in the batch AND at that quality; base and compressed on the same sources."""
    ids=['image','partner','tech','cond']
    key=col+'_idsupp'
    Bv=d[(d.status=='ok')&(d[col+'_status']=='ok')][ids+[key]]
    rows=[]
    for q in('q90','q75','q50'):
        Jq=J[(J.q.astype(str)==q)&(J[col+'_status']=='ok')][ids+[key]]
        x=Bv.merge(Jq,on=ids,suffixes=('_0','_q'))
        w0=x.groupby(['image','tech','cond'])[key+'_0'].mean().unstack(['tech','cond'])
        wq=x.groupby(['image','tech','cond'])[key+'_q'].mean().unstack(['tech','cond'])
        for t in T7:
            for c in('blackbox','whitebox'):
                s=(w0[(t,c)]-w0[(t,'noise')]).dropna().index
                d0=(w0[(t,c)]-w0[(t,'noise')]).loc[s]; dq=(wq[(t,c)]-wq[(t,'noise')]).loc[s]
                rows.append(dict(model=m,tech=t,q=q,cond=c,n=len(s),gain0=d0.mean(),gain_q=dq.mean(),ci=boot(dq),kept=100*dq.mean()/d0.mean(),p=wilcoxon(dq).pvalue,val_q=wq[(t,c)].loc[s].mean(),noise_q=wq[(t,'noise')].loc[s].mean()))
    return rows
