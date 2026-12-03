exec(open('pool.py').read())
import warnings; warnings.filterwarnings('ignore')
def wide_sw(col,d):
    d=d[d.status=='ok']; x=d[d[col+'_status']=='ok']
    return x.groupby(['image','tech','cond'])[col+'_idsupp'].mean().unstack(['tech','cond'])
def wide_ed(m):
    d=load(m,True); d=d[d.status=='ok']; p='star' if m=='stargan' else 'ed'
    return d.pivot_table(index='image',columns=['tech','cond'],values=f'{p}_inloop_rel')
dS=load('simswap',False); dG=load('ghost',False); dI,_=insw_fallback(load('inswapper',False))
W={'simswap':wide_sw('sim',dS),'inswapper':wide_sw('insw',dI),'ghost':wide_sw('ghost',dG),
   'stargan':wide_ed('stargan'),'aggan':wide_ed('aggan'),'fpgan':wide_ed('fpgan')}
rows=[]
for m,w in W.items():
    rr=[]
    for c in ('whitebox','blackbox'):
        gl=w[('lab',c)]-w[('lab','noise')]
        for t in T7[1:]:
            gt=w[(t,c)]-w[(t,'noise')]
            diff=(gt-gl).dropna()
            r=dict(model=m,cond=c,tech=t,n=len(diff),lab_gain=gl.loc[diff.index].mean(),tech_gain=gt.loc[diff.index].mean(),
                   diff=diff.mean(),ci=boot(diff),p=wilcoxon(diff).pvalue)
            r['ratio%']=100*r['tech_gain']/r['lab_gain']
            rr.append(r)
    a=holm([r['p'] for r in rr])
    for r,pa in zip(rr,a): r['p_holm']=pa
    rows+=rr
R=pd.DataFrame(rows)
R['lo']=R.ci.map(lambda c:c[0]); R['hi']=R.ci.map(lambda c:c[1])
R.drop(columns='ci').to_csv('vs_lab_final.csv',index=False)
pd.set_option('display.width',200)
print(R[['model','cond','tech','n','lab_gain','tech_gain','diff','lo','hi','p_holm','ratio%']].round(4).to_string())
