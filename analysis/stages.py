exec(open('pool.py').read())
rng2=np.random.default_rng(1)
def diffci(a,b,B=10000):
    a,b=np.asarray(a),np.asarray(b)
    ia=rng2.integers(0,len(a),(B,len(a))); ib=rng2.integers(0,len(b),(B,len(b)))
    return np.percentile(a[ia].mean(1)-b[ib].mean(1),[2.5,97.5])
def per_source(d,key,okcol=None):
    d=d[d.status=='ok']
    if okcol: d=d[d[okcol]=='ok']
    w=d.groupby(['stage','image','tech','cond'])[key].mean().unstack(['tech','cond'])
    return w
rows=[]
def add(m,w,metric):
    for t in T7:
        for c in ('blackbox','whitebox'):
            x=(w[(t,c)]-w[(t,'noise')]).dropna()
            p=x.xs('pilot',level='stage'); q=x.xs('main',level='stage')
            lo,hi=diffci(q,p); cp,cq=boot(p),boot(q)
            rows.append(dict(model=m,metric=metric,tech=t,cond=c,n_pilot=len(p),n_main=len(q),pilot=p.mean(),pilot_lo=cp[0],pilot_hi=cp[1],
                             main=q.mean(),main_lo=cq[0],main_hi=cq[1],diff=q.mean()-p.mean(),diff_lo=lo,diff_hi=hi,agree=lo<=0<=hi,ci_overlap=max(cp[0],cq[0])<=min(cp[1],cq[1])))
for m in ('stargan','aggan','fpgan'):
    d=load(m,True); key='star_inloop_rel' if m=='stargan' else 'ed_inloop_rel'
    add(m,per_source(d,key),'r_f')
dS=load('simswap',False); dG=load('ghost',False); dI,_=insw_fallback(load('inswapper',False))
for m,col,d in (('simswap','sim',dS),('ghost','ghost',dG),('inswapper','insw',dI)):
    add(m,per_source(d,col+'_idsupp',col+'_status'),'delta_l')
S=pd.DataFrame(rows); S.to_csv('stages_pilot_main.csv',index=False)
print(S.groupby('model')[['agree','ci_overlap']].mean().round(2))
print('agree overall', S.agree.mean().round(3), S.agree.sum(), len(S), '| overlap', S.ci_overlap.sum())
main5=S[S.tech.isin(['lab','lab3','rgb','dct','pv_rgb'])]
print('main5 agree', main5.agree.sum(), len(main5))
print(S[~S.agree][['model','tech','cond','pilot','main','diff','diff_lo','diff_hi']].round(3).to_string())
