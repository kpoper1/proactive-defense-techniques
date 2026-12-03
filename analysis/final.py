exec(open('pool.py').read())
out={}
# ---------- editors (merged)
rows=[]
for m in ('stargan','aggan','fpgan'): rows+=editor(m,merged=True)
# ---------- swappers
dS=load('simswap',False); dG=load('ghost',False); dI0=load('inswapper',False)
dI,nI=insw_fallback(dI0)                       # InSwapper batch, own column with fallback
dS2,nS=insw_fallback(dS,'simswap'); dG2,nG=insw_fallback(dG,'ghost')   # InSwapper control columns
print('fallback rows replaced: insw',nI,'sim ctl',nS,'ghost ctl',nG)
rows+=swapper('simswap','sim',dS)+swapper('ghost','ghost',dG)+swapper('inswapper','insw',dI)
U=holm_fill(rows)
U['kappa%']=100*(U.blackbox-U.noise)/(U.whitebox-U.noise)
U.to_csv('pooled_n100_uncompressed_final.csv',index=False)
# ---------- JPEG
jr=[]
for m in ('stargan','aggan','fpgan'):
    d=load(m,True); d=d[d.status=='ok']; key='star_inloop_rel' if m=='stargan' else 'ed_inloop_rel'
    Bw=d.pivot_table(index='image',columns=['tech','cond'],values=key)
    J=pd.concat([pd.read_csv(f'{H}merged/{m}_jpeg_{s}.csv') for s in('pilot','main')])
    jr+=jpeg_rows(m,key,J,Bw)
for m,col,d in (('simswap','sim',dS),('ghost','ghost',dG)):
    J=pd.concat([pd.read_csv(f'{H}{m}_jpeg_{s}.csv') for s in('pilot','main')]); jr+=jpeg_rows_sw(m,col,d,J)
J0=pd.concat([pd.read_csv(f'{H}inswapper_jpeg_{s}.csv') for s in('pilot','main')])
JP=pd.concat([pd.read_csv(f'{H}inswapper_pad_jpeg_{s}.csv') for s in('pilot','main')])
JI=pd.concat([J0[~J0.image.isin(set(JP.image))],JP])
jr+=jpeg_rows_sw('inswapper','insw',dI,JI)
JJ=pd.DataFrame(jr)
for m,g in JJ.groupby('model'):
    JJ.loc[g.index,'p_holm']=holm(g.p)
JJ.to_csv('pooled_n100_jpeg_kept_final.csv',index=False)
# ---------- cross table
def block(d,col,t,c):
    x=d[(d.status=='ok')&(d[col+'_status']=='ok')&(d.tech==t)&(d.cond==c)]; return 100*x[col+'_blocked'].astype(float).mean(), len(x)
cr=[]
for b,d in (('SimSwap',dS2),('InSwapper',dI),('GHOST',dG2)):
    for c in ('blackbox','whitebox'):
        for t in ['lab','lab3','rgb','dct','pv_rgb','dct_p','pv_rgb_p']:
            r=dict(batch=b,cond=c,tech=t)
            for col in ('sim','insw','ghost'): r[col],r[col+'_n']=block(d,col,t,c)
            cr.append(r)
CR=pd.DataFrame(cr); CR.to_csv('cross_block_final.csv',index=False)
# ---------- valid statuses (own column)
vs=[]
for m,col,d in (('simswap','sim',dS),('inswapper','insw',dI),('ghost','ghost',dG)):
    for c in ('noise','blackbox','whitebox'):
        x=d[d.cond==c]; vc=x[col+'_status'].value_counts()
        vs.append(dict(model=m,cond=c,n=len(x),**{k:100*vc.get(k,0)/len(x) for k in ('ok','clean_fail','clean_not_transferred','protected_fail')},
                       src_valid=x[x[col+'_status']=='ok'].image.nunique()))
V=pd.DataFrame(vs); V.to_csv('valid_final.csv',index=False)
# ---------- reverse transfer to StarGAN
st=load('stargan',True); st=st[st.status=='ok']
sg=st.groupby(['tech','cond']).star_inloop_mae.mean()
rv=[]
for m in ('aggan','fpgan'):
    d=load(m,True); d=d[d.status=='ok']; g=d.groupby(['tech','cond']).star_inloop_mae.mean()
    for t in ['lab','lab3','rgb','dct','pv_rgb','dct_p','pv_rgb_p']:
        rv.append(dict(model=m,tech=t,rev=100*(g[(t,'whitebox')]-g[(t,'noise')])/(sg[(t,'whitebox')]-sg[(t,'noise')])))
RV=pd.DataFrame(rv); RV.to_csv('reverse_final.csv',index=False)
print(V.round(1).to_string()); print(RV.round(1).pivot(index='tech',columns='model',values='rev'))
