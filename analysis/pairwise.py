exec(open('vs_lab.py').read().split("rows=[]")[0])   # reuse loaders and W
import itertools
rows=[]
for m,w in W.items():
    rr=[]
    for c in ('whitebox','blackbox'):
        g={t:w[(t,c)]-w[(t,'noise')] for t in T7}
        for a,b in itertools.combinations(T7,2):
            diff=(g[b]-g[a]).dropna()
            rr.append(dict(model=m,cond=c,a=a,b=b,n=len(diff),gain_a=g[a].loc[diff.index].mean(),gain_b=g[b].loc[diff.index].mean(),diff=diff.mean(),p=wilcoxon(diff).pvalue))
    adj=holm([r['p'] for r in rr])
    for r,pa in zip(rr,adj): r['p_holm']=pa; r['rel%']=100*r['diff']/max(abs(r['gain_a']),abs(r['gain_b']))
    rows+=rr
P=pd.DataFrame(rows); P.to_csv('pairwise_final.csv',index=False)
L=['rgb','dct','pv_rgb']
q=P[P.a.isin(L)&P.b.isin(L)]
print(q[['model','cond','a','b','gain_a','gain_b','rel%','p_holm']].round(4).to_string())
print('\nvariant vs parent'); print(P[((P.a=='dct')&(P.b=='dct_p'))|((P.a=='pv_rgb')&(P.b=='pv_rgb_p'))][['model','cond','a','b','rel%','p_holm']].round(4).to_string())
print('\nlab3 vs luminance (swappers)'); print(P[(P.a=='lab3')&P.b.isin(L)&P.model.isin(['simswap','inswapper','ghost'])][['model','cond','b','rel%','p_holm']].round(4).to_string())
