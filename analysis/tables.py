import pandas as pd, numpy as np
U=pd.read_csv('pooled_n100_uncompressed_final.csv'); J=pd.read_csv('pooled_n100_jpeg_kept_final.csv')
C=pd.read_csv('cross_block_final.csv'); V=pd.read_csv('valid_final.csv')
T7=['lab','lab3','rgb','dct','pv_rgb','dct_p','pv_rgb_p']
tt=lambda t:'\\texttt{'+t.replace('_','\\_')+'}'
def ci(a):
    a=[float(x) for x in a.strip('[]').split()]; return f"[{a[0]:.2f}, {a[1]:.2f}]"
# editors
out=[]
for m,lab in (('stargan','StarGAN'),('aggan','AGGAN'),('fpgan','FPGAN')):
    d=U[U.model==m].set_index('tech')
    for i,t in enumerate(T7):
        if t=='dct_p': out.append('\\cmidrule(l){2-9}')
        r=d.loc[t]; k='n/a' if r['kappa%']<0 else f"{r['kappa%']:.1f}"
        out.append(f"{lab if i==0 else ''} & {tt(t)} & {r.noise:.2f} & {r.blackbox:.2f} & {r.bl_minus_noise:+.2f} {ci(r.bl_ci)} & {r.whitebox:.2f} & {r.wh_minus_noise:+.2f} {ci(r.wh_ci)} & {k} & {r.succ_noise*100:.0f} / {r.succ_bb*100:.0f} / {r.succ_wb*100:.0f} \\\\")
    out.append('\\midrule')
open('t_editors.tex','w').write('\n'.join(out[:-1]))
# swappers
out=[]
for m,lab in (('simswap','SimSwap'),('inswapper','InSwapper'),('ghost','GHOST')):
    d=U[U.model==m].set_index('tech')
    for i,t in enumerate(T7):
        if t=='dct_p': out.append('\\cmidrule(l){2-10}')
        r=d.loc[t]; nl=lab if i==0 else (f"($n = {int(r.blackbox_n)}$)" if i==1 else '')
        enc_star='$^\\ast$' if m=='inswapper' else ''
        out.append(f"{nl} & {tt(t)} & {r.noise:.3f} & {r.blackbox:.3f} & {r.whitebox:.3f} & {r['kappa%']:.0f} & {r.block_bb*100:.0f} & {r.block_wb*100:.0f} & {r.enc_bb:.2f}{enc_star} & {r.enc_wb:.2f}{enc_star} \\\\")
    out.append('\\midrule')
open('t_swappers.tex','w').write('\n'.join(out[:-1]))
# visibility
rows=[]
for t in T7:
    cells=[f"{U[(U.model==m)&(U.tech==t)].psnr_wb.iloc[0]:.2f} / {U[(U.model==m)&(U.tech==t)].lpips_wb.iloc[0]:.3f}" for m in ['simswap','inswapper','ghost','stargan','aggan','fpgan']]
    rows.append(tt(t)+' & '+' & '.join(cells)+' \\\\'+('\n\\midrule' if t=='pv_rgb' else ''))
open('t_vis.tex','w').write('\n'.join(rows))
# jpeg
rows=[]; w=J[J.cond=='whitebox']
for m,lab in (('simswap','SimSwap'),('inswapper','InSwapper'),('ghost','GHOST'),('stargan','StarGAN'),('aggan','AGGAN'),('fpgan','FPGAN')):
    cells=['/'.join(f"{w[(w.model==m)&(w.tech==t)&(w.q==q)].kept.iloc[0]:.0f}" for q in ('q90','q75','q50')) for t in T7]
    rows.append(lab+' & '+' & '.join(cells[:5])+' & '+' & '.join(cells[5:])+' \\\\'+('\n\\midrule' if m=='ghost' else ''))
open('t_jpeg.tex','w').write('\n'.join(rows))
# cross (lab / rgb)
key={'SimSwap':'sim','InSwapper':'insw','GHOST':'ghost'}
rows=[]
for b in ('SimSwap','InSwapper','GHOST'):
    for c,lab in (('blackbox','BB'),('whitebox','WB')):
        x=C[(C.batch==b)&(C.cond==c)].set_index('tech')
        cells=[]
        for col in ('SimSwap','InSwapper','GHOST'):
            k=key[col]
            own = (col==b and c=='whitebox') or (col=='SimSwap' and not (b=='SimSwap' and c=='blackbox'))
            cells.append(f"{x.loc['lab',k]:.0f} / {x.loc['rgb',k]:.0f}"+('$^\\ast$' if own else ''))
        rows.append(f"{b if lab=='BB' else ''} & {lab} & "+' & '.join(cells)+' \\\\')
open('t_cross.tex','w').write('\n'.join(rows))
print(open('t_cross.tex').read()); print(open('t_swappers.tex').read()[:1200])
