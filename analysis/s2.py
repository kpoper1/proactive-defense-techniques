import pandas as pd, numpy as np
import os
H=os.environ.get('RESULTS_DIR','../results/')
T7=['lab','lab3','rgb','dct','pv_rgb','dct_p','pv_rgb_p']
rows=[]
for m in ['simswap','inswapper','ghost','stargan','aggan','fpgan']:
    pre=H+('merged/' if m in ('stargan','aggan','fpgan') else '')
    b=pd.concat([pd.read_csv(f'{pre}{m}_batch_{s}.csv') for s in ('pilot','main')]).drop_duplicates('key',keep='last')
    b=b[b.status=='ok'].drop_duplicates(['image','tech','cond'])
    s=pd.concat([pd.read_csv(f'{pre}{m}_ssim_{st}.csv') for st in ('pilot','main')]).drop_duplicates(['image','tech','cond'],keep='last')
    x=b.merge(s[['image','tech','cond','face_ssim','box_ssim']],on=['image','tech','cond'],how='left')
    g=x.groupby(['tech','cond']).agg(n=('image','nunique'),psnr=('psnr','mean'),psnr_min=('psnr','min'),lpips=('lpips','mean'),de00=('de00','mean'),fssim=('face_ssim','mean'),bssim=('box_ssim','mean')).reset_index()
    g['model']=m; rows.append(g)
V=pd.concat(rows); V.to_csv('visibility_all_rows.csv',index=False)
sw=V[V.model.isin(['simswap','inswapper','ghost'])].pivot_table(index=['model','tech'],columns='cond',values='psnr')
print('swappers |BB-WB| psnr max', (sw.blackbox-sw.whitebox).abs().max().round(3))
al=V.pivot_table(index=['model','tech'],columns='cond',values='psnr'); print('all |BB-WB| max', (al.blackbox-al.whitebox).abs().max().round(3), ' noise-WB range', (al.noise-al.whitebox).min().round(2),(al.noise-al.whitebox).max().round(2))
print('min psnr per cond', V.groupby('cond').psnr_min.min().round(3).to_dict())
print(V[V.fssim.isna()][['model','tech','cond']].head())
print(V.groupby('cond')[['psnr','lpips','de00','fssim','bssim']].agg(['min','max']).round(3).to_string())
