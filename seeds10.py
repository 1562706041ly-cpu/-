import json, numpy as np, guide2, mv1
rows=[]
for sp in mv1.SPL:
    for seed in range(10):
        r=guide2.one(sp,seed,'S3')
        rows.append(dict(split=sp,seed=seed,H0=r['H0'],G2=r['G2'],G1=r['G1']))
        print(sp,seed,'H0=%.3f G2=%.3f'%(r['H0']['H'],r['G2']['H']),flush=True)
json.dump(rows,open('results_seeds10.json','w'),indent=1)
keys=['H','acc_known','rec_unknown','acc_unknown_clu','nmi']
L=['arm   '+'  '.join(f'{k:>15s}' for k in keys)]
for a in ('H0','G1','G2'):
    L.append(f'{a:5s} '+'  '.join(f"{np.mean([r[a][k] for r in rows]):15.3f}" for k in keys))
d=np.array([r['G2']['H']-r['H0']['H'] for r in rows])
L.append(f'\nS3-G2 - H0: 均值 {d.mean():+.4f}; 严格高/同/低 {int((d>1e-9).sum())}/{int((abs(d)<=1e-9).sum())}/{int((d<-1e-9).sum())} (共 {len(d)})')
per={sp:np.mean([r['G2']['H']-r['H0']['H'] for r in rows if r['split']==sp]) for sp in mv1.SPL}
L.append('每划分平均差: '+'  '.join(f'{k}={v:+.3f}' for k,v in per.items()))
L.append('每划分 H0/G2: '+'  '.join(f"{sp}={np.mean([r['H0']['H'] for r in rows if r['split']==sp]):.3f}/{np.mean([r['G2']['H'] for r in rows if r['split']==sp]):.3f}" for sp in mv1.SPL))
pv=np.array(list(per.values())); g=np.random.default_rng(0)
bs=[g.choice(pv,6,replace=True).mean() for _ in range(10000)]
L.append(f'按划分 bootstrap 95% 区间: [{np.percentile(bs,2.5):+.4f}, {np.percentile(bs,97.5):+.4f}]')
L.append(f'划分平均差 >= 0 的划分数: {int((pv>=-1e-12).sum())}/6')
sd={sp:np.std([r['G2']['H'] for r in rows if r['split']==sp]) for sp in mv1.SPL}
L.append('每划分 G2 的 H 跨种子标准差: '+'  '.join(f'{k}={v:.3f}' for k,v in sd.items()))
txt='\n'.join(L); open('summary_seeds10.txt','w',encoding='utf-8').write(txt+'\n'); print(txt)
