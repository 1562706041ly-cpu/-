import json,glob,os,numpy as np,collections
M=['H','acc_known','rec_unknown','acc_unknown_clu','clu_given_rej','nmi','ari','kerr','shift']
# kerr 在 run_p1.py 中已是 |K_hat-3|，此处不再变换（修正 v1 汇总的二次 abs(x-3) 错误）
# clu_given_rej = acc_unknown_clu / rec_unknown：事后诊断，去掉拒识率的影响（登记未列）
def val(e,m):
    if m=='clu_given_rej': return e['acc_unknown_clu']/e['rec_unknown'] if e['rec_unknown']>0 else 0.0
    return e[m]
def ds(u):
    for p,n in [('100to','pump'),('2000to','motor'),('g3000','gearM'),('h40','HUST'),('mcc5H','gearH')]:
        if u.startswith(p): return n
R=collections.defaultdict(list)
for f in sorted(glob.glob('runs/*.json')):
    d=json.load(open(f)); v=d['var']; row={}
    for m in M:
        row[('F0',m)]=val(v['F0'],m); row[('F1',m)]=val(v['F1'],m); row[('F2',m)]=val(v['F2'],m)
        f3=np.array([val(v[f'F3_{r}'],m) for r in range(20)])
        row[('F3',m)]=f3.mean(); row[('pct',m)]=(f3<row[('F1',m)]).mean()+0.5*(f3==row[('F1',m)]).mean()
    st=d['stable_types']; tot=sum(st.values()); al=d['all_types']; ta=sum(al.values())
    for k in st: row[('st',k)]=st[k]/tot; row[('all',k)]=al[k]/ta
    R[d['unit']].append(row)
units=sorted(R); U={u:{k:np.mean([r[k] for r in R[u]]) for k in R[u][0]} for u in units}
rng=np.random.default_rng(0)
def boot(x):
    x=np.asarray(x); idx=rng.integers(0,len(x),(10000,len(x))); b=x[idx].mean(1)
    return x.mean(),np.percentile(b,2.5),np.percentile(b,97.5)
out={}
groups={'all':units}
for u in units: groups.setdefault(ds(u),[]).append(u)
L=[]
for g,us in groups.items():
    L.append(f'\n## {g} (n={len(us)} 单元)')
    L.append('| 指标 | F0 | F1 | F2 | F3均值 | F1−F0 [95%] | F2−F0 [95%] | F1−F3 [95%] | F1在F3中分位 |')
    L.append('|---|---|---|---|---|---|---|---|---|')
    for m in M:
        a={F:np.array([U[u][(F,m)] for u in us]) for F in ['F0','F1','F2','F3','pct']}
        r=[boot(a['F1']-a['F0']),boot(a['F2']-a['F0']),boot(a['F1']-a['F3'])]
        out[f'{g}/{m}']={'F0':a['F0'].mean(),'F1':a['F1'].mean(),'F2':a['F2'].mean(),'F3':a['F3'].mean(),'d10':r[0],'d20':r[1],'d13':r[2],'pct':a['pct'].mean()}
        mm={'kerr':'|K̂−3|','clu_given_rej':'未知聚类/未知召回（事后诊断）'}.get(m,m)
        L.append(f"| {mm} | {a['F0'].mean():.3f} | {a['F1'].mean():.3f} | {a['F2'].mean():.3f} | {a['F3'].mean():.3f} | "+' | '.join(f'{x[0]:+.3f} [{x[1]:+.3f},{x[2]:+.3f}]' for x in r)+f" | {a['pct'].mean():.2f} |")
    L.append('稳定组类型占比 vs 全部特征：'+'，'.join(f"{k} {np.mean([U[u][('st',k)] for u in us]):.2f}/{np.mean([U[u][('all',k)] for u in us]):.2f}" for k in ['time','spectrum','envelope','other']))
open('summary_p1.md','w').write('# p1 汇总（单元=3种子均值，配对自助10000次，default_rng(0)）\n\n修正记录：第一版把 run_p1.py 中已算好的 kerr=|K̂−3| 又做了一次 abs(x−3)，|K̂−3| 一行作废；本版已改正，其他登记指标数值不变。clu_given_rej 为事后诊断，不属于登记指标。\n'+'\n'.join(L)+'\n')
json.dump(out,open('summary_p1.json','w'),indent=1)
print('\n'.join(L))
