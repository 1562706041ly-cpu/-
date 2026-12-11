import numpy as np, guide2 as G, mv1, v33, v34
from sklearn.cluster import KMeans
SP='C3_folda'; m=mv1.split_meta(SP); part=m['part']; K=10
names=['healthy','soft foot','impeller','pump bearing','motor BPFI']
def preds(Fs,Ft,seed):
    Xs,Xa,Xe=mv1.standardize(Fs.astype(float),Ft[part==0].astype(float),Ft[part==1].astype(float))
    d=dict(Xs=Xs,Xa=Xa,Xe=Xe,ys=m['ys'],lab=m['lab'],ya=m['ya'],ye=m['ye'],inst_s=m['inst_s'],known=m['known'],unknown=m['unknown'])
    Ss,Sa,Se=v33.deshift(Xs,Xa,Xe); rho,_=v34.rho_source(Ss,d,seed); r=v34.run_K(Ss,Sa,Se,d,K,seed,rho)
    km=KMeans(n_clusters=K,n_init=10,random_state=seed).fit(Sa); assert v33.comp(km.labels_,m['ya'],K)==r['composition']
    pe=v33.nearest(Se,km.cluster_centers_); vm={int(q):v for q,v in r['OT']['vmap'].items()}
    return np.array([m['known'][vm[q]] if q in vm else -1 for q in pe]), r['OT']['eval']['H']
def g2feat(seed):
    Fs,Ft=G.handcraft(SP)
    la,vmap,group,dist,h0,(Xs,Xa,Xe),E,Ss,Sa,d=G.v1_decisions(SP,seed,Fs,Ft)
    y,keep=G.pseudo_labels_strict(la,vmap,group,dist,E,Ss,Sa,d,'S3')
    Ds,Da,De=G.deshift_nol2(Xs,Xa,Xe)
    net,_=G.train(np.concatenate([Ds[m['lab']],Da[keep]]),np.concatenate([m['ys'][m['lab']],y[keep]]),seed)
    Dt=np.zeros((len(Ft),Ds.shape[1])); Dt[part==0]=Da; Dt[part==1]=De
    Es,Et=G.emb(net,Ds),G.emb(net,Dt); w=np.sqrt(Ds.shape[1]/Es.shape[1])
    Cs=np.concatenate([Ds,w*Es/(Es.std(0).mean()/Ds.std(0).mean()+1e-12)],1); Ct=np.concatenate([Dt,w*Et/(Et.std(0).mean()/Dt.std(0).mean()+1e-12)],1)
    return Fs,Ft,Cs,Ct
ye=m['ye']; tot={}
for seed in range(10):
    Fs,Ft,Cs,Ct=g2feat(seed)
    p0,h0=preds(Fs,Ft,seed); p2,h2=preds(Cs,Ct,seed)
    line=[]
    for c in m['known']:
        mk=ye==c
        f=lambda p:(int((p[mk]==c).sum()), int((p[mk]==-1).sum()), int(((p[mk]>=0)&(p[mk]!=c)).sum()))
        a,b=f(p0),f(p2); line.append(f'{names[c]}(n={mk.sum()}): v1 对/拒/错类={a}  G2={b}')
        for k,(x,y_) in enumerate(zip(a,b)): tot[(c,k)]=tot.get((c,k),0)+y_-x
    print(f'seed {seed} H0={h0:.3f} G2={h2:.3f} | '+' | '.join(line))
print('10 种子累计 (G2 - v1): '+'; '.join(f"{names[c]} {['对','拒成未知','判成另一已知类'][k]} {v:+d}" for (c,k),v in sorted(tot.items())))

print('\n== 被拒的 healthy 窗口来自哪里 (seed 4)')
s=np.load(f'{mv1.SPLIT_DIR}/cs_{SP}.npz'); mt=s['meta_tgt'][part==1]
Fs,Ft,Cs,Ct=g2feat(4); p2,_=preds(Cs,Ct,4)
rej=(ye==0)&(p2==-1)
from collections import Counter
print('被拒:',Counter(zip(mt['installation'][rej],mt['record'][rej])))
print('T_eval healthy 各记录窗口数:',Counter(zip(mt['installation'][ye==0],mt['record'][ye==0])))
print('\n== 跨域距离 (人工特征, deshift+L2, 能量距离): 目标域各类 vs 源域 healthy / soft foot 有标签窗口')
Xs,Xa,Xe=mv1.standardize(Fs.astype(float),Ft[part==0].astype(float),Ft[part==1].astype(float)); Ss,Sa,_=v33.deshift(Xs,Xa,Xe)
P=[Ss[m['lab']&(m['ys']==k)] for k in (0,1)]
rng=np.random.default_rng(0)
for c in range(5):
    A=Sa[m['ya']==c]; A=A[rng.choice(len(A),min(300,len(A)),replace=False)]
    print(f'  目标 {names[c]:12s} -> 源 healthy {v33.energy(A,P[0]):.3f}   源 soft foot {v33.energy(A,P[1]):.3f}')
print(f'  源 healthy <-> 源 soft foot {v33.energy(P[0],P[1]):.3f}')
