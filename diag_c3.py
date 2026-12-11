import json, numpy as np, guide2 as G, mv1
SP='C3_folda'
rows=[r for r in json.load(open('results_seeds10.json')) if r['split']==SP]
print('== 指标拆解 (10 种子)')
for k in ('H','acc_known','rec_unknown','acc_unknown_clu'):
    a=np.array([r['H0'][k] for r in rows]); b=np.array([r['G2'][k] for r in rows])
    print(f'{k:16s} H0 {a.mean():.3f}  G2 {b.mean():.3f}  差 {b.mean()-a.mean():+.3f}  | 逐种子差 '+' '.join(f'{x:+.2f}' for x in b-a))
m=mv1.split_meta(SP); names=np.load(f'{mv1.SPLIT_DIR}/cs_{SP}.npz')['class_names']
print('类别:',list(names),'已知',m['known'],'未知',m['unknown'])
Fs,Ft=G.handcraft(SP)
for seed in range(10):
    la,vmap,group,dist,h0,(Xs,Xa,Xe),E,Ss,Sa,d=G.v1_decisions(SP,seed,Fs,Ft)
    y,keep=G.pseudo_labels_strict(la,vmap,group,dist,E,Ss,Sa,d,'S3')
    ya=m['ya']; cnt=np.array([np.bincount(ya[la==q],minlength=5) for q in range(10)])
    best={c:min([q for q in vmap if vmap[q]==c],key=lambda q:(E[q,c],q)) for c in set(vmap.values())}
    info=[]
    for c,q in sorted(best.items()):
        comp=cnt[q]; info.append(f'类{c}({names[c]})->簇{q} 成分{comp.tolist()} 主类={names[comp.argmax()]}')
    kn=keep&(y<2); acc=(y[kn]==ya[kn]).mean()
    # v1 判定: 已知簇的真实主类
    judged=[(q,vmap[q],names[cnt[q].argmax()]) for q in vmap]
    wrong=[(q,c,mj) for q,c,mj in judged if mj!=names[c]]
    print(f'seed {seed}: H0={rows[seed]["H0"]["H"]:.3f} G2={rows[seed]["G2"]["H"]:.3f} | 已知PL正确率 {acc:.2f} n={kn.sum()} | '+'; '.join(info)+f' | v1 判为已知但主类不符的簇: {wrong}')
