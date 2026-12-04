import numpy as np,glob,re,sys,json
out={}
for f in sorted(glob.glob('*.csv')):
    sp=re.search(r'Motor-2_(\d+)_time-(.*)-ch1\.csv',f); key=(sp.group(1),sp.group(2))
    with open(f) as fh:
        hdr=fh.readline().rstrip('\n').split(','); nc=len(hdr)-1
        ss=np.zeros(nc); n=0
        while True:
            lines=fh.readlines(64*1024*1024)
            if not lines: break
            a=np.loadtxt(lines,delimiter=',',dtype=np.float32)[:,1:]
            a=a-a.mean(0); ss+= (a.astype(np.float64)**2).sum(0); n+=len(a)
    rms=np.sqrt(ss/n)
    out['|'.join(key)]=dict(ncol=nc,nrow=n,rms=rms.round(4).tolist())
    print(key, nc, n, 'rms min %.4f med %.4f max %.4f'%(rms.min(),np.median(rms),rms.max()), flush=True)
json.dump(out,open('../counts.json','w'))
