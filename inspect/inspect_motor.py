"""Motor inspection: reads ONLY columns 1 (key-phase 'speed') and 2 (torque) of every torque_circulation CSV.
Vibration / current columns are parsed by np.loadtxt usecols only, never stored or summarised."""
import rzip, numpy as np, io, json, re, time
FS=12800
z=rzip.open_zip('MCC5-THU Motor_torque_circulation.zip')
RX=re.compile(r'^(.*)_torque_circulation_(\d+)Nm_(\d+)rpm(?:_(\d+)d?)?\.csv$')
out=[]
for inf in z.infolist():
    n=inf.filename.split('/')[-1]
    if not n.endswith('.csv') or n.startswith('._'): continue
    m=RX.match(n); cls,tag,nom=m.group(1),int(m.group(2)),int(m.group(3))
    t0=time.time()
    a=np.loadtxt(io.BytesIO(z.read(inf.filename)),delimiter=',',usecols=(1,2))
    sp,tq=a[:,0],a[:,1]
    b=sp>2.0; rise=np.where(b[1:]&~b[:-1])[0]+1
    rpm=60/(np.diff(rise)/FS); mid=rise[1:]/FS
    g=np.arange(0,len(sp)/FS,0.25)
    r=np.interp(g,mid,rpm) if len(rise)>2 else np.zeros_like(g)
    t=tq[:len(g)*int(FS*0.25)].reshape(len(g),-1).mean(1)
    out.append(dict(file=n,cls=cls,tag=tag,nom=nom,rows=len(sp),n_pulse=int(len(rise)),
        rpm_q=[round(float(x),1) for x in np.percentile(rpm,[1,50,99])] if len(rpm) else None,
        sp_max=float(sp.max()),rpm_025=np.round(r,1).tolist(),tq_025=np.round(t,4).tolist()))
    print(len(out),n,out[-1]['n_pulse'],out[-1]['rpm_q'],round(time.time()-t0,1),flush=True)
json.dump(out,open('inspect_motor.json','w'))
