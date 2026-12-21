import urllib.request, io, zipfile, sys
class RF(io.RawIOBase):
    def __init__(s,url):
        s.url=url; s.pos=0
        r=urllib.request.urlopen(urllib.request.Request(url,method='HEAD')); s.size=int(r.headers['Content-Length']); s.url=r.geturl()
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.pos
    def seek(s,o,w=0):
        s.pos = o if w==0 else (s.pos+o if w==1 else s.size+o); return s.pos
    def read(s,n=-1):
        if n<0: n=s.size-s.pos
        if n==0 or s.pos>=s.size: return b''
        end=min(s.size,s.pos+n)-1
        r=urllib.request.urlopen(urllib.request.Request(s.url,headers={'Range':f'bytes={s.pos}-{end}'}))
        d=r.read(); s.pos+=len(d); return d
    def readinto(s,b):
        d=s.read(len(b)); b[:len(d)]=d; return len(d)
BASE='https://huggingface.co/datasets/Samlzy/MCC5-THU-Motor/resolve/main/'
def open_zip(name):
    return zipfile.ZipFile(io.BufferedReader(RF(BASE+urllib.parse.quote(name)),buffer_size=1<<16))
if __name__=='__main__':
    import urllib.parse
    for nm in ['MCC5-THU Motor_speed_circulation.zip','MCC5-THU Motor_torque_circulation.zip']:
        z=open_zip(nm); L=z.infolist()
        with open(nm.split('_')[1].split('.')[0]+'_list.txt','w') as f:
            for i in L: f.write(f'{i.filename}\t{i.file_size}\t{i.compress_size}\n')
        print(nm,len(L))
