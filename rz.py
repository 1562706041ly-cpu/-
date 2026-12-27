import urllib.request, io, zipfile
UA = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36'}
class RF(io.RawIOBase):
    def __init__(s, url):
        r = urllib.request.urlopen(urllib.request.Request(url, method='HEAD', headers=UA))
        s.size = int(r.headers['Content-Length']); s.url = r.geturl(); s.pos = 0
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.pos
    def seek(s, o, w=0):
        s.pos = o if w == 0 else (s.pos + o if w == 1 else s.size + o); return s.pos
    def read(s, n=-1):
        if n < 0: n = s.size - s.pos
        if n == 0 or s.pos >= s.size: return b''
        end = min(s.size, s.pos + n) - 1
        for k in range(5):
            try:
                d = urllib.request.urlopen(urllib.request.Request(s.url, headers=dict(UA, Range=f'bytes={s.pos}-{end}')), timeout=120).read(); break
            except Exception:
                if k == 4: raise
        s.pos += len(d); return d
    def readinto(s, b):
        d = s.read(len(b)); b[:len(d)] = d; return len(d)
GEAR = 'https://data.mendeley.com/public-files/datasets/p92gj2732w/files/8c075bf0-d8f5-42f0-a8dc-365f5be0b909/file_downloaded'
def open_gear():
    return zipfile.ZipFile(io.BufferedReader(RF(GEAR), buffer_size=1 << 20))
