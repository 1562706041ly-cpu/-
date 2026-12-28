"""Merge the N1 data parts into D:\\ab\\n1\\data and check sha256. Usage: python merge_n1_data.py <unzipped data folder> [D:\\ab\\n1\\data]"""
import hashlib, json, os, sys
src = sys.argv[1]; dst = sys.argv[2] if len(sys.argv) > 2 else r'D:\ab\n1\data'
os.makedirs(dst, exist_ok=True)
man = json.load(open(os.path.join(src, 'manifest_n1_data.json')))
for name, info in man.items():
    out = os.path.join(dst, name); h = hashlib.sha256()
    with open(out, 'wb') as fo:
        for p in info['parts']:
            b = open(os.path.join(src, p), 'rb').read(); fo.write(b); h.update(b)
    ok = h.hexdigest() == info['sha256']
    print(f'{name}: {"OK" if ok else "SHA256 MISMATCH"}')
    if not ok: sys.exit('STOP: sha256 mismatch')
print('all files OK ->', dst)
