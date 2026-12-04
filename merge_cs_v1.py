"""Merge the float16 delivery parts of data-cs-v1 and check every sha256.

Usage:  python merge_cs_v1.py [--dest DIR]
  Reads parts_sha256_cs_v1.json next to this script, checks the sha256 of every part, concatenates the parts into
  DEST/<name>_f16.npz (default: this folder), checks the sha256 of the merged file and prints RESULT: ALL OK.
  Exit code 1 on any mismatch (the bad merged file is deleted).
The merged files hold X / X_src / X_tgt as float16 (cast from the float32 originals); all other keys are identical
to the originals.  Use X.astype(np.float32) when loading.
"""
import argparse
import hashlib
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dest', default=HERE)
    a = ap.parse_args()
    with open(os.path.join(HERE, 'parts_sha256_cs_v1.json'), encoding='utf-8') as f:
        man = json.load(f)
    os.makedirs(a.dest, exist_ok=True)
    bad = 0
    for name, d in man['files'].items():
        for p in d['parts']:
            s = sha256_file(os.path.join(HERE, p['file']))
            if s != p['sha256']:
                print(f'FAIL part {p["file"]}: sha256 {s} != {p["sha256"]}')
                bad += 1
        if bad:
            continue
        out = os.path.join(a.dest, name)
        with open(out, 'wb') as g:
            for p in d['parts']:
                with open(os.path.join(HERE, p['file']), 'rb') as f:
                    g.write(f.read())
        s = sha256_file(out)
        if s != d['merged_sha256']:
            print(f'FAIL merged {name}: sha256 {s} != {d["merged_sha256"]}')
            os.remove(out)
            bad += 1
        else:
            print(f'OK {name} {s}')
    print('RESULT: ALL OK' if bad == 0 else f'RESULT: {bad} FAILURES')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
