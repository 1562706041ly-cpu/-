"""cmp-cs-v1: merge the float16 parts of the 6 cross-speed split files and check every sha256.

Usage (from the folder that contains this script):
    python merge_cmp_v1.py [--dest DIR]
Reads parts_sha256_cmp_v1.json next to this script, checks the sha256 of every part in parts\\, concatenates the parts
into DEST\\cs_<combo>_fold<f>_f16.npz (default DEST = this folder\\splits_f16), checks the sha256 of every merged file,
opens each merged file once (keys and shapes) and prints RESULT: ALL OK. Exit code 1 on any mismatch (a bad merged file is
deleted). Uses only the Python standard library and numpy.
The merged files hold X_src / X_tgt as float16 (cast from the float32 originals); every other key is identical.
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


def check_npz(path):
    import numpy as np
    d = np.load(path, allow_pickle=False)
    need = ('X_src', 'y_src', 'lab_src', 'meta_src', 'X_tgt', 'y_tgt', 'part_tgt', 'meta_tgt', 'known_labels', 'unknown_labels')
    miss = [k for k in need if k not in d.files]
    if miss:
        return f'missing keys {miss}'
    if d['X_src'].shape[1:] != (4, 2048) or d['X_tgt'].shape[1:] != (4, 2048):
        return f'bad shapes {d["X_src"].shape} {d["X_tgt"].shape}'
    if str(d['source_domain']) != '100' or str(d['target_domain']) != '50':
        return 'wrong domains'
    return f'ok X_src {d["X_src"].shape} {d["X_src"].dtype}, X_tgt {d["X_tgt"].shape}, labelled {int(d["lab_src"].sum())}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dest', default=os.path.join(HERE, 'splits_f16'))
    a = ap.parse_args()
    with open(os.path.join(HERE, 'parts_sha256_cmp_v1.json'), encoding='utf-8') as f:
        man = json.load(f)
    os.makedirs(a.dest, exist_ok=True)
    bad = 0
    for name, d in man['files'].items():
        out = os.path.join(a.dest, name)
        if os.path.exists(out) and sha256_file(out) == d['merged_sha256']:
            print(f'OK (already merged) {name}')
            continue
        pbad = 0
        for p in d['parts']:
            fp = os.path.join(HERE, p['file'])
            if not os.path.exists(fp):
                print(f'FAIL missing part {p["file"]}')
                pbad += 1
                continue
            s = sha256_file(fp)
            if s != p['sha256']:
                print(f'FAIL part {p["file"]}: sha256 {s} != {p["sha256"]}')
                pbad += 1
        if pbad:
            bad += pbad
            continue
        with open(out, 'wb') as g:
            for p in d['parts']:
                with open(os.path.join(HERE, p['file']), 'rb') as f:
                    g.write(f.read())
        s = sha256_file(out)
        if s != d['merged_sha256']:
            print(f'FAIL merged {name}: sha256 {s} != {d["merged_sha256"]}')
            os.remove(out)
            bad += 1
            continue
        print(f'OK {name} {s}')
    if not bad:
        for name in man['files']:
            msg = check_npz(os.path.join(a.dest, name))
            print(f'  {name}: {msg}')
            if not msg.startswith('ok'):
                bad += 1
    print(f'merged files in: {os.path.abspath(a.dest)}')
    print('RESULT: ALL OK' if bad == 0 else f'RESULT: {bad} FAILURES')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
