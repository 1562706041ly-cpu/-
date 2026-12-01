"""Freeze the code: write code_manifest_A2_1.json with the sha256 of every code file of this folder
(*.py, tests/*.py, *.ps1, README.md, results_da1/*.csv). Run once when the code is final; every run script re-checks these hashes at start.
Usage (in the delivery folder): python make_manifest.py"""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXCLUDE = {'code_manifest_A2_1.json', 'check_PASS.txt'}


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def code_files():
    files = sorted(p for pat in ('*.py', '*.ps1', 'tests/*.py', 'README.md', 'results_da1/*.csv') for p in HERE.glob(pat))
    return [p.relative_to(HERE).as_posix() for p in files if p.name not in EXCLUDE]


if __name__ == '__main__':
    out = {'format': 'A2.1 code manifest', 'files': {n: sha(HERE / n) for n in code_files()}}
    (HERE / 'code_manifest_A2_1.json').write_text(json.dumps(out, indent=1), encoding='utf-8')
    print(f'{len(out["files"])} files written to code_manifest_A2_1.json')
