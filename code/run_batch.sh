#!/bin/bash
# usage: bash run_batch.sh "v2 C1 1" "v3 C1 1" ...   (4 in parallel x 2 threads; foreground)
cd /projects/sandbox/.work/stage1-explore/code
export PYTHONPATH=/projects/sandbox/.work/stage1-explore/pk PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 NT=2
job() { s=$(date +%s); python3 s1.py $1 $2 $3 > ../logs/$1_$2_f$3.txt 2>&1; echo "exit=$? secs=$(( $(date +%s)-s ))" >> ../logs/$1_$2_f$3.txt; }
export -f job
printf "%s\n" "$@" | xargs -P 4 -L1 bash -c 'job $0 $1 $2'
