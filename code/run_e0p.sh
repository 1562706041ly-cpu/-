#!/bin/bash
# usage: run_e0p.sh C1 1 [threads]
c=$1; f=$2; nt=${3:-4}
export PYTHONPATH=/projects/sandbox/.work/diag-explore/pk PYTHONUNBUFFERED=1 OMP_NUM_THREADS=$nt MKL_NUM_THREADS=$nt PUMP_DEVICE=cpu
tag=X_E0p_${c}_f${f}_seed0
start=$(date +%s)
python3 m2_paderborn_kr.py --data /projects/sandbox/data-v2-work/out_v2/motor2_100_ch1245_${c}_fold${f}.npz \
 --known 0,1 --unknown 2,3,4 --steps 1500 --warmup 300 --sup-steps 600 --device cpu \
 --k-score denergy --energy-T 0.05 --unk-init kr --known-subcenters 2 --guard-expand 0.2 \
 --label-balance-key train_installation --label-record-key train_measurement \
 --record-key train_installation --refresh-every 300 --gate-gamma 2 --input spec --norm window \
 --mode generic --contrast plain --vmd-bank none --known-guard 0.4 --guard-group-key train_installation \
 --use-adapt --eval-part T_eval --tag $tag --seeds 0 > ../log_$tag.txt 2>&1
echo "exit=$? secs=$(( $(date +%s)-start ))" >> ../log_$tag.txt
