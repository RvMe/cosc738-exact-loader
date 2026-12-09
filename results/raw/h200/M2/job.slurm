#!/usr/bin/env bash
#SBATCH --dependency=afterany:1619901
# COSC738 M2: H200 timing runs for the cross-GPU check of the cost model.
# Same bench arguments as the lab RTX 4090 jobs J1 (attribution) and J2/J3 (throughput).
set -uo pipefail          # no -e: a failed run is logged and the next one still runs

B=/home/user/cosc738
C=$B/code-4045753
W=$B/windows-v1
R=$B/runs/M2
O=$R/output

printf 'START_UTC=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
hostname
nvidia-smi
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv
lscpu
ldd --version 2>&1 | sed -n 1p
cat /proc/loadavg

[ -f /etc/profile.d/lmod.sh ] && source /etc/profile.d/lmod.sh
module purge
module load intel_h200_gpu
module load miniconda/3
source $B/env-py312-t290-cu126/bin/activate
export PYTHONPATH=$C/src
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4          # as in the lab RTX 4090 campaign
cd $C

mkdir -p $R
mkdir $O || { echo "output dir exists: $O"; exit 2; }
mkdir $O/runs
python -V
pip freeze > $R/env.txt
python -V >> $R/env.txt 2>&1
git rev-parse HEAD

run () {
    local name=$1; shift
    printf 'RUN %s %s\n' "$name" "$(date -u +%H:%M:%S)"
    python -m exactload.bench "$@" --cache warm --precision bf16 --seed 17 --windows $W \
        --out $O/runs/$name > $O/runs/$name.log 2>&1
    local rc=$?
    printf 'END %s exit=%s %s\n' "$name" "$rc" "$(date -u +%H:%M:%S)"
}

run attr_b0   --variant b0    --mode attribution --updates 40  --warmup 10 --reps 1
run attr_p1   --variant p1    --mode attribution --updates 40  --warmup 10 --reps 1
run thr_combo --variant combo --mode throughput  --updates 200 --warmup 20 --reps 3
run thr_b0    --variant b0    --mode throughput  --updates 200 --warmup 20 --reps 3
run thr_p3    --variant p3    --mode throughput  --updates 200 --warmup 20 --reps 3
run thr_p1    --variant p1    --mode throughput  --updates 200 --warmup 20 --reps 3
run thr_b2    --variant b2    --mode throughput  --updates 200 --warmup 20 --reps 3
run thr_p4    --variant p4    --mode throughput  --updates 200 --warmup 20 --reps 3

cat /proc/loadavg
printf 'END_UTC=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
