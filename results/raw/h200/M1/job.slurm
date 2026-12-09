#!/usr/bin/env bash
set -euo pipefail

B=/home/user/cosc738
C=$B/code-4045753
W=$B/windows-v1
O=$B/runs/M1/output
VENV=$B/env-py312-t290-cu126

printf 'START_UTC=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
hostname
nvidia-smi
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv
lscpu
ldd --version 2>&1 | sed -n 1p

[ -f /etc/profile.d/lmod.sh ] && source /etc/profile.d/lmod.sh
set +u
module purge
module load intel_h200_gpu
module load miniconda/3
set -u
source $VENV/bin/activate
export PYTHONPATH=$C/src
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
cd $C

mkdir $O
python -V
pip freeze | tee $O/../env.txt
python -V >> $O/../env.txt 2>&1
git rev-parse HEAD

python scripts/xdevice_probe.py --windows $W --out $O/h200.json --updates 2
python scripts/xdevice_probe.py --windows $W --out $O/port_h200.json --updates 2 --noise-chunk 8192
python scripts/rng_probe.py --out $O/rng_h200.json
python scripts/rng_probe.py --sizes 45824,46079,46080,46081,46336,47104,102400,196607,196608,196609,197120,270336,270337 --out $O/rng_edges_h200.json
python -m exactload.bench --variant b0 --windows $W --updates 10 --warmup 2 --reps 2 --seed 17 --precision fp32det --dump-samples 16 --dump-dir $O/tier_b0/dump --out $O/tier_b0
python -m exactload.bench --variant b0 --windows $W --updates 10 --warmup 2 --reps 2 --seed 17 --precision fp32det --dump-samples 16 --dump-dir $O/tier_b0_port/dump --out $O/tier_b0_port --noise-chunk 8192

printf 'END_UTC=%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)"