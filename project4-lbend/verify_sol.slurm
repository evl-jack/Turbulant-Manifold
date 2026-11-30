#!/bin/bash
#SBATCH --job-name=p4-lbend-verify
#SBATCH --partition=htc
#SBATCH --qos=public
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=verify-%j.out
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=true
python=/scratch/jtfoste6/p43-accelerated/cpu-py312-jax053/bin/python
run_root=$SLURM_SUBMIT_DIR
cd "$run_root/project4-lbend"
srun "$python" -B -u -m src.verify --Re 100 --output "$run_root/verification.json"
