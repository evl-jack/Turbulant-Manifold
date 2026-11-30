#!/bin/bash
#SBATCH --job-name=p4-full-study
#SBATCH --partition=htc
#SBATCH --qos=public
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=00:30:00
#SBATCH --output=full-study-%j.out
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_ENABLE_X64=true
python=/scratch/jtfoste6/p43-accelerated/cpu-py312-jax053/bin/python
cd "$SLURM_SUBMIT_DIR"
if [[ -d build-dependencies ]]; then
  "$python" -m pip install --no-index --find-links build-dependencies --target .site-deps 'Markdown==3.11.4'
fi
srun "$python" -B -u project4-lbend/src/reproduce.py --maxiter 50
