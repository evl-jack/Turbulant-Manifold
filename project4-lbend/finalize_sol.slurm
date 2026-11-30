#!/bin/bash
#SBATCH --job-name=p4-final-evidence
#SBATCH --partition=htc
#SBATCH --qos=public
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=12G
#SBATCH --time=00:10:00
#SBATCH --output=final-evidence-%j.out
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export JAX_ENABLE_X64=true XLA_PYTHON_CLIENT_PREALLOCATE=false
python=/scratch/jtfoste6/p43-accelerated/cpu-py312-jax053/bin/python
cd "$SLURM_SUBMIT_DIR"
if [[ $# -gt 0 ]]; then tar -xzf "$1" -C .; fi
srun "$python" -B -u project4-lbend/src/retime.py
srun "$python" -B -u project4-lbend/src/reproduce.py --saved-only
