#!/bin/bash
#SBATCH --job-name=__JOB_NAME__
#SBATCH --partition=9a14a
#SBATCH --account=tangsiqi
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=192
#SBATCH --cpus-per-task=1
#SBATCH --output=slurm-%j.out
#SBATCH --error=slurm-%j.error

set -euo pipefail

INPUT_FILE="__INPUT_FILE__"
PROJECT_NAME="__PROJECT_NAME__"
CP2K_ENV_SCRIPT="${CP2K_ENV_SCRIPT:-$HOME/project/software/cp2k-v202602/install/bin/cp2k_env.sh}"

if [ ! -f "${CP2K_ENV_SCRIPT}" ]; then
  echo "[ERROR] CP2K v2026.2 env script not found: ${CP2K_ENV_SCRIPT}" >&2
  exit 1
fi
source "${CP2K_ENV_SCRIPT}"

cd "${SLURM_SUBMIT_DIR}"

export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export OMPI_MCA_pml=ob1
export OMPI_MCA_btl=vader,self

# Pre-flight version check
cp2k.psmp --version | head -n 5

mpirun -np "${SLURM_NTASKS}" cp2k.psmp -i "${INPUT_FILE}" -o "${PROJECT_NAME}.out"

