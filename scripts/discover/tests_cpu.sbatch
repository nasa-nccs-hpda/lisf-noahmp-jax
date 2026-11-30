#!/bin/bash
# The test suite on CPU cores of Discover (about 30 minutes). Build the environment first (README, step 1).
# Submit from the repository root:   sbatch -A <your account> scripts/discover/tests_cpu.sbatch
# Result: tests_cpu_<jobid>.out; expect "38 passed" (without the grib extra the GRIB tests skip).
#SBATCH --job-name=tests_cpu
#SBATCH --partition=compute
#SBATCH --constraint=mil
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.out
cd "$SLURM_SUBMIT_DIR"; PY=$PWD/.venv/bin/python
echo "host: $(hostname)"; export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1
$PY -m pytest tests -q -rs -p no:cacheprovider
