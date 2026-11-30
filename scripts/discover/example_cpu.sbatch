#!/bin/bash
# The 5-day example on CPU cores of Discover, then the PASS/FAIL check. Build the environment first (README, step 1).
# Submit from the repository root:   sbatch -A <your account> scripts/discover/example_cpu.sbatch
# Result: example_cpu_<jobid>.out in the directory you submitted from; the last line says RESULT: PASS or RESULT: FAIL.
#SBATCH --job-name=example_cpu
#SBATCH --partition=compute
#SBATCH --constraint=mil
#SBATCH --cpus-per-task=16
#SBATCH --time=00:30:00
#SBATCH --output=%x_%j.out
cd "$SLURM_SUBMIT_DIR"; PY=$PWD/.venv/bin/python
echo "host: $(hostname)"; export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1
cd examples/sgp_5d; rm -rf out
$PY -m lisf_noahmp_jax.cli -C . $PWD/lis.config
$PY -m lisf_noahmp_jax.driver.example_check reference out
