#!/bin/bash
# The 5-day example on one A100 of Discover, then the PASS/FAIL check. Build the environment first (README, step 1; compute nodes have no PyPI).
# Submit from the repository root:   sbatch -A <your account> -C rome scripts/discover/example_a100.sbatch      (-C rome: the A100 nodes)
# Result: example_a100_<jobid>.out in the directory you submitted from; the last line says RESULT: PASS or RESULT: FAIL.
#SBATCH --job-name=example_a100
#SBATCH --partition=gpu_a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:30:00
#SBATCH --output=%x_%j.out
cd "$SLURM_SUBMIT_DIR"; PY=$PWD/.venv/bin/python
echo "host: $(hostname)"; nvidia-smi -L; export JAX_PLATFORMS=cuda
$PY -c "import jax; print(jax.devices())"
cd examples/sgp_5d; rm -rf out
$PY -m lisf_noahmp_jax.cli -C . $PWD/lis.config
$PY -m lisf_noahmp_jax.driver.example_check reference out
