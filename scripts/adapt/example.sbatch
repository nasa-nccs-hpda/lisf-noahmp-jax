#!/bin/bash
# Run the 5-day example on one GPU node and print PASS/FAIL. Submit from the repository root:   sbatch scripts/adapt/example.sbatch
# Resources as used by the first outside tester on ADAPT (partition "compute", one GPU). Change --partition/--account for your site.
# Not for the login node: the run takes about a minute, but login nodes limit memory and CPU time.
#SBATCH --job-name=noahmp_jax_example
#SBATCH --partition=compute
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=%x_%j.out
set -e
cd "${SLURM_SUBMIT_DIR:-.}"
uv sync --locked --extra test --extra gpu --extra grib
cd examples/sgp_5d
rm -rf out
uv run --project ../.. lisf-noahmp-jax -C . $PWD/lis.config
uv run --project ../.. lisf-noahmp-jax-check reference out      # exit status 0 = PASS
