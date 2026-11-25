#!/bin/bash
# Full test suite on one GPU node (about 15 min on a GPU node, 30 min on one CPU core). Submit from the repository root:   sbatch scripts/adapt/tests.sbatch
#SBATCH --job-name=noahmp_jax_tests
#SBATCH --partition=compute
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=%x_%j.out
cd "${SLURM_SUBMIT_DIR:-.}"
uv sync --locked --extra test --extra gpu --extra grib
uv run --no-sync python -m pytest tests -q -rs
