#!/bin/bash
#SBATCH --job-name=jaxr60a100
#SBATCH --partition=gpu_a100
#SBATCH --account=ilab
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.out
module load python/GEOSpyD/24.11.3-0/3.12
J=$DISCOVER_WORK/jaxtest; REPO=$SLURM_SUBMIT_DIR; PY=$REPO/.venv/bin/python     # submit from the repository root; outputs go to $J
R=$R_CASE
rm -rf $J/out_60d_a100; mkdir -p $J/out_60d_a100
$PY $REPO/scripts/discover/mkcfg.py $R/lis.config.nldas2.Basic.OL $J/cfg_60d_a100 2008 11 30 $J/out_60d_a100
nvidia-smi -L
export LISJAX_FORCING_PROCS=8 JAX_PLATFORMS=cuda
cd $REPO
/usr/bin/time -v $PY -m lisf_noahmp_jax.cli -C $R $J/cfg_60d_a100 --hours 3
ls $J/out_60d_a100/SURFACEMODEL/*/ | head -3
# comparison with the developer's Fortran output (R_REF): variable, range, p50, p99, max, bitwise %
$PY src/lisf_noahmp_jax/driver/compare_hist.py $R_REF $J/out_60d_a100
