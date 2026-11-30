#!/bin/bash
#SBATCH --job-name=jaxr60cpu
#SBATCH --partition=compute
#SBATCH --account=ilab
#SBATCH --constraint=mil
#SBATCH --qos=serial
#SBATCH --cpus-per-task=16
#SBATCH --time=03:00:00
#SBATCH --output=%x_%j.out
module load python/GEOSpyD/24.11.3-0/3.12
J=$DISCOVER_WORK/jaxtest; REPO=$SLURM_SUBMIT_DIR; PY=$REPO/.venv/bin/python     # submit from the repository root; outputs go to $J
R=$R_CASE
rm -rf $J/out_60d_cpu; mkdir -p $J/out_60d_cpu
$PY $REPO/scripts/discover/mkcfg.py $R/lis.config.nldas2.Basic.OL $J/cfg_60d_cpu 2008 11 30 $J/out_60d_cpu
export LISJAX_FORCING_PROCS=8 JAX_PLATFORMS=cpu
cd $REPO
/usr/bin/time -v $PY -m lisf_noahmp_jax.cli -C $R $J/cfg_60d_cpu --hours 3
ls $J/out_60d_cpu/SURFACEMODEL/*/ | head -3
# comparison with the developer's Fortran output (R_REF): variable, range, p50, p99, max, bitwise %
$PY src/lisf_noahmp_jax/driver/compare_hist.py $R_REF $J/out_60d_cpu
