#!/bin/bash
# Speed variants of the developer's experiment on one A100 (same config as r_case_a100.sbatch; no comparison unless COMPARE=1):
#   PROCS      processes that read the forcing files (default 8)
#   CACHE_DIR  JAX persistent compilation cache: the first run fills it, later runs of the same setup skip most of the compile
#   NC_DIR     root of NLDAS-2 forcing converted to netCDF (tools/forcing/grib_to_nc.py); set it to read netCDF instead of GRIB
# Submit from the repository root with R_CASE, R_REF, DISCOVER_WORK exported:
#   PROCS=16 CACHE_DIR=$DISCOVER_WORK/jaxcache sbatch -A <account> -C rome scripts/discover/r_case_speed.sbatch
#SBATCH --job-name=rcase_speed
#SBATCH --partition=gpu_a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --output=%x_%j.out
REPO=$SLURM_SUBMIT_DIR; PY=$REPO/.venv/bin/python; J=$DISCOVER_WORK/rcase; OUT=$J/out_$SLURM_JOB_ID; CFG=$J/cfg_$SLURM_JOB_ID
mkdir -p $OUT; cd $REPO
echo "host: $(hostname)  PROCS=${PROCS:-8}  CACHE_DIR=${CACHE_DIR:-none}  NC_DIR=${NC_DIR:-none (GRIB)}"
$PY scripts/discover/mkcfg.py $R_CASE/${R_CFG:-lis.config.nldas2.Basic.OL} $CFG ${END_Y:-2008} ${END_M:-12} ${END_D:-1} $OUT
if [ -n "$NC_DIR" ]; then
  sed -i 's/^Met forcing sources:.*/Met forcing sources: "NLDAS2 netcdf"/' $CFG; echo "NLDAS-2.0 FORA forcing directory: $NC_DIR" >> $CFG
fi
export LISJAX_FORCING_PROCS=${PROCS:-8} JAX_PLATFORMS=cuda
[ -n "$CACHE_DIR" ] && { mkdir -p $CACHE_DIR; export JAX_COMPILATION_CACHE_DIR=$CACHE_DIR JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1; }
T0=$(date +%s)
/usr/bin/time -v $PY -m lisf_noahmp_jax.cli -C $R_CASE $CFG
echo "JAX wall time (whole job step, seconds): $(( $(date +%s) - T0 ))"
ls $OUT/SURFACEMODEL/*/ | grep -c LIS_HIST | sed 's/^/history files written: /'
if [ "$COMPARE" = "1" ]; then $PY tools/compare/diff_summary.py ${COMPARE_REF:-$R_REF} $OUT $J/diff_$SLURM_JOB_ID.npz --snap 2008113012; fi
