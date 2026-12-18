#!/bin/bash
# Byte compare of the developer's experiment (two months, hourly history) between versions of the code, one A100 node.
# Runs HEAD first and keeps its history in node memory (/dev/shm, about 31 GB), then runs each other version and compares every history file
# with HEAD: identical bytes, or the per-variable differences (max abs, max relative to the field range, p99 of the relative difference).
#   HEAD_SRC   directory with src/ of the version under test      OTHERS  space-separated "label=dir" pairs (dir has src/)
#   PY         python of an environment with jax (cuda) and netCDF4   R_CASE, R_CFG (default lis.config.nldas2.Basic.OL)
#   R_REF      optional: the Fortran history dir (has SURFACEMODEL); each run is then also summarised against it with tools/compare/diff_summary.py
#   FCACHE, CACHE_DIR  optional forcing cache and JAX compilation cache.   END_M END_D  end date (default 12 1 = full two months)
# sbatch -A ilab -C rome -x warpa003 scripts/discover/rcase_compare.sbatch
#SBATCH --job-name=rcase_cmp
#SBATCH --partition=gpu_a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.out
W=/dev/shm/rcmp_$SLURM_JOB_ID; mkdir -p $W; trap "rm -rf $W" EXIT
SCR=$(dirname $(readlink -f $0))
[ -f "$SCR/mkcfg.py" ] || SCR=$SLURM_SUBMIT_DIR/scripts/discover
echo "host: $(hostname) HEAD_SRC=$HEAD_SRC OTHERS=$OTHERS"; nvidia-smi -L
run() {  # label srcdir
  local L=$1 S=$2 O=$W/out_$1 CFG=$W/cfg_$1
  $PY $SCR/mkcfg.py $R_CASE/${R_CFG:-lis.config.nldas2.Basic.OL} $CFG 2008 ${END_M:-12} ${END_D:-1} $O > /dev/null || return 1
  mkdir -p $O
  local T0=$(date +%s.%N)
  ( export PYTHONPATH=$S/src LISJAX_FORCING_PROCS=8 JAX_PLATFORMS=cuda
    [ -n "$FCACHE" ] && export LISJAX_FORCING_CACHE=$FCACHE
    [ -n "$CACHE_DIR" ] && { mkdir -p $CACHE_DIR; export JAX_COMPILATION_CACHE_DIR=$CACHE_DIR JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1; }
    cd $S; $PY -m lisf_noahmp_jax.cli -C $R_CASE $CFG 2>&1 | grep -v "wrote history" | tail -5 )
  [ -n "$R_REF" ] && { echo "DIFF_VS_FORTRAN $L (REF=$R_REF)"; $PY $HEAD_SRC/tools/compare/diff_summary.py $R_REF $O $W/diff_$L.npz; }
  echo "RUN $L wall_s $(echo "$(date +%s.%N) - $T0" | bc) files $(ls $O/SURFACEMODEL/*/ | grep -c LIS_HIST) size $(du -sh $O | cut -f1)"
}
run HEAD $HEAD_SRC || exit 1
for kv in $OTHERS; do
  L=${kv%%=*}; D=${kv#*=}
  run $L $D || continue
  $PY $SCR/compare_hist.py $W/out_HEAD $W/out_$L $L
  rm -rf $W/out_$L
done
