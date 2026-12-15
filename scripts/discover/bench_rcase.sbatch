#!/bin/bash
# Benchmark of the developer's experiment, one A100, with a profile of the main process. Same config as r_case_a100.sbatch, shortened.
#   SRC       directory holding src/ of the code under test (default: the environment's installed package)
#   CACHE_DIR JAX compilation cache (empty directory = cold run, filled one = warm run)
#   END_M END_D  end date (default 2008-10-11 = 10 days; END_M=12 END_D=1 is the full two months)
#   EXEC_CACHE directory of the serialized chunk executable (LISJAX_EXEC_CACHE); first run saves, later runs load
#   OUT_SHM=1 write the history files to /dev/shm (timing only; removed with the job); FT, WP: LISJAX_FORCING_THREADS, LISJAX_WRITE_PROCS
#   FCACHE    directory of the per-day forcing cache (LISJAX_FORCING_CACHE): the first run fills it, later runs skip the GRIB decoding
#   TAG       label of the result file
# Submit with R_CASE, DISCOVER_WORK exported and VENV_REPO = a repository directory that has .venv:
#   sbatch -A ilab -C rome scripts/discover/bench_rcase.sbatch
#SBATCH --job-name=bench_rcase
#SBATCH --partition=gpu_a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=01:00:00
#SBATCH --output=%x_%j.out
PY=$VENV_REPO/.venv/bin/python; J=$DISCOVER_WORK/bench; OUT=$J/out_${TAG:-x}_$SLURM_JOB_ID; CFG=$J/cfg_$SLURM_JOB_ID
[ "$OUT_SHM" = "1" ] && { OUT=/dev/shm/out_${TAG:-x}_$SLURM_JOB_ID; trap "rm -rf $OUT" EXIT; }      # history files in node memory: timing without the file system; removed when the job ends
mkdir -p $OUT; cd ${SRC:-$VENV_REPO}
echo "host: $(hostname) SRC=${SRC:-installed} CACHE_DIR=${CACHE_DIR:-none} PROCS=${PROCS:-8} TAG=${TAG}"; nvidia-smi -L
[ -n "$SRC" ] && export PYTHONPATH=$SRC/src
$PY $VENV_REPO/scripts/discover/mkcfg.py $R_CASE/${R_CFG:-lis.config.nldas2.Basic.OL} $CFG 2008 ${END_M:-10} ${END_D:-11} $OUT
export LISJAX_FORCING_PROCS=${PROCS:-8} JAX_PLATFORMS=cuda
[ -n "$FT" ] && export LISJAX_FORCING_THREADS=$FT
[ -n "$WP" ] && export LISJAX_WRITE_PROCS=$WP
[ -n "$EXEC_CACHE" ] && export LISJAX_EXEC_CACHE=$EXEC_CACHE
[ -n "$FCACHE" ] && export LISJAX_FORCING_CACHE=$FCACHE
[ -n "$CACHE_DIR" ] && { mkdir -p $CACHE_DIR; export JAX_COMPILATION_CACHE_DIR=$CACHE_DIR JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS=1; }
nvidia-smi dmon -s um -d 1 -o T > $J/gpu_$SLURM_JOB_ID.log 2>&1 &
DMON=$!
T0=$(date +%s.%N)
$PY -m cProfile -o $J/prof_${TAG:-x}_$SLURM_JOB_ID.prof -m lisf_noahmp_jax.cli -C $R_CASE $CFG | grep -v "wrote history"; RC=${PIPESTATUS[0]}; echo "EXIT_CODE $RC"
kill $DMON 2>/dev/null
awk '$1 ~ /^[0-9:]+$/ && $3+0>0 {n++; u+=$3; m+=$4} END {if (n) printf "GPU busy seconds %d, mean sm%% %.0f, mean mem%% %.0f (seconds with sm>0)\n", n, u/n, m/n}' $J/gpu_$SLURM_JOB_ID.log
echo "WALL_S $(echo "$(date +%s.%N) - $T0" | bc)"
echo "history files: $(ls $OUT/SURFACEMODEL/*/ | grep -c LIS_HIST)"; du -sh $OUT | sed "s/^/output size: /"
$PY - <<PY2
import pstats; p=pstats.Stats("$J/prof_${TAG:-x}_$SLURM_JOB_ID.prof"); p.sort_stats("cumulative").print_stats(28)
p.sort_stats("tottime").print_stats(14)
PY2
exit ${RC:-0}
