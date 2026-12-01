#!/bin/bash
# The LIS developer's NLDAS-2 / Noah-MP 5.0 experiment on one A100, run the way his Fortran job ran it, then compared with his Fortran output.
# His lis.config is used unchanged except five lines (the end date, the output directory and the log file under it): 30-minute model step, hourly history (his
# 'Surface model output interval'), NLDAS-2 read from GRIB. The default period, 1 Oct to 1 Dec 2008, is the two months we timed and compared (his file's own end date is 1 Oct 2010, 24 months); END_Y END_M END_D change it.
# Build the environment first (README, step 1). Submit from the repository root:
#   export R_CASE=<his case directory> R_CFG=<its lis.config file name in R_CASE, or a full path to a copy elsewhere; default lis.config.nldas2.Basic.OL> R_REF=<his Fortran history directory, the one that holds SURFACEMODEL> DISCOVER_WORK=<your scratch>
#   sbatch -A <your account> -C rome scripts/discover/r_case_a100.sbatch          (optional: END_Y=2008 END_M=12 END_D=1 SNAP=2008113012, the hour drawn in the snapshot map; it must fall inside the run)
# Output: rcase_a100_<jobid>.out (timing and the comparison table); $DISCOVER_WORK/rcase/out_<jobid>/ (history files) and diff_<jobid>.npz
# (input of tools/compare/plot_diff.py).
#SBATCH --job-name=rcase_a100
#SBATCH --partition=gpu_a100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --output=%x_%j.out
REPO=$SLURM_SUBMIT_DIR; PY=$REPO/.venv/bin/python; J=$DISCOVER_WORK/rcase; OUT=$J/out_$SLURM_JOB_ID
mkdir -p $OUT; cd $REPO
echo "host: $(hostname)"; nvidia-smi -L
CFG=${R_CFG:-lis.config.nldas2.Basic.OL}; case $CFG in /*) ;; *) CFG=$R_CASE/$CFG;; esac   # a bare name is looked for in the case directory; a full path is used as given
$PY scripts/discover/mkcfg.py $CFG $J/cfg_$SLURM_JOB_ID ${END_Y:-2008} ${END_M:-12} ${END_D:-1} $OUT
grep -E "^(Surface model output interval|Noah-MP.5.0 model timestep|Starting (year|month|day)|Ending (year|month|day))" $J/cfg_$SLURM_JOB_ID | tr -s ' '
export LISJAX_FORCING_PROCS=8 JAX_PLATFORMS=cuda
T0=$(date +%s)
/usr/bin/time -v $PY -m lisf_noahmp_jax.cli -C $R_CASE $J/cfg_$SLURM_JOB_ID
echo "JAX wall time (whole job step, seconds): $(( $(date +%s) - T0 ))"
ls $OUT/SURFACEMODEL/*/ | grep -c LIS_HIST | sed 's/^/history files written: /'
$PY tools/compare/diff_summary.py $R_REF $OUT $J/diff_$SLURM_JOB_ID.npz --snap ${SNAP:-2008113012}
