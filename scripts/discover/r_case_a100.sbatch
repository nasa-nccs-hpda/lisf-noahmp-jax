#!/bin/bash
# The LIS developer's NLDAS-2 / Noah-MP 5.0 experiment on one A100, run the way his Fortran job ran it, then compared with his Fortran output.
# His lis.config is used unchanged except the end date and the output directory: 30-minute model step, hourly history (his
# 'Surface model output interval'), NLDAS-2 read from GRIB. The default period, 1 Oct to 1 Dec 2008, is what his Fortran job completed.
# Build the environment first (README, step 1). Submit from the repository root:
#   export R_CASE=<his case directory> R_CFG=<its lis.config file name, default lis.config.nldas2.Basic.OL> R_REF=<his Fortran history directory, the one that holds SURFACEMODEL> DISCOVER_WORK=<your scratch>
#   sbatch -A <your account> -C rome scripts/discover/r_case_a100.sbatch          (optional: END_Y=2008 END_M=12 END_D=1)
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
$PY scripts/discover/mkcfg.py $R_CASE/${R_CFG:-lis.config.nldas2.Basic.OL} $J/cfg_$SLURM_JOB_ID ${END_Y:-2008} ${END_M:-12} ${END_D:-1} $OUT
grep -E "^(Surface model output interval|Noah-MP.5.0 model timestep|Starting (year|month|day)|Ending (year|month|day))" $J/cfg_$SLURM_JOB_ID | tr -s ' '
export LISJAX_FORCING_PROCS=8 JAX_PLATFORMS=cuda
T0=$(date +%s)
/usr/bin/time -v $PY -m lisf_noahmp_jax.cli -C $R_CASE $J/cfg_$SLURM_JOB_ID
echo "JAX wall time (whole job step, seconds): $(( $(date +%s) - T0 ))"
ls $OUT/SURFACEMODEL/*/ | grep -c LIS_HIST | sed 's/^/history files written: /'
$PY tools/compare/diff_summary.py $R_REF $OUT $J/diff_$SLURM_JOB_ID.npz --snap 2008113012
