#!/bin/bash
# Irrigation reference with a LIS build patched to set NoahmpIO%LLANDUSE (see docs/reports/IRRIGATION_LIS_LANDUSE_20261216.md). Same recipe as the I runs of discrim_campaign.sh, with irrigation actually running.
# hooked binary (dump of every Noah-MP call). Serial, one core, on a Discover login node. Edit the paths of the first lines for another setup.
#   W  hard freeze, 15 Dec 2017 to 4 Jan 2018 (SGP): supercooled liquid water option 1 (NY06) and 2 (Koren99)
#   R  heavy rain, 10 to 21 May 2017 (storm of 20 May, up to 53 mm/h): runoff 8 (dynamic VIC) with infiltration 1 (Philip), 2 (Green-Ampt), 3 (Smith-Parlange)
#   I  growing season, 25 June to 10 July 2017: irrigation trigger 1 (always on) with method 0 (map), 1 (sprinkler), 2 (micro), 3 (flood), parameter file with irrigated fractions
HOOK=/panfs/ccds02/nobackup/people/gtamkin/dev/lisf_build_irr/lis/make/LIS
set -u
D=/panfs/ccds02/nobackup/people/gtamkin/dev; R=$D/lisf_run; W=$D/lisf_discrim; BASE=$R/mp50v_sgp_base/lis.config

source /usr/share/lmod/lmod/init/bash; module purge 2>/dev/null; module load comp/gcc/14.2.0
export DEPS=$D/lisf_deps; export PATH=$DEPS/install/bin:$PATH
export LD_LIBRARY_PATH=$DEPS/install/lib:$DEPS/install/lib64:$DEPS/install/esmf/lib/libO/Linux.gfortran.64.mpiuni.default:${LD_LIBRARY_PATH:-}
mkdir -p $W
setk() { # file "key" "value": replace a "key: value" line (the key must exist)
  python3 - "$1" "$2" "$3" <<'PY'
import sys, re
f, k, v = sys.argv[1:]
L = open(f).read().split("\n"); hit = 0
for i, l in enumerate(L):
    if l.startswith(k):
        L[i] = f"{k} {v}"; hit += 1
assert hit == 1, (k, hit)
open(f, "w").write("\n".join(L))
PY
}
mk() { # name bin y0 m0 d0 y1 m1 d1 mode rst [key=value ...]
  local n=$1 bin=$2; shift 2; local y0=$1 m0=$2 d0=$3 y1=$4 m1=$5 d1=$6 mode=$7 rst=$8; shift 8
  local d=$W/$n; mkdir -p $d/lisout; for l in INPUT ldt_mp5 ldt_mp5c; do ln -sfn $R/$l $d/$l; done; \cp -f $bin $d/LIS; cp -f $BASE $d/lis.config
  for kv in "Starting year:=$y0" "Starting month:=$m0" "Starting day:=$d0" "Ending year:=$y1" "Ending month:=$m1" "Ending day:=$d1" "Start mode:=$mode" \
            "Noah-MP.5.0 restart file:=$rst" "Output model restart files:=1" "Noah-MP.5.0 restart output interval:=1da" "Surface model output interval:=1hr" "$@"; do
    setk $d/lis.config "${kv%%=*}" "${kv#*=}"
  done
}
run() { local n=$1; cd $W/$n; /usr/bin/time -f "%e" ./LIS > lis.out 2> lis.err; echo "$n exit $? wall $(tail -1 lis.err) s; history $(find lisout -name 'LIS_HIST*' | wc -l); dump $(ls jaxdump_mp.bin 2>/dev/null | wc -l)"; }
rstat() { find $W/$1/lisout -name "LIS_RST_NoahMP50_$2*" | head -1; }
K_FRZ="Noah-MP.5.0 supercooled liquid water option:"; K_RUN="Noah-MP.5.0 surface runoff option:"; K_SUB="Noah-MP.5.0 subsurface runoff and groundwater option:"
K_IRR="Noah-MP.5.0 irrigation trigger option:"; K_IRM="Noah-MP.5.0 irrigation method option:"; K_PAR="LIS domain and parameter data file:"
{
echo "== irr campaign start $(date) host $(hostname)"
P="./ldt_mp5/out/lis_input.sgp.noahmp5.irrcrop.nc"
mk J_spin $HOOK 2017 6 25 2017 7 8 coldstart none "$K_PAR=$P" "$K_IRR=1" "$K_IRM=1"; run J_spin; RS=$(rstat J_spin 201707080000)
for o in 0 1 2 3; do mk J_irm$o $HOOK 2017 7 8 2017 7 10 restart $RS "$K_PAR=$P" "$K_IRR=1" "$K_IRM=$o"; run J_irm$o; done
echo "== irr campaign done $(date)"
} > $W/campaign_J.log 2>&1
