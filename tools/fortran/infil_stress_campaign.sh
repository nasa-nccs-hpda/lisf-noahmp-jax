#!/bin/bash
# Infiltration stress test: the heavy-rain runs of discrim_campaign.sh repeated with precipitation x$LISJAX_PRCP_SCALE (a hook in the patched build lisf_build_irr), so the rain rate exceeds Ksat and Green-Ampt/Smith-Parlange are exercised. Needs the R_spin restart of discrim_campaign.sh.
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
K_RUN="Noah-MP.5.0 surface runoff option:"; K_SUB="Noah-MP.5.0 subsurface runoff and groundwater option:"; K_INF="Noah-MP.5.0 dynamic VIC infiltration option:"
export LISJAX_PRCP_SCALE=${LISJAX_PRCP_SCALE:-4}
{
echo "== stress campaign start $(date) host $(hostname) scale $LISJAX_PRCP_SCALE"
RS=$(rstat R_spin 201705190000)
for o in 1 2 3; do mk S_inf$o $HOOK 2017 5 19 2017 5 21 restart $RS "$K_RUN=8" "$K_SUB=8" "$K_INF=$o"; run S_inf$o; done
echo "== stress campaign done $(date)"
} > $W/campaign_S.log 2>&1
