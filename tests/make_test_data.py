"""Builds the small regression-test data sets (tests/data/<case>/) from the full-domain call dumps of the real LIS (GNU 14, serial):
a seeded random sample of the recorded SFLX calls (inputs and the outputs of the Fortran), stored in the same binary layout as the dump.
usage: python tests/make_test_data.py        (needs the dumps under $LISF_RUN, see DATA_AND_PATHS.md; they are not in the repository)"""
import os, sys, shutil
import numpy as np

RUN = os.environ.get("LISF_RUN", "")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
N = int(os.environ.get("N_TEST_RECORDS", "600"))


def mp_family(case, srcdir, prefix="jaxdump_mp", n=None, ice=False, wet=False, crop=False):
    n = n or N
    names = {}
    for k in ("pre", "post"):
        names[k] = [l.split()[0] for l in open(f"{srcdir}/{prefix}_{k}.layout")]
    sizes = {k: sum(int(l.split()[1]) for l in open(f"{srcdir}/{prefix}_{k}.layout")) for k in ("pre", "post")}
    dt = np.dtype([("w1", ">i4"), ("n1", ">i4"), ("pre", ">f4", (sizes["pre"],)), ("w2", ">i4"), ("n2", ">i4"), ("post", ">f4", (sizes["post"],))])
    size = os.path.getsize(f"{srcdir}/{prefix}.bin")
    nrec = size // dt.itemsize
    mm = np.memmap(f"{srcdir}/{prefix}.bin", dtype=dt, mode="r", shape=(nrec,))
    rng = np.random.default_rng(7)
    # all records with snow on the ground first, then random ones
    swe_i = [i for i, nme in enumerate(names["pre"]) if nme == "SWE"]
    off = 0; swe_off = None
    for l in open(f"{srcdir}/{prefix}_pre.layout"):
        a, b = l.split()
        if a == "SWE": swe_off = off
        off += int(b)
    pick = set(rng.choice(nrec, n, replace=False).tolist())
    if swe_off is not None:
        sn = np.nonzero(np.asarray(mm["pre"][:, swe_off]) > 0)[0]
        if len(sn) > 0:
            pick |= set(rng.choice(sn, min(len(sn), n // 3), replace=False).tolist())
    if wet:                                     # records with rain (RAINBL > 0): the surface runoff schemes only act there
        offs = {}; off = 0
        for l in open(f"{srcdir}/{prefix}_pre.layout"):
            a_, b_ = l.split(); offs[a_] = off; off += int(b_)
        rain = np.nonzero(np.asarray(mm["pre"][:, offs["RAINBL"]]) > 0)[0]
        pick |= set(rng.choice(rain, min(len(rain), 2 * n), replace=False).tolist())
    if ice:                                     # Noah-MP 5.0 land-ice records only (VEGTYP == ISICE)
        offs = {}; off = 0
        for l in open(f"{srcdir}/{prefix}_pre.layout"):
            a, b = l.split(); offs[a] = off; off += int(b)
        isice = np.nonzero(np.asarray(mm["pre"][:, offs["VEGTYP"]] if "VEGTYP" in offs else mm["pre"][:, offs["ivgtyp"]]) == np.asarray(mm["pre"][:, offs["p_ISICE"]]))[0]
        pick = set(rng.choice(isice, min(len(isice), n), replace=False).tolist())
    if crop:                                    # Noah-MP 5.0 crop-model records (cropland tiles): n random ones plus every change of the growth stage
        offs = {}; off = 0
        for l in open(f"{srcdir}/{prefix}_pre.layout"):
            a, b = l.split(); offs[a] = off; off += int(b)
        poffs = {}; off = 0
        for l in open(f"{srcdir}/{prefix}_post.layout"):
            a, b = l.split(); poffs[a] = off; off += int(b)
        isc = np.nonzero(np.asarray(mm["pre"][:, offs["ivgtyp"]]) == np.asarray(mm["pre"][:, offs["ISCROP_TABLE"]]))[0]
        chg = isc[np.asarray(mm["pre"][isc, offs["PGSXY"]]) != np.asarray(mm["post"][isc, poffs["PGSXY"]])]
        pick = set(rng.choice(isc, min(len(isc), n), replace=False).tolist()) | set(chg.tolist())
    idx = np.array(sorted(pick))
    d = os.path.join(OUT, case); os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"{prefix}.bin"), "wb") as f:
        np.array(mm[idx]).tofile(f)
    for k in ("pre", "post"):
        shutil.copy(f"{srcdir}/{prefix}_{k}.layout", os.path.join(d, f"{prefix}_{k}.layout"))
    print(case, nrec, "->", len(idx))


def snow_family(case, srcdir, prefix="jaxdump_mp", n_each=150, n_rand=100):
    """Noah-MP 5.0 records on a deep, wet, layered snowpack (CONUS 1 Mar 2017 00-04 UTC, dump of a Fortran run restarted from the 1 Mar state): fixed numbers of records per
    snow-layer count (ISNOW -1, -2, -3), with liquid water in the pack, with a thick pack, plus snow-free random records. Closes the gap found by the independent review: the 3 h
    CONUS test set has no layered snow, so snow-hydrology and snow-conductivity edits passed every test."""
    names, sizes, offs = {}, {}, {}
    for k in ("pre", "post"):
        names[k] = [l.split() for l in open(f"{srcdir}/{prefix}_{k}.layout")]
        sizes[k] = sum(int(b) for _, b in names[k])
    off = 0
    for a, b in names["pre"]:
        offs[a] = (off, int(b)); off += int(b)
    dt = np.dtype([("w1", ">i4"), ("n1", ">i4"), ("pre", ">f4", (sizes["pre"],)), ("w2", ">i4"), ("n2", ">i4"), ("post", ">f4", (sizes["post"],))])
    nrec = os.path.getsize(f"{srcdir}/{prefix}.bin") // dt.itemsize
    mm = np.memmap(f"{srcdir}/{prefix}.bin", dtype=dt, mode="r", shape=(nrec,))
    col = lambda nme, j=0: np.asarray(mm["pre"][:, offs[nme][0] + j])
    isn = col("ISNOWXY")
    liq = sum(col("SNLIQXY", j) for j in range(offs["SNLIQXY"][1]))
    ice = sum(col("SNICEXY", j) for j in range(offs["SNICEXY"][1]))
    veg, isice = col("VEGTYP") if "VEGTYP" in offs else col("ivgtyp"), col("p_ISICE")
    land = veg != isice
    rng = np.random.default_rng(7)
    pick = set()
    for mask, m in (((isn == -1), n_each), ((isn == -2), n_each), ((isn == -3), n_each), ((liq > 1.0), n_each), ((ice > 100.0), n_each), ((isn == 0), n_rand)):
        idx = np.nonzero(mask & land)[0]
        pick |= set(rng.choice(idx, min(len(idx), m), replace=False).tolist())
    idx = np.array(sorted(pick))
    d = os.path.join(OUT, case); os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"{prefix}.bin"), "wb") as f:
        np.array(mm[idx]).tofile(f)
    for k in ("pre", "post"):
        shutil.copy(f"{srcdir}/{prefix}_{k}.layout", os.path.join(d, f"{prefix}_{k}.layout"))
    print(case, nrec, "->", len(idx))


def wet_snow_family(case, srcdirs, prefix="jaxdump_mp", n_each=120):
    """Noah-MP 5.0 records whose snow layers end the step with a high liquid fraction (CONUS 17 and 24 Mar 2017 dumps of Fortran runs restarted from the real-LIS state of
    00 UTC): n_each records per band of the largest layer liquid fraction (post state) 0.2-0.3, 0.3-0.39 and > 0.39 (the SNLIQMAXFRAC = 0.4 cap binds), half from each
    dump, all with snow layers and land (not land ice). Closes the part of the gap that the 1 Mar set left open: a halved cap changed nothing there because no layer
    was wetter than 0.2 (mutation M8)."""
    rng = np.random.default_rng(11)
    parts = []
    for srcdir in srcdirs:
        names, sizes, offs = {}, {}, {}
        for k in ("pre", "post"):
            names[k] = [l.split() for l in open(f"{srcdir}/{prefix}_{k}.layout")]
            sizes[k] = sum(int(b) for _, b in names[k])
            o = 0; offs[k] = {}
            for a, b in names[k]:
                offs[k][a] = (o, int(b)); o += int(b)
        dt = np.dtype([("w1", ">i4"), ("n1", ">i4"), ("pre", ">f4", (sizes["pre"],)), ("w2", ">i4"), ("n2", ">i4"), ("post", ">f4", (sizes["post"],))])
        mm = np.memmap(f"{srcdir}/{prefix}.bin", dtype=dt, mode="r", shape=(os.path.getsize(f"{srcdir}/{prefix}.bin") // dt.itemsize,))
        fmax = np.zeros(len(mm), np.float32); lay = np.zeros(len(mm), bool)
        for i in range(0, len(mm), 200000):
            sl = slice(i, i + 200000)
            ql = np.stack([np.asarray(mm["post"][sl, offs["post"]["SNLIQXY"][0] + k]) for k in range(3)], 1)
            qi = np.stack([np.asarray(mm["post"][sl, offs["post"]["SNICEXY"][0] + k]) for k in range(3)], 1)
            f = ql / np.maximum(ql + qi, 1e-30); f[(ql + qi) < 1e-3] = 0
            fmax[sl] = f.max(1)
            lay[sl] = np.asarray(mm["post"][sl, offs["post"]["ISNOWXY"][0]]) < 0
        veg = np.asarray(mm["pre"][:, offs["pre"]["VEGTYP"][0] if "VEGTYP" in offs["pre"] else offs["pre"]["ivgtyp"][0]])
        land = veg != np.asarray(mm["pre"][:, offs["pre"]["p_ISICE"][0]])
        pick = []
        for lo, hi in ((0.2, 0.3), (0.3, 0.39), (0.39, 1.01)):
            idx = np.nonzero(lay & land & (fmax > lo) & (fmax <= hi))[0]
            pick.append(rng.choice(idx, min(len(idx), n_each // len(srcdirs)), replace=False))
            print(srcdir, lo, hi, len(idx), "->", len(pick[-1]))
        parts.append(np.array(mm[np.sort(np.concatenate(pick))]))
    d = os.path.join(OUT, case); os.makedirs(d, exist_ok=True)
    with open(os.path.join(d, f"{prefix}.bin"), "wb") as f:
        for a in parts:
            a.tofile(f)
    for k in ("pre", "post"):
        shutil.copy(f"{srcdirs[0]}/{prefix}_{k}.layout", os.path.join(d, f"{prefix}_{k}.layout"))
    print(case, "->", sum(len(a) for a in parts))


if __name__ == "__main__":
    mp_family("noahmp50", f"{RUN}/mp50_dump_conus", n=600)
    mp_family("noahmp50_sgp", f"{RUN}/mp50_dump_sgp", n=400)
    mp_family("noahmp50_ice", f"{RUN}/mp50_dump_conus", n=300, ice=True)
    snow_family("noahmp50_snow", f"{RUN}/mp50_rst_mar1")        # deep, wet, layered snowpack (1 Mar 2017 restart)
    wet_snow_family("noahmp50_wetsnow", [f"{RUN}/mp50_evt0317", f"{RUN}/mp50_evt0324"])   # layers with liquid fraction 0.2-0.4 and at the 0.4 cap
    # Noah-MP 5.0 surface runoff options 6 (VIC), 7 (Xinanjiang), 8 (dynamic VIC), SGP Feb 14 2017 (10 mm of rain), dumps of lis/variants50.py with VAR_DAY=14
    for r in (6, 7, 8):
        mp_family(f"noahmp50_run{r}", f"{RUN}/mp50v_sgp_runoff{r}w", n=80, wet=True)
    # Noah-MP 5.0 dynamic vegetation options 2, 5, 6 (carbon model, LAI predicted) and 7, 8, 9 (LAI from an LDT file, synthetic monthly map), SGP Jul 9 2017,
    # dumps of lis/variants50.py with VAR_DAY=9 VAR_MONTH=7 (7-9 with "@LAI data source=LDT" and a copy of the LDT file that holds a LAI variable)
    for d in (2, 5, 6, 7, 8, 9):
        mp_family(f"noahmp50_dveg{d}", f"{RUN}/mp50v_sgp_dveg{d}j", n=150)
    # Noah-MP 5.0 tile drainage 1 (simple) and 2 (Hooghoudt), SGP Feb 14 2017, synthetic TD_FRACTION map (0.05-0.95) in a copy of the LDT file
    for t in (1, 2):
        mp_family(f"noahmp50_tdrn{t}", f"{RUN}/mp50v_sgp_tdrn{t}w", n=150)
    # Noah-MP 5.0 irrigation (SGP Jul 9 2017, synthetic IRFRACT/SIFRACT/MIFRACT/FIFRACT maps in a copy of the LDT file; dumps of a LIS build that sets LLANDUSE, because the
    # stock 7.8 driver never does and so never irrigates): maps (trigger 1, method 0), flood (1, 3), LAI trigger + sprinkler (3, 1)
    for tag in ("m0", "m3", "l1"):
        mp_family(f"noahmp50_irr{tag}", f"{RUN}/mp50v_sgp_irr{tag}", n=150)
    # Noah-MP 5.0 dynamic crop model (crop option 1, DEFAULT_CROP = 1 corn in a copy of the table; synthetic PLANTING / HARVEST / SEASON_GDD maps in a copy of the LDT file),
    # SGP Jul 9 2017, all eight growth stages; the table copy keeps only the crop group (lis/dump50.py reads NoahmpTable.TBL next to the dump)
    mp_family("noahmp50_crop1", f"{RUN}/mp50v_sgp_dveg1crop1j", n=200, crop=True)
    import re
    tbl = open(f"{RUN}/NoahmpTable_crop1.TBL").read()
    grp = re.search(r"&noahmp_crop_parameters.*?\n/\n", tbl, re.S).group(0)
    open(os.path.join(OUT, "noahmp50_crop1", "NoahmpTable.TBL"), "w").write(grp)
    # irrigation trigger 2 (crop season from the PLANTING / HARVEST maps), flood method, patched LIS build as above
    mp_family("noahmp50_irrt2", f"{RUN}/mp50v_sgp_irrt2m3", n=150)

    # Added 2026-12-15: the Noah-MP 5.0 options the inventory lists as "ported, not compared" (docs/reports/OPTION_REPLAY_MATRIX_20261215.md): Chen97 surface layer (sfc 2), Jarvis stomatal
    # resistance (crs 2), Koren99 supercooled water (frz 2), CLASS snow albedo (alb 2, CONUS 1 Feb 2017, snow records first), TopModel and BATS runoff (run 1, 2, 4), Green-Ampt and
    # Smith-Parlange infiltration (run 8, infdv 2 and 3, SGP 14 Feb 2017 rain day), micro and sprinkler irrigation (irrm 2; irr 2 with method 1)
    mp_family("noahmp50_sfc2", f"{RUN}/mp50v_sgp_sfc2", n=300)
    mp_family("noahmp50_crs2", f"{RUN}/mp50v_sgp_crs2", n=300)
    mp_family("noahmp50_frz2", f"{RUN}/mp50v_sgp_frz2", n=300)
    mp_family("noahmp50_alb2", f"{RUN}/mp50v_conus_alb2", n=300)
    for r in (1, 2, 4):
        mp_family(f"noahmp50_run{r}", f"{RUN}/mp50v_sgp_runoff{r}", n=70, wet=True)
    mp_family("noahmp50_run8ga", f"{RUN}/mp50v_sgp_runoff8gaw", n=80, wet=True)
    mp_family("noahmp50_run8sp", f"{RUN}/mp50v_sgp_runoff8spw", n=80, wet=True)
    mp_family("noahmp50_irrm2", f"{RUN}/mp50v_sgp_irrm2", n=150)
    mp_family("noahmp50_irrt2m1", f"{RUN}/mp50v_sgp_irrt2m1", n=150)
