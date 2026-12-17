"""Line-count inventory of the NCAR Noah-MP 5.0 physics (the submodule LISF pins) by what this port does with each module.

    NOAHMP_SRC=<checkout of github.com/NCAR/noahmp at the commit LISF pins> python tools/inventory/port_inventory.py

Prints a markdown table (module, lines, status, JAX function). Line counts are a rough size measure, not a measure of effort or of risk.
Status: T = ported and compared against the real Fortran by replay tests in tests/; P = ported, the option is accepted but no test compares it;
N = not ported; D = Fortran data-structure, initialisation or diagnostic code with no counterpart (replaced by arrays, tables and sanity checks)."""
import os, sys, collections

SRC = os.environ.get("NOAHMP_SRC") or sys.exit(__doc__)
J = "physics/noahmp50_jax.py"; G = "physics/noahmp50_glacier_jax.py"
# module -> (status, JAX function(s)); modules are those of src/ in NCAR/noahmp release-v5.0-LIS
M = {
 "EnergyMainMod": ("T", "sflx_mp"), "SurfaceEnergyFluxVegetatedMod": ("T", "vege_flux"), "SurfaceEnergyFluxBareGroundMod": ("T", "bare_flux"),
 "ResistanceAboveCanopyMostMod": ("T", "sfcdif1 (sfc=1)"), "ResistanceAboveCanopyChen97Mod": ("T", "sfcdif2 (sfc=2)"),
 "ResistanceBareGroundMostMod": ("T", "sfcdif1"), "ResistanceBareGroundChen97Mod": ("T", "sfcdif2"), "ResistanceLeafToGroundMod": ("T", "ragrb"),
 "ResistanceCanopyStomataBallBerryMod": ("T", "stomata (crs=1)"), "ResistanceCanopyStomataJarvisMod": ("T", "canres (crs=2)"),
 "ResistanceGroundEvaporationMod": ("T", "bare_flux/vege_flux (rsf=1)"), "SurfaceAlbedoMod": ("T", "SurfaceAlbedo"), "SurfaceRadiationMod": ("T", "radiation"),
 "CanopyRadiationTwoStreamMod": ("T", "twostream"), "GroundAlbedoMod": ("T", "GroundAlbedo"), "SnowAlbedoBatsMod": ("T", "SnowAlbedoBats"),
 "SnowAlbedoClassMod": ("T", "SnowAlbedoClass"), "SnowAgingBatsMod": ("T", "SnowAgingBats"), "SurfaceEmissivityMod": ("T", "sflx_mp"),
 "GroundRoughnessPropertyMod": ("T", "sflx_mp"), "PsychrometricVariableMod": ("T", "sflx_mp"), "HumiditySaturationMod": ("T", "calhum"),
 "VaporPressureSaturationMod": ("T", "esat"), "PrecipitationHeatAdvectMod": ("T", "PrecipitationHeatAdvect"), "AtmosForcingMod": ("T", "atm"),
 "SoilSnowTemperatureMainMod": ("T", "SoilSnowTemperatureMain"), "SoilSnowTemperatureSolverMod": ("T", "SoilSnowTemperatureSolver"), "SoilSnowThermalDiffusionMod": ("T", "SoilSnowThermalDiffusion"),
 "SoilThermalPropertyMod": ("T", "SoilThermalProperty"), "SnowThermalPropertyMod": ("T", "SnowThermalProperty"), "GroundThermalPropertyMod": ("T", "GroundThermalProperty"),
 "SoilSnowWaterPhaseChangeMod": ("T", "phasechange"), "SoilWaterSupercoolKoren99Mod": ("T", "frh2o_mp (frz=2)"), "SoilWaterSupercoolNiu06Mod": ("T", "frh2o_mp"),
 "MatrixSolverTriDiagonalMod": ("T", "rosr12"),
 "WaterMainMod": ("T", "water"), "CanopyHydrologyMod": ("T", "canwater"), "CanopyWaterInterceptMod": ("T", "CanopyWaterIntercept"), "SnowfallBelowCanopyMod": ("T", "snowfall"),
 "SnowWaterMainMod": ("T", "snowwater"), "SnowpackHydrologyMod": ("T", "snowh2o"), "SnowLayerCombineMod": ("T", "combine"), "SnowLayerDivideMod": ("T", "divide"),
 "SnowLayerWaterComboMod": ("T", "combo"), "SnowpackCompactionMod": ("T", "compact"), "SnowCoverGroundNiu07Mod": ("T", "sflx_mp"),
 "SoilWaterMainMod": ("T", "soilwater"), "SoilMoistureSolverMod": ("T", "SoilMoistureSolver"), "SoilWaterDiffusionRichardsMod": ("T", "SoilWaterDiffusionRichards"),
 "SoilWaterInfilPhilipMod": ("T", "philip_infil (infdv=1, run=8)"), "SoilWaterInfilGreenAmptMod": ("T", "runoff_dvic (infdv=2)"), "SoilWaterInfilSmithParlangeMod": ("T", "runoff_dvic (infdv=3)"),
 "SoilWaterTranspirationMod": ("T", "sflx_mp"), "SoilHydraulicPropertyMod": ("T", "_wdfcnd1/_wdfcnd2"),
 "RunoffSurfaceFreeDrainMod": ("T", "infil (run=3)"), "RunoffSurfaceBatsMod": ("T", "infil (run=4)"), "RunoffSurfaceTopModelGrdMod": ("T", "infil (run=1)"),
 "RunoffSurfaceTopModelEquiMod": ("T", "infil (run=2)"), "RunoffSurfaceVicMod": ("T", "runoff_vic (run=6)"), "RunoffSurfaceXinAnJiangMod": ("T", "runoff_xaj (run=7)"),
 "RunoffSurfaceDynamicVicMod": ("T", "runoff_dvic (run=8)"), "RunoffSurfaceExcessDynamicVicMod": ("T", "runoff_dvic"),
 "RunoffSubSurfaceDrainageMod": ("T", "groundwater (run=3)"), "RunoffSubSurfaceEquiWaterTableMod": ("T", "groundwater (run=2)"), "RunoffSubSurfaceGroundWaterMod": ("T", "groundwater (run=1)"),
 "GroundWaterTopModelMod": ("T", "groundwater"), "WaterTableDepthSearchMod": ("T", "zwteq"), "WaterTableEquilibriumMod": ("T", "zwteq"),
 "TileDrainageSimpleMod": ("T", "TileDrainageSimple (tdrn=1)"), "TileDrainageHooghoudtMod": ("T", "TileDrainageHooghoudt (tdrn=2)"), "TileDrainageEquiDepthMod": ("T", "tile_equi_depth"),
 "IrrigationPrepareMod": ("T", "irrigation_prepare"), "IrrigationTriggerMod": ("T", "irrigation_prepare"), "IrrigationSprinklerMod": ("T", "irrigation_sprinkler"),
 "IrrigationMicroMod": ("T", "irrigation_micro"), "IrrigationFloodMod": ("T", "irrigation_flood"), "IrrigationInfilPhilipMod": ("T", "philip_infil"),
 "PhenologyMainMod": ("T", "phenology"), "BiochemNatureVegMainMod": ("T", "carbon_nature"), "CarbonFluxNatureVegMod": ("T", "carbon_nature"),
 "BiochemCropMainMod": ("T", "carbon_crop"), "CarbonFluxCropMod": ("T", "carbon_crop"), "CropGrowDegreeDayMod": ("T", "carbon_crop"), "CropPhotosynthesisMod": ("T", "carbon_crop"),
 "NoahmpMainMod": ("T", "sflx_mp"), "NoahmpMainGlacierMod": ("T", "sflx_mp (glacier)"),
 "GroundWaterMmfMod": ("N", ""), "ShallowWaterTableMmfMod": ("N", ""), "RunoffSubSurfaceShallowMmfMod": ("N", ""), "RunoffSurfaceTopModelMmfMod": ("N", ""),
 "BalanceErrorCheckMod": ("D", "diagnostic; replaced by driver/sanity.py and tests/test_sanity_g5.py"), "BalanceErrorCheckGlacierMod": ("D", "diagnostic"),
}
D_SUFFIX = ("VarType", "VarInitMod", "ConstantDefineMod", "GeneralInitMod", "GeneralInitGlacierMod")
rows = []; tot = collections.Counter()
for f in sorted(os.listdir(os.path.join(SRC, "src"))):
    if not f.endswith(".F90"):
        continue
    n = sum(1 for _ in open(os.path.join(SRC, "src", f))); name = f[:-4]
    if name in M:
        st, fn = M[name]
    elif "Glacier" in name:
        st, fn = ("T", "noahmp50_glacier_jax.py")
    elif name.endswith(D_SUFFIX):
        st, fn = ("D", "types / initialisation")
    else:
        st, fn = ("?", "UNMAPPED")
    rows.append((name, n, st, fn)); tot[st] += n
print("| Fortran module (src/) | lines | status | JAX |\n|---|---|---|---|")
for r in rows:
    print("| %s | %d | %s | %s |" % r)
all_ = sum(tot.values()); proc = all_ - tot["D"]
cnt = collections.Counter(r[2] for r in rows)
print(f"\nmodules (files) in src/: {len(rows)}: " + ", ".join(f"{k} {cnt[k]}" for k in "TPND?"))
print(f"  of the {len(rows) - cnt['D']} process modules (excluding D): " + ", ".join(f"{k} {cnt[k]} = {100*cnt[k]/(len(rows)-cnt['D']):.1f}%" for k in "TPN"))
print(f"\nsrc/ total {all_} lines; excluding data-structure/initialisation/diagnostic code (D) {proc} lines")
for k in "TPND?":
    print(f"  {k}: {tot[k]:6d} lines = {100*tot[k]/all_:5.1f}% of src/" + (f", {100*tot[k]/proc:5.1f}% of process code" if k != "D" else ""))


# ---- reverse map: JAX function -> Fortran modules, and JAX functions with no module mapped; function names are checked against the JAX source
import ast, re
here = os.path.dirname(os.path.abspath(__file__)); phys = os.path.join(here, "..", "..", "src", "lisf_noahmp_jax", "physics")
_tree = ast.parse(open(os.path.join(phys, "noahmp50_jax.py")).read())
defs = {n.name for n in ast.walk(_tree) if isinstance(n, ast.FunctionDef)}
alias = {t.targets[0].id: t.value.id for t in _tree.body if isinstance(t, ast.Assign) and isinstance(t.targets[0], ast.Name) and isinstance(t.value, ast.Name) and t.value.id in defs}

rev = collections.defaultdict(list); bad = []
for name, n, st, fn in rows:
    if st == "D" or st == "N" or "noahmp50_glacier_jax" in fn or fn.startswith(("types", "diagnostic")):
        continue
    for part in re.split(r"[,/]", re.sub(r"\(.*?\)", "", fn)):
        f = part.strip().split(" ")[0]
        if not f:
            continue
        f = alias.get(f, f)                     # the old name of a routine that was renamed to its Fortran module name
        (rev[f].append(name) if f in defs else bad.append((name, f)))
print("\n## JAX function -> Fortran modules\n\n| JAX function (physics/noahmp50_jax.py) | Fortran modules it covers |\n|---|---|")
for f in sorted(rev, key=lambda x: min(i for i, d in enumerate(re.findall(r"def (\w+)", open(os.path.join(phys, "noahmp50_jax.py")).read())) if d == x)):
    print(f"| `{f}` | {', '.join(m[:-3] if m.endswith('Mod') else m for m in rev[f])} |")
none = sorted(defs - set(rev))
print("\nJAX functions with no Fortran module mapped (helpers: indexing, selects, solvers shared by several modules, or routines named differently from the Fortran):", ", ".join(f"`{f}`" for f in none))
print("\nNames in the module table that are not functions of noahmp50_jax.py (check):", bad or "none")
