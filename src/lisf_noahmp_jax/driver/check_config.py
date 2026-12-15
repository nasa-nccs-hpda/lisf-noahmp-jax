"""Check an existing LIS configuration file (lis.config) before running it with this port.

    lisf-noahmp-jax-check-config [-C CASE_DIR] lis.config

Reports (1) settings this port cannot run (errors; exit status 1), (2) settings it reads but that need a file or value it cannot find, and
(3) settings it never reads although they are switched on, i.e. where changing the key would have no effect here (warnings). Keys with the
value none/0/empty that the port never reads are not listed. What is and is not ported: docs/PORT_INVENTORY.md.
The unread-key test is by name: a key counts as read if the port's source contains its text (with or without the 'Noah-MP.5.0 ' prefix)."""
import argparse, ast, os, sys
from lisf_noahmp_jax.driver.config import Config, resolve_config

SRC = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREFIXES = ("Noah-MP.5.0 ",)
NEUTRAL = {"", "none", "0", "0.0", '"none"', "off"}
# keys that describe LIS bookkeeping (tiling, interpolation, output layout, parallel layout, DA/perturbation set-up that is switched off) and
# whose value does not change what a one-tile-per-cell offline run computes; listing them would bury the keys that matter
BENIGN = ("Number of ", "Maximum number of ", "Spatial ", "Temporal ", "Blending", "Output ", "Diagnostic output", "Undefined value",
          "Surface model types", "Open water model", "Running mode", "Forcing attributes",
          "Data assimilation", "Bias estimation", "Perturbations", "Observation perturbation", "State perturbation", "Forcing perturbation",
          "Landmask", "Slope data", "Aspect data", "Elevation", "LIS domain", "Model restart", "Routing ", "Lake model", "Glacier model",
          "Map projection", "Landcover data", "Soil texture data", "Albedo data", "Max snow albedo data", "Greenness data", "Template open water")


def source_literals():
    """All string constants of the package, including the constant parts of f-strings."""
    lits = set()
    for root, _, files in os.walk(SRC):
        for f in files:
            if f.endswith(".py") and f != "check_config.py":
                for n in ast.walk(ast.parse(open(os.path.join(root, f)).read())):
                    if isinstance(n, ast.Constant) and isinstance(n.value, str):
                        lits.add(n.value.strip())
    return lits


HINTS = {"Forcing variables list file": "the port always reads the NLDAS-2 / MERRA-2 variables it needs",
         "Noah-MP.5.0 domain resolution dy": "only dx is used; cells are taken as square"}


def check(cfg_path, case_dir=None):
    """Returns (errors, warnings), lists of strings."""
    cfg_path = resolve_config(cfg_path, case_dir)
    c = Config(cfg_path); err, warn = [], []
    base = os.path.abspath(case_dir or os.path.dirname(os.path.abspath(cfg_path)))
    val = lambda k, d="": c.d.get(k, d).split("#")[0].strip().strip('"')

    if val("Running mode") not in ("retrospective", ""):
        err.append(f"Running mode {val('Running mode')!r}: only retrospective runs are ported")
    if val("Land surface model") != "Noah-MP.5.0":
        err.append(f"Land surface model {val('Land surface model')!r}: only Noah-MP.5.0 is supported")
    src = val("Met forcing sources")
    if not (src.startswith("NLDAS2") or src in ("MERRA2", "ERA5")):
        err.append(f"Met forcing sources {src!r}: only 'NLDAS2 netcdf', 'NLDAS2 grib', 'MERRA2' and 'ERA5' are ported")
    if src == "ERA5" and val("Spatial interpolation method (met forcing)", "").strip('"').lower() != "bilinear":
        err.append("ERA5 forcing is ported with 'Spatial interpolation method (met forcing): bilinear' only (not budget-bilinear or neighbor)")
    if val("Number of nests", "1") not in ("1", ""):
        err.append("Number of nests > 1 is not ported")
    r = val("Routing model", "none").lower()
    if r not in ("none", "hymap2"):
        err.append(f"Routing model {r!r}: only none and HYMAP2 exist in this port (HYMAP2 is not part of the validated claim)")
    da = val("Data assimilation algorithm", "none").lower()
    if da not in ("none", "enkf"):
        err.append(f"Data assimilation algorithm {da!r}: only EnKF (soil moisture) exists in this port, not validated for Noah-MP 5.0")
    if val("Forcing perturbation algorithm", "none").lower() not in ("none", "gmao scheme"):
        err.append(f"Forcing perturbation algorithm {val('Forcing perturbation algorithm')!r}: only 'GMAO scheme' is ported")
    for k in ("State perturbation algorithm", "Observation perturbation algorithm"):
        if val(k, "none").lower() not in ("none", "gmao scheme"):
            err.append(f"{k} {val(k)!r} is not ported")
    for k in ("Number of ensembles per tile",):
        if val(k, "1") not in ("1",) and r == "hymap2":
            err.append("routing with more than one ensemble member is not ported")
    if val("Start mode", "coldstart") not in ("coldstart", "restart"):
        err.append(f"Start mode {val('Start mode')!r}: only coldstart and restart are ported")

    if not err:                                   # option values and files: the port's own checks, run without running the model
        try:
            from lisf_noahmp_jax.driver.params_mp50 import SetupMP50
            SetupMP50(os.path.abspath(cfg_path), base)
        except Exception as e:                    # noqa: BLE001  (report whatever the setup raises: unsupported option, missing file or key)
            err.append(f"setup: {type(e).__name__}: {e}")

    tk = val("Model output attributes file").strip("'")      # the output table: LIS writes what it selects; so does the port (driver/output_table.py)
    if not tk:
        err.append("Model output attributes file is not set (LIS and the port need it: it selects the history variables)")
    else:
        tpath = tk if os.path.isabs(tk) else os.path.join(base, tk)
        if not os.path.exists(tpath):
            err.append(f"Model output attributes file {tk!r}: not found at {tpath}")
        else:
            from lisf_noahmp_jax.driver import output_table as otab
            tbl = otab.read_table(tpath)
            ok_, na_, std_ = otab.selected(tbl)
            if not ok_:
                err.append(f"Model output attributes file {tk!r}: no variable the port can write is selected (select? = 1)")
            if na_:
                warn.append(f"output table: selected (select? = 1) but not produced by this port, so not written: {' '.join(na_)}")
            if std_:
                warn.append(f"output table: std? = 1 is not supported (no <name>_std is written): {' '.join(std_)}")
            for n in ok_:
                try:
                    if n in otab.REG:
                        otab.keys_for(tbl[n], n)
                except ValueError as e:
                    err.append(str(e))

    cut = [k for k in c.d if k.startswith("Minimum cutoff percentage")]
    if cut:                                       # one line, not six: the port makes one tile per cell, so a tiling cutoff changes nothing
        warn.append(f"Minimum cutoff percentage ({len(cut)} keys, e.g. {c.d[cut[0]].split('#')[0].strip()}): not read by this port; changing them has no effect here "
                    "(the port runs one tile per grid cell; the tiles come from the LDT parameter file, so a different tiling means re-running LDT)")
    lits = source_literals()
    for k, v in c.d.items():
        v0 = v.split("#")[0].strip()
        read = k in lits or any(k.startswith(p) and k[len(p):] in lits for p in PREFIXES) or any(k.startswith(p) and k[len(p) - 1:] in lits for p in PREFIXES)
        if not read and v0.lower() not in NEUTRAL and not k.startswith(BENIGN) and k not in cut:
            warn.append(f"{k}: {v0}   (not read by this port; changing it has no effect here" + (f": {HINTS[k]}" if k in HINTS else "") + ")")
    return err, warn


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("config"); ap.add_argument("-C", "--case-dir", default=None)
    a = ap.parse_args(argv)
    err, warn = check(a.config, a.case_dir)
    for e in err:
        print("ERROR  ", e)
    for w in warn:
        print("IGNORED", w)
    print(f"{len(err)} error(s), {len(warn)} setting(s) not read by this port.", "RESULT:", "CANNOT RUN AS IS" if err else "OK to run")
    sys.exit(1 if err else 0)


if __name__ == "__main__":
    main()
