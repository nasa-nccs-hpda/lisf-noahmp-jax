"""History output follows the LIS model output attributes table (driver/output_table.py): names, select?, timeavg?, min/max?, units and sign.
Fast: no model run. The last test compares the variable set with the shipped Fortran reference of examples/sgp_5d."""
import glob, os
import numpy as np
import pytest
import netCDF4 as nc

from lisf_noahmp_jax.driver import output_table as T

HERE = os.path.dirname(os.path.abspath(__file__))
EX = os.path.join(HERE, "..", "examples", "sgp_5d")
F32 = np.float32
U = F32(-9999.0)

TABLE = """#short_name select? units signconv timeavg? min/max? std? vert.levels grib_id grib_scale
Qle:      1  W/m2    UP   1 1 0 1 121 10   # Latent Heat Flux
Qh:       1  W/m2    UP   2 0 0 1 122 10   # Sensible Heat Flux
Qg:       1  W/m2    DN   0 0 0 1 155 10   # Ground heat flux
Evap:     1  kg/m2s  DN   0 0 0 1  57 10000   # sign differs from the model's UP
Qs:       1  kg/m2   OUT  3 0 0 1 235 10000   # amount, accumulated
Qsb:      1  kg/m2s  OUT  1 0 0 1 254 10000   # rate, averaged
Albedo:   1  -       -    0 0 0 1  84 100   # fraction
Swnet:    0  W/m2    DN   0 0 0 1 111 10   # not selected
SoilMoist: 1 m3/m3   -    1 0 0 4  86 1000   # layered
Tair_f:   1  K       -    0 1 1 1  11 10   # std not supported
BARE2MT:  1  K       -    0 0 0 1   1 1   # not produced by the port
Landcover: 1 -       -    0 0 0 1  1 1   # static
"""


@pytest.fixture
def table(tmp_path):
    p = tmp_path / "t.TBL"; p.write_text(TABLE)
    return T.read_table(str(p))


def test_read_table_columns(table):
    e = table["Qle"]
    assert (e.select, e.units, e.signconv, e.timeavg, e.minmax, e.std, e.vlevels) == (1, "W/m2", "UP", 1, 1, 0, 1)
    assert table["Swnet"].select == 0 and table["Tair_f"].std == 1 and table["SoilMoist"].vlevels == 4


def test_selected_reports_unavailable_and_std(table):
    ok, na, std = T.selected(table)
    assert "Swnet" not in ok and "Qle" in ok and "Landcover" in ok
    assert na == ["BARE2MT"] and std == ["Tair_f"]


def _fields(n=3, defined=(True, True, True)):
    """Window of 3 steps for 3 tiles: key -> arrays. Tile 2 has no defined value for any key."""
    vals = np.array([[1.0, 2.0, 6.0], [10.0, 20.0, 60.0], [0.0, 0.0, 0.0]], F32)   # tile x step
    ok = np.array([[1, 1, 1], [1, 1, 1], [0, 0, 0]], bool)
    sm = {}; cnt = {}; last = {}; mn = {}; mx = {}
    keys = ["Qle", "Qh", "Qg", "Evap", "Qs_rate", "Qs_amount", "Qsb_rate", "Qsb_amount", "Albedo", "Tair_f", "SWE"] + \
           [f"SoilMoist{k}" for k in range(1, 5)]
    for k in keys:
        v = vals.copy()
        sm[k] = np.where(ok, v, 0).sum(1).astype(F32); cnt[k] = ok.sum(1).astype(F32)
        last[k] = np.where(ok[:, -1], v[:, -1], U).astype(F32)
        mn[k] = np.where(ok.any(1), np.where(ok, v, 1e30).min(1), 3e38).astype(F32)
        mx[k] = np.where(ok.any(1), np.where(ok, v, -1e30).max(1), -3e38).astype(F32)
    return sm, cnt, last, mn, mx


def _run(table):
    sm, cnt, last, mn, mx = _fields()
    static = {"Landcover": np.array([4, 5, 6], F32)}
    out = T.assemble(table, sm, cnt, last, mn, mx, static, {})
    return {name: (data, layered, meta, base) for name, data, layered, meta, base in out}


def test_names_follow_select_and_timeavg(table):
    got = _run(table)
    assert set(got) == {"Qle_tavg", "Qle_min", "Qle_max", "Qh_tavg", "Qh_inst", "Qg_inst", "Evap_inst", "Qs_acc", "Qsb_tavg", "Albedo_inst",
                        "SoilMoist_tavg", "Tair_f_inst", "Tair_f_min", "Tair_f_max", "Landcover_inst"}


def test_values_inst_tavg_acc_minmax(table):
    got = _run(table)
    assert np.allclose(got["Qle_tavg"][0], [3.0, 30.0, -9999.0])            # sum of defined values / their number; no defined value -> -9999
    assert np.allclose(got["Qle_min"][0], [1.0, 10.0, -9999.0]) and np.allclose(got["Qle_max"][0], [6.0, 60.0, -9999.0])
    assert np.allclose(got["Qh_inst"][0], [6.0, 60.0, -9999.0])             # the last defined value of the window
    assert np.allclose(got["Qs_acc"][0], [9.0, 90.0, -9999.0])              # accumulated: the sum
    assert got["SoilMoist_tavg"][1] and len(got["SoilMoist_tavg"][0]) == 4


def test_sign_flips_when_table_direction_differs(table):
    got = _run(table)
    assert np.allclose(got["Evap_inst"][0], [-6.0, -60.0, -9999.0])         # model UP, table DN: sign flipped (LIS diagnoseDataEntry)
    assert np.allclose(got["Qg_inst"][0], [6.0, 60.0, -9999.0])             # DN = DN: unchanged
    assert got["Tair_f_min"][0][0] == 1.0                                   # min/max without a flip


def test_qs_units_choose_rate_or_amount(table):
    assert T.keys_for(table["Qs"], "Qs") == (["Qs_amount"], "amount")
    assert T.keys_for(table["Qsb"], "Qsb") == (["Qsb_rate"], "rate")
    got = _run(table)
    assert got["Qs_acc"][2][0] == "kg m-2"                                  # the amount carries kg m-2
    assert got["Qsb_tavg"][2][0] == "kg m-2 s-1"
    bad = T.Entry("Qs", 1, "furlongs", "OUT", 0, 0, 0, 1)
    with pytest.raises(ValueError):
        T.keys_for(bad, "Qs")


def test_albedo_is_a_fraction_with_dash_units(table):
    assert T.META["Albedo"][0] == "-" and T.META["Snowcover"][0] == "-"
    assert np.allclose(_run(table)["Albedo_inst"][0][:2], [6.0, 60.0])      # the diagnostic is stored as given: the model passes a fraction


def test_registry_metadata_complete():
    for n in list(T.REG) + list(T.STATIC) + list(T.SPECIAL):
        assert n in T.META, n
    for n, r in T.REG.items():
        assert (r["keys"] is None) == ("variants" in r), n


def test_example_table_names_equal_the_fortran_reference():
    """The example's output table selects what the shipped Fortran reference contains: same variable names, no more, no fewer (R's finding, 2026-12)."""
    tbl = T.read_table(os.path.join(EX, "MODEL_OUTPUT_LIST.TBL.noahmp5"))
    sm, cnt, last, mn, mx = (dict() for _ in range(5))
    for n, e in tbl.items():
        if e.select and n in T.REG:
            for k in T.keys_for(e, n)[0]:
                for d, v in ((sm, 0.0), (cnt, 1.0), (last, 0.0), (mn, 0.0), (mx, 0.0)):
                    d[k] = np.zeros(2, F32) + F32(v)
    static = {n: np.zeros(2, F32) for n in T.STATIC}; special = {n: np.zeros(2, F32) for n in T.SPECIAL}
    names = {x[0] for x in T.assemble(tbl, sm, cnt, last, mn, mx, static, special)}
    ref = sorted(glob.glob(os.path.join(EX, "reference", "SURFACEMODEL", "*", "LIS_HIST_*.nc")))
    d = nc.Dataset(ref[0])
    fortran = {v for v in d.variables if v not in ("lat", "lon", "time")}
    assert names == fortran, (sorted(names - fortran), sorted(fortran - names))


def test_table_path_quoted_with_single_or_double_quotes(tmp_path):
    """R's configuration writes the path in single quotes ('./input/MODEL_OUTPUT_LIST_noahmp5_NLDAS.TBL'); the verification of the first v0.3.3 candidate caught it."""
    import shutil
    from lisf_noahmp_jax.driver.config import Config
    from lisf_noahmp_jax.driver.check_config import check
    case = tmp_path / "sgp_5d"
    shutil.copytree(EX, case, ignore=shutil.ignore_patterns("out", "reference"))
    cfg = case / "lis.config"
    lines = cfg.read_text().splitlines()
    key = [i for i, ln in enumerate(lines) if ln.startswith("Model output attributes file")][0]
    path = lines[key].split(":", 1)[1].split("#")[0].strip().strip("'\"")
    for quoted in (f"'{path}'", f'"{path}"', path):
        lines[key] = f"Model output attributes file:           {quoted}"
        cfg.write_text("\n".join(lines) + "\n")
        assert Config(str(cfg)).p("Model output attributes file") == path
        err, _ = check(str(cfg), str(case))
        assert not [e for e in err if "output attributes" in e], (quoted, err)
