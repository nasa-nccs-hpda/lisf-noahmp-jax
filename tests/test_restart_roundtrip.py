"""Restart check that CI can run (the run-level evidence is docs/reports/RESTART_CHECK_20261214.md, SGP against the stock Fortran).

On the shipped example case (examples/sgp_5d, 616 tiles, no Fortran needed):
  S  straight, 1 to 3 Jan, restart written at the end
  A  1 to 2 Jan, restart written at the end
  B  2 to 3 Jan, started from A's restart, restart written at the end
Checks: B's final restart and B's history files are bit-identical to S's (a split run equals a straight run), and writing a
restart and reading it back returns the state unchanged. Limits: one winter case, default options, no snow at coldstart, no
irrigation or crop state, no comparison with a Fortran restart here (that is the report above). About 3 to 5 min on CPU."""
import glob, os, re, shutil, signal, subprocess, sys
import numpy as np
import netCDF4 as nc

HERE = os.path.dirname(os.path.abspath(__file__))
EX = os.path.join(HERE, "..", "examples", "sgp_5d")


def _setk(cfg, key, val):
    L = open(cfg).read().split("\n"); hit = 0
    for i, l in enumerate(L):
        if re.match(r"^%s\s*:" % re.escape(key), l):
            L[i] = "%s: %s" % (key, val); hit += 1
    assert hit == 1, (key, hit)
    open(cfg, "w").write("\n".join(L))


def _run(tmp, name, d0, d1, restart_in=None):
    case = tmp / name
    shutil.copytree(EX, case, ignore=shutil.ignore_patterns("out", "reference"))
    cfg = str(case / "lis.config")
    _setk(cfg, "Starting day", d0); _setk(cfg, "Ending day", d1)
    _setk(cfg, "Surface model output interval", "6hr"); _setk(cfg, "Output model restart files", "1")
    if restart_in:
        _setk(cfg, "Start mode", "restart"); _setk(cfg, "Noah-MP.5.0 restart file", restart_in)
    env = dict(os.environ, JAX_PLATFORMS=os.environ.get("JAX_PLATFORMS", "cpu"))
    # Output goes to a file, not a pipe, and the whole process group is killed afterwards: the driver's spawned worker pools can
    # outlive the run and, if they hold a pipe, subprocess.run would wait on it for ever (seen twice on a Discover node, 2026-12-16).
    log = case / "run.log"
    with open(log, "w") as f:
        p = subprocess.Popen([sys.executable, "-c", "from lisf_noahmp_jax.cli import main; main()", "-C", str(case), cfg],
                             env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            rc = p.wait(timeout=1500)
        except subprocess.TimeoutExpired:
            rc = None
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        p.wait()
    assert rc == 0, "rc=%s (None = timeout)\n%s" % (rc, log.read_text()[-2000:])
    rst = glob.glob(str(case / "out" / "SURFACEMODEL" / "*" / "LIS_RST_NoahMP50_*.nc"))
    assert len(rst) == 1, rst
    return case, rst[0]


def _same_nc(a, b):
    """every variable of two netCDF files equal in raw bytes; returns the list of differing variables"""
    da, db = nc.Dataset(a), nc.Dataset(b)
    assert set(da.variables) == set(db.variables)
    bad = []
    for k in da.variables:
        if k == "time":
            continue
        x, y = np.asarray(da[k][:]), np.asarray(db[k][:])
        if x.shape != y.shape or x.tobytes() != y.tobytes():
            bad.append(k)
    return bad


import pytest


@pytest.fixture(scope="module")
def runs(tmp_path_factory):
    """S (straight), A (day 1, restart written) and B (day 2 from A's restart); each CLI run is a separate process."""
    tmp = tmp_path_factory.mktemp("restart")
    case_s, rst_s = _run(tmp, "S", 1, 3)
    case_a, rst_a = _run(tmp, "A", 1, 2)
    case_b, rst_b = _run(tmp, "B", 2, 3, restart_in=rst_a)
    return dict(tmp=tmp, case_s=case_s, rst_s=rst_s, case_a=case_a, rst_a=rst_a, case_b=case_b, rst_b=rst_b)


def test_split_run_equals_straight_run(runs):
    r = runs
    assert _same_nc(r["rst_a"], r["rst_s"]) != [], "control: a restart one day earlier must differ from the final one"
    assert _same_nc(r["rst_s"], r["rst_b"]) == [], "final restart of the split run differs from the straight run"
    n = 0
    for fb in sorted(glob.glob(str(r["case_b"] / "out" / "SURFACEMODEL" / "*" / "LIS_HIST_*.nc"))):
        fs = str(r["case_s"] / os.path.relpath(fb, r["case_b"]))
        if os.path.exists(fs):
            assert _same_nc(fb, fs) == [], os.path.basename(fb)
            n += 1
    assert n >= 3, "too few history files compared: %d" % n


def test_write_read_restart_roundtrip(runs):
    import datetime as dt
    from lisf_noahmp_jax.driver import run_mp as R
    from lisf_noahmp_jax.driver.params_mp50 import SetupMP50
    case = runs["case_a"]
    S = SetupMP50(str(case / "lis.config"), str(case))
    st0 = S.initial_state()
    st = R.read_restart(runs["rst_a"], S, st0)
    out2 = str(runs["tmp"] / "again.nc")
    R.write_restart(out2, S, st, dt.datetime(2017, 1, 2))
    st2 = R.read_restart(out2, S, st0)
    for k in ("SMC", "SMH2O", "STC", "SWE", "SNDPTH", "ZSNSO", "SNICE", "SNLIQ"):
        assert np.asarray(st[k]).tobytes() == np.asarray(st2[k]).tobytes(), k
