"""End-to-end check of examples/sgp_5d: run the CLI on the shipped case and compare the history files with the real Fortran LIS 7.8 output shipped beside it.

Limits: driver/example_check.py. Needs no /panfs paths. About 1.5 min on CPU."""
import os, shutil, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
EX = os.path.join(HERE, "..", "examples", "sgp_5d")


def test_example_sgp_5d(tmp_path):
    case = tmp_path / "sgp_5d"
    shutil.copytree(EX, case, ignore=shutil.ignore_patterns("out", "reference"))
    env = dict(os.environ, JAX_PLATFORMS=os.environ.get("JAX_PLATFORMS", "cpu"))
    r = subprocess.run([sys.executable, "-c", "from lisf_noahmp_jax.cli import main; main()", "-C", str(case), str(case / "lis.config")],
                       env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    from lisf_noahmp_jax.driver import example_check     # p99 limits per variable, then G5 sanity (NaN/Inf, range, energy residual no worse than the Fortran)
    ok, txt = example_check.check(os.path.join(EX, "reference"), str(case / "out"), expect_files=20)
    assert ok, txt
