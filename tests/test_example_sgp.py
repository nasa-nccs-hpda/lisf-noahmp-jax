"""End-to-end check of examples/sgp_5d: run the CLI on the shipped case and compare the history files with the real Fortran LIS 7.8 output shipped beside it.

Limits: driver/example_check.py. Needs no /panfs paths. About 1.5 min on CPU."""
import os, shutil, signal, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
EX = os.path.join(HERE, "..", "examples", "sgp_5d")


def test_example_sgp_5d(tmp_path):
    case = tmp_path / "sgp_5d"
    shutil.copytree(EX, case, ignore=shutil.ignore_patterns("out", "reference"))
    env = dict(os.environ, JAX_PLATFORMS=os.environ.get("JAX_PLATFORMS", "cpu"))
    # Output goes to a file and the whole process group is killed afterwards: spawned writer/forcing workers have been seen to outlive the CLI and
    # hold a captured pipe, so subprocess.run(capture_output=True) then waits for ever (Discover, 2026-12-16 and 2026-12-18).
    log = tmp_path / "cli.log"
    with open(log, "w") as f:
        p = subprocess.Popen([sys.executable, "-c", "from lisf_noahmp_jax.cli import main; main()", "-C", str(case), str(case / "lis.config")],
                             env=env, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            rc = p.wait(timeout=1500)
        except subprocess.TimeoutExpired:
            rc = "timeout"
        finally:
            try: os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError: pass
    assert rc == 0, f"CLI returned {rc}; log tail:\n" + log.read_text()[-2000:]
    from lisf_noahmp_jax.driver import example_check     # p99 limits per variable, then G5 sanity (NaN/Inf, range, energy residual no worse than the Fortran)
    ok, txt = example_check.check(os.path.join(EX, "reference"), str(case / "out"), expect_files=20)
    assert ok, txt
