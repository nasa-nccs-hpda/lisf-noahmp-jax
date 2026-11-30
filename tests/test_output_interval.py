"""History output interval: taken from the 'Surface model output interval' key of lis.config unless --hours is given (whole hours only)."""
import pytest
from lisf_noahmp_jax.driver.config import Config
from lisf_noahmp_jax.driver.lis import output_hours


def _cfg(tmp_path, line):
    p = tmp_path / "lis.config"; p.write_text(line + "\n"); return Config(str(p))


@pytest.mark.parametrize("line,hours", [("Surface model output interval: 1hr", 1), ("Surface model output interval: 3hr  # comment", 3),
                                        ("Surface model output interval: 1da", 24), ("Running mode: retrospective", 6)])
def test_interval_from_config(tmp_path, line, hours):
    assert output_hours(_cfg(tmp_path, line)) == hours


def test_override_wins(tmp_path):
    assert output_hours(_cfg(tmp_path, "Surface model output interval: 1hr"), 3) == 3


def test_subhourly_rejected(tmp_path):
    with pytest.raises(SystemExit):
        output_hours(_cfg(tmp_path, "Surface model output interval: 30mn"))
