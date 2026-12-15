"""LDT parameter processing (src/lisf_noahmp_jax/ldt.py): the helpers and the refusals. The comparison with LDT's own file needs the raw maps of
Discover (tools/compare/ldt_check.py, docs/reports/LDT_NOAHMP5_20261215.md)."""
import numpy as np
import pytest

from lisf_noahmp_jax import ldt


def test_nint_rounds_half_away_from_zero():
    v = np.array([0.5, 1.5, 2.5, -0.5, -1.5, 0.49, -0.49], np.float32)
    assert ldt.nint(v).tolist() == [1, 2, 3, -1, -2, 0, 0]


def test_unsupported_land_surface_model_is_refused(tmp_path):
    cfg = tmp_path / "ldt.config"
    cfg.write_text('Land surface model:                     "Noah.3.3"\nMap projection of the LIS domain: "latlon"\n')
    with pytest.raises(NotImplementedError, match="Noah-MP.4.0.1 and Noah-MP.5.0"):
        ldt.process(str(cfg))


def test_domain_cell_centres_and_halo(tmp_path):
    from lisf_noahmp_jax.driver.config import Config
    cfg = tmp_path / "ldt.config"
    cfg.write_text('Map projection of the LIS domain: "latlon"\nRun domain lower left lat: 35.0\nRun domain lower left lon: -98.0\n'
                   'Run domain upper right lat: 36.0\nRun domain upper right lon: -97.0\nRun domain resolution (dx): 0.25\nRun domain resolution (dy): 0.25\n')
    d = ldt.Domain(Config(str(cfg)))
    assert (d.ny, d.nx) == (5, 5)
    assert d.lat.shape == (5, 5) and d.lat_b.shape == (9, 9)                      # a two-cell halo on each side
    assert d.lat[0, 0] == np.float32(35.0) and d.lon[0, 0] == np.float32(-98.0) and d.lat[-1, 0] == np.float32(36.0)
