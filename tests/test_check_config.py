"""lisf-noahmp-jax-check-config: the shipped example passes; unsupported models, routing and option values are reported as errors, and a
setting the port never reads is listed. Needs no data beyond examples/sgp_5d (about 10 s)."""
import os, re
from lisf_noahmp_jax.driver import check_config

EX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "examples", "sgp_5d")


def _variant(tmp_path, subs):
    s = open(os.path.join(EX, "lis.config")).read()
    for pat, rep in subs:
        s, n = re.subn(pat, rep, s, flags=re.M); assert n == 1, pat
    p = tmp_path / "lis.config"; p.write_text(s); return str(p)


def test_example_ok():
    err, warn = check_config.check(os.path.join(EX, "lis.config"), EX)
    assert err == []


def test_unsupported_settings(tmp_path):
    for pat, rep, text in [(r'^Land surface model:.*', 'Land surface model: "Noah.3.9"', "Land surface model"),
                           (r'^Routing model:.*', 'Routing model: HYMAP3', "Routing model"),
                           (r'^Met forcing sources:.*', 'Met forcing sources: "GDAS"', "Met forcing sources"),
                           (r'(surface resistance option:\s+)1', r'\g<1>9', "rsf=9")]:
        err, _ = check_config.check(_variant(tmp_path, [(pat, rep)]), EX)
        assert any(text in e for e in err), (text, err)


def test_unread_key_listed(tmp_path):
    p = _variant(tmp_path, [(r'^Albedo data source:.*', 'Albedo data source: LDT\nSome new switch: 3')])
    _, warn = check_config.check(p, EX)
    assert any(w.startswith("Some new switch") for w in warn)


def test_config_found_in_case_dir_and_clear_error(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    err, _ = check_config.check("lis.config", EX)            # bare name, resolved inside the case directory
    assert err == []
    try:
        check_config.check("no_such.config", EX)
    except SystemExit as e:
        assert "not found" in str(e) and "no_such.config" in str(e)
    else:
        raise AssertionError("expected SystemExit")


def test_tiling_cutoff_reported_as_ignored(tmp_path):
    p = _variant(tmp_path, [(r'^(Minimum cutoff percentage \(surface type tiles\):).*', r'\g<1> 0.1')])
    _, warn = check_config.check(p, EX)
    assert sum(w.startswith("Minimum cutoff percentage") for w in warn) == 1       # one consolidated line
