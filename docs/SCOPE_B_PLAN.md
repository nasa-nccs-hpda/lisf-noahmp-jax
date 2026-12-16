# Scope B (other LIS land models): status and plan, 16 Dec 2026

Sizes are Fortran lines under `lis/surfacemodels/land/<model>` (LIS 7.8, commit 95ae9791a); they are a rough cost measure only.

## Already ported earlier (Oct 2026, `jax-port/`, not packaged in `lisf-noahmp-jax`)
Noah 2.7.1 (`noah271_jax.py`), Noah 3.9 (`noah39_jax.py`, replay of 413,952 real calls, two option sets), Noah-MP 3.6 and 4.0.1 (`noahmp36_jax.py`, `noahmp401_jax.py`, glacier branch, restart, EnKF), CLSM F2.5 (`clsm_jax.py`, 76,088 tiles, 13.6x on one V100), Mosaic (`mosaic_jax.py`). Evidence is in `jax-port/LOG.md`; the 4.0.1 physics was removed from `lisf-noahmp-jax` on 2026-11-16 (commit a547b44, "Noah-MP 5.0 only"; tag `archive-2026-11-16` keeps it).

## Not ported, ranked by cost and likely use
| Rank | Model | Fortran lines | Why this order |
|---|---|---|---|
| 1 | Noah 3.6, 3.3, 3.2 | 18,116 / 20,139 / 15,239 | one SFLX lineage with Noah 3.9; mostly option and table deltas on `noah39_jax.py`; the dump hook and replay recipe exist |
| 2 | AWRAL 6.0.0 | 2,577 | small; water balance only |
| 3 | VIC 4.1.1 / 4.1.2 | ~1,200 / ~1,600 Fortran wrappers around C physics | small wrappers, but the physics is C and has to be read separately |
| 4 | GeoWRSI 2 | 4,830 | water-requirement model, little physics |
| 5 | JULES 5.4 / 5.x | 6,292 / 10,735 | large state, many options |
| 6 | RDHM 3.5.6, HySSiB, RUC 3.7, CABLE | 6,675 / 8,385 / 16,779 / 16,461 | each a separate port |
| 7 | CLM 2, SUMMA, AC 7.2 | 37,086 / 51,655 / 45,499 | each is a project of its own |

## Recipe per model (what makes a model "compared")
1. LDT parameter file and a LIS run for the model on the SGP domain (a configuration recipe like `tools/fortran/discrim_campaign.sh`).
2. Hook the model's driver call to dump inputs and outputs (patch in `jax-port/lis_patches/`, built on a copy of the tree).
3. Port; replay every dumped call; record bitwise percent and p99 / max per field; repeat with a wrong option to show the data tell the option apart.
4. End-to-end run against the Fortran history files.

## Not done
No new model was ported on 15-16 Dec. Packaging the October ports into `lisf-noahmp-jax` (as `lisf_noahmp_jax.models.*`) is a mechanical but separate task; not started.
