# Delivery and handoff record

Status: tagged `v0.2.1`; delivery to the LIS developer (R) pending. Acceptance and maintenance are not decided.

| Item | Evidence / owner / status |
|---|---|
| Agreed deliverables and acceptance criteria | Deliverable: a tarball with the port, example, tests, configs, scripts and results (this repository at the tagged commit). Acceptance thresholds: set by the author before the runs (`docs/PORT_ASSURANCE.md`, limits in `tests/`); **not approved by the code owners** |
| Acceptance results and client decision | None yet. Requested from R: review of `physics/noahmp50_jax.py`, Fortran wall time of the 60-day run, further reference cases and tolerances, reproduction |
| Repository and maintainer access | GitHub repository `nasa-nccs-hpda/lisf-noahmp-jax` stays private; delivery is by tarball. **Receiving maintainer: not named** |
| Setup/run/test commands verified from a fresh environment | **Target platform: Discover** (the README instructions are for Discover; outside testers also ran earlier versions on another cluster, which is not a target). Extracted tarball and `uv sync --locked`: Nexus (CPU) and Discover (CPU suite, A100 example) on the earlier tags; outside testers S and M ran the example (PASS) and the test suite on ADAPT GPU nodes (2026-11-18 to 11-30) and their findings are fixed in `v0.2.1` (README steps, node to use, ecCodes library). `v0.2.1` itself: CI green, full suite and example pass on Nexus; on Discover (2026-11-30) the CPU suite and the A100 example of the extracted tarball passed (counts and the GRIB test result not recorded); the GRIB test (needs the ecCodes C library via `eccodeslib`) is **not yet confirmed** on ADAPT, nor the new ADAPT sbatch scripts, nor re-test by M and S |
| Release commit and artifact version | `v0.2.1` (the tag points at the release commit), tarball `lisf-noahmp-jax-v0.2.1.tar.gz` made with `git archive` from the tag (checksum in the delivery email); `v0.2.0` and `v0.1.0` are superseded and were not sent; full pre-cleanup tree: tag `archive-2026-11-16` |
| Deployment target and smoke-check evidence | Not applicable (a research code run by the user; no service) |
| Operations and rollback runbook | Not applicable |
| Hosting, registry, domain, and billing ownership | Not applicable; GitHub CI (Actions) only |
| Secret locations and access transfer | None used |
| Data ownership, retention, and backup/restore | Example input is cropped NLDAS-2 (NASA GES DISC, public); CONUS and Discover run data stay in the author's and R's directories and are not in the package |
| Monitoring and support/security contacts | **None named** |
| License, notices, and third-party obligations | Apache-2.0 plus the UCAR Noah-MP terms; `LICENSE`, `NOTICE`, `licenses/` |
| Known limitations, open issues, and next steps | `README.md` (what it is not), `docs/PORT_ASSURANCE.md` (open gates G6 and G7, G8 partial): no expert review; worst tiles on R's case not examined; R's Fortran wall time unmeasured; our GNU-built MPI LIS gives wrong output at 32+ ranks (our build, not isolated) |
| Support period and responsibility after delivery | **Not decided** |
