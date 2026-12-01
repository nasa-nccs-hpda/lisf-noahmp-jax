# Delivery and handoff record

Status: delivery to the LIS developer pending. Acceptance and maintenance are not decided.

| Item | Evidence / owner / status |
|---|---|
| Agreed deliverables and acceptance criteria | Deliverable: a tarball with the Noah-MP 5.0 port, example, tests, scripts, manual and results (this repository at the tagged commit). Acceptance thresholds: set by the author before the runs (`docs/PORT_ASSURANCE.md`, limits in `tests/`); **not approved by the code owners** |
| Acceptance results and client decision | None yet. Open with the code: expert review of `physics/noahmp50_jax.py`, further reference cases and tolerances, independent reproduction |
| Repository and maintainer access | GitHub repository `nasa-nccs-hpda/lisf-noahmp-jax` stays private; delivery is by tarball. **Receiving maintainer: not named** |
| Setup/run/test commands verified from a fresh environment | Platform: Discover. Release candidate of this version, 2026-11-30/12-01, on Discover: the 38 tests pass on CPU nodes (10 min), the 5-day example passes on an A100, and the developer's experiment (1,464 hourly files) agrees with his Fortran output as reported in `docs/reports/RESULTS.md` (typical p99 and worst tiles identical to the earlier runs of the code before the 5.0-only cleanup). The final tarball (`v0.3.0`; v0.3.1 was re-verified from its tarball on Discover with the same results, jobs 59491770 to 59491773; v0.3.2 to v0.3.5 have identical code; v0.3.6 and v0.3.7 differ only in the config-path lookup (driver/config.py, check_config.py, lis.py) and an R_CFG variable (config file name) in the r_case job scripts) was then installed from a clean directory with the README's commands: the config checker, the plotting tool, the example on an A100 and on CPU all passed |
| Release commit and artifact version | `v0.3.7` (from v0.3.0, commit 5c31b5c: a config given by bare name is also looked for in the case directory, with a clear error if absent (one new test, 39 in all); documentation: walkthrough facts, the basis of the Fortran time, slide 5 definitions, README step 1 says where to unpack and to check the checksum, and how to find your Slurm account; code, tests and numbers identical), tarball `lisf-noahmp-jax-v0.3.7.tar.gz` made with `git archive` from the tag (checksum in the delivery email); full pre-cleanup tree: tag `archive-2026-11-16` |
| Deployment target and smoke-check evidence | Not applicable (a research code run by the user; no service) |
| Operations and rollback runbook | Not applicable |
| Hosting, registry, domain, and billing ownership | Not applicable; GitHub CI (Actions) only |
| Secret locations and access transfer | None used |
| Data ownership, retention, and backup/restore | Example input is cropped NLDAS-2 (NASA GES DISC, public); the developer's case data stay in his directory and are not in the package |
| Monitoring and support/security contacts | **None named** |
| License, notices, and third-party obligations | Apache-2.0 plus the UCAR Noah-MP terms; `LICENSE`, `NOTICE`, `licenses/` |
| Known limitations, open issues, and next steps | `docs/USER_MANUAL.md` (limits), `docs/PORT_INVENTORY.md` (what is ported), `docs/PORT_ASSURANCE.md` (open gates): no expert review; the worst tiles on the developer's case are not examined; options outside the tested set are accepted but not compared with the Fortran; assimilation, routing, ensembles and restart are not validated for 5.0; our GNU-built MPI LIS gives wrong output at 32+ ranks (our build, not isolated) |
| Support period and responsibility after delivery | **Not decided** |
