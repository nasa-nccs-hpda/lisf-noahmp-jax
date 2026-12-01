# Delivery and handoff record

Status: delivery to the LIS developer pending. Acceptance and maintenance are not decided.

| Item | Evidence / owner / status |
|---|---|
| Agreed deliverables and acceptance criteria | Deliverable: a tarball with the Noah-MP 5.0 port, example, tests, scripts, manual and results (this repository at the tagged commit). Acceptance thresholds: set by the author before the runs (`docs/PORT_ASSURANCE.md`, limits in `tests/`); **not approved by the code owners** |
| Acceptance results and client decision | None yet. Open with the code: expert review of `physics/noahmp50_jax.py`, further reference cases and tolerances, independent reproduction |
| Repository and maintainer access | GitHub repository `nasa-nccs-hpda/lisf-noahmp-jax` stays private; delivery is by tarball. **Receiving maintainer: not named** |
| Setup/run/test commands verified from a fresh environment | Platform: Discover, 2026-11-30/12-01. Code, tests and numbers are unchanged since the release candidates, which were installed from their tarballs in clean directories with the README's commands: the 39 tests pass on CPU nodes (10 min), the 5-day example passes on an A100 (jobs 59492803, 59492805), and the developer's experiment (1,464 hourly files) agrees with his Fortran output as reported in `docs/reports/RESULTS.md` (job 59492804: identical p99 and worst tiles to every earlier run). The config checker, the plotting tool and the README's step 5 (a shortened run to 15 Oct from a config copy in scratch, 336 files, job 59495659) were also run. This final tarball differs from the verified candidate only in documentation and in `scripts/discover/r_case_a100.sbatch` (a `SNAP` variable and a full-path `R_CFG`, both exercised by job 59495659); it has not been re-installed from its own tarball |
| Release commit and artifact version | `v0.3.0`, a moving tag: it is re-pointed at the current commit until the owner says to freeze it, so the commit and the tarball checksum in the delivery email are what identify a copy. Tarball `lisf-noahmp-jax-v0.3.0.tar.gz` made with `git archive` from the tag. Full pre-cleanup tree: tag `archive-2026-11-16` |
| Deployment target and smoke-check evidence | Not applicable (a research code run by the user; no service) |
| Operations and rollback runbook | Not applicable |
| Hosting, registry, domain, and billing ownership | Not applicable; GitHub CI (Actions) only |
| Secret locations and access transfer | None used |
| Data ownership, retention, and backup/restore | Example input is cropped NLDAS-2 (NASA GES DISC, public); the developer's case data stay in his directory and are not in the package |
| Monitoring and support/security contacts | **None named** |
| License, notices, and third-party obligations | Apache-2.0 plus the UCAR Noah-MP terms; `LICENSE`, `NOTICE`, `licenses/` |
| Known limitations, open issues, and next steps | `docs/USER_MANUAL.md` (limits), `docs/PORT_INVENTORY.md` (what is ported), `docs/PORT_ASSURANCE.md` (open gates): no expert review; the worst tiles on the developer's case are not examined; options outside the tested set are accepted but not compared with the Fortran; assimilation, routing, ensembles and restart are not validated for 5.0; our GNU-built MPI LIS gives wrong output at 32+ ranks (our build, not isolated) |
| Support period and responsibility after delivery | **Not decided** |
