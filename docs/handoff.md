# Delivery and handoff record

Status: tagged `v0.2.2`; delivery to the LIS developer (R) pending. Acceptance and maintenance are not decided.

| Item | Evidence / owner / status |
|---|---|
| Agreed deliverables and acceptance criteria | Deliverable: a tarball with the port, example, tests, configs, scripts and results (this repository at the tagged commit). Acceptance thresholds: set by the author before the runs (`docs/PORT_ASSURANCE.md`, limits in `tests/`); **not approved by the code owners** |
| Acceptance results and client decision | None yet. Open with the code: review of `physics/noahmp50_jax.py`, further reference cases and tolerances, reproduction. R's Fortran wall time was derived from his history file timestamps (22 min 29 s for 1 Oct to 30 Nov 2008 on 60 ranks, hourly output), not from a timed run |
| Repository and maintainer access | GitHub repository `nasa-nccs-hpda/lisf-noahmp-jax` stays private; delivery is by tarball. **Receiving maintainer: not named** |
| Setup/run/test commands verified from a fresh environment | **Target platform: Discover.** Discover: only the earlier build `12d535c` was unpacked and tested there (2026-11-16: CPU suite 49 passed, A100 example passed); **`v0.2.2` has not yet been run on Discover** (verified from the job history: no later tarball test exists). `v0.2.2`: CI green; full suite and example pass on Nexus; outside testers ran earlier versions on another cluster (their findings are fixed in `v0.2.2`). Independent read-through of the Discover instructions by a person: pending |
| Release commit and artifact version | `v0.2.2` (the tag points at the release commit), tarball `lisf-noahmp-jax-v0.2.2.tar.gz` made with `git archive` from the tag (checksum in the delivery email); `v0.2.1`, `v0.2.0` and `v0.1.0` are superseded and were not sent; full pre-cleanup tree: tag `archive-2026-11-16` |
| Deployment target and smoke-check evidence | Not applicable (a research code run by the user; no service) |
| Operations and rollback runbook | Not applicable |
| Hosting, registry, domain, and billing ownership | Not applicable; GitHub CI (Actions) only |
| Secret locations and access transfer | None used |
| Data ownership, retention, and backup/restore | Example input is cropped NLDAS-2 (NASA GES DISC, public); CONUS and Discover run data stay in the author's and R's directories and are not in the package |
| Monitoring and support/security contacts | **None named** |
| License, notices, and third-party obligations | Apache-2.0 plus the UCAR Noah-MP terms; `LICENSE`, `NOTICE`, `licenses/` |
| Known limitations, open issues, and next steps | `README.md` (what it is not), `docs/PORT_ASSURANCE.md` (open gates G6 and G7, G8 partial): no expert review; worst tiles on R's case not examined; R's Fortran wall time known only from history file timestamps (not a timed run); our GNU-built MPI LIS gives wrong output at 32+ ranks (our build, not isolated) |
| Support period and responsibility after delivery | **Not decided** |
