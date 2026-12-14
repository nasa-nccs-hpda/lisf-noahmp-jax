# Delivery and handoff record

Status: delivery to the LIS developer pending. Acceptance and maintenance are not decided.

| Item | Evidence / owner / status |
|---|---|
| Agreed deliverables and acceptance criteria | Deliverable: a tarball with the Noah-MP 5.0 port, example, tests, scripts, manual and results (this repository at the tagged commit). Acceptance thresholds: set by the author before the runs (`docs/PORT_ASSURANCE.md`, limits in `tests/`); **not approved by the code owners** |
| Acceptance results and client decision | None yet. Open with the code: expert review of `physics/noahmp50_jax.py`, further reference cases and tolerances, independent reproduction |
| Repository and maintainer access | GitHub repository `nasa-nccs-hpda/lisf-noahmp-jax` stays private; delivery is by tarball. **Receiving maintainer: not named** |
| Setup/run/test commands verified from a fresh environment | Platform: Discover, 1 Dec 2026. Installed from the earlier `v0.3.0` builds (physics and driver code identical to `v0.3.2`) (commit b2d51d5, sha256 d928bcc0f2287a2c2892ef7a06383330f3cb7038c126837b2a370409cace5931) in a clean directory with the README's commands: the 39 tests pass on CPU nodes (10 min, job 59495773), the 5-day example passes on an A100 (59495771), the developer's experiment (1,464 hourly files) agrees with his Fortran output as reported in `docs/reports/RESULTS.md` (59495772: identical p99 and worst tiles to every earlier run), and a shortened run from a config copy in scratch completed (336 files, 59495774); the config checker and the plotting tool ran. Later commits to this tag change documentation only. The final retag after the testers' first round (README and deck wording, the uv cache location and disk-space notes) changed documentation only and was checked from its own tarball with step 1 and the example (see the delivery email for its checksum) |
| Release commit and artifact version | `v0.3.2`, tarball `lisf-noahmp-jax-v0.3.2.tar.gz` made with `git archive` from the tag (commit and checksum in the delivery email). `v0.3.0` (commit 2836fe1) is the first build given to the testers and is not moved; `v0.3.1` (09b93a5) adds the README's and job script's explanation of the end date; `v0.3.2` adds the config checker's report that the tiling cutoff keys are ignored (one test). Neither earlier tag is moved. Full pre-cleanup tree: tag `archive-2026-11-16` |
| Deployment target and smoke-check evidence | Not applicable (a research code run by the user; no service) |
| Operations and rollback runbook | Not applicable |
| Hosting, registry, domain, and billing ownership | Not applicable; GitHub CI (Actions) only |
| Secret locations and access transfer | None used |
| Data ownership, retention, and backup/restore | Example input is cropped NLDAS-2 (NASA GES DISC, public); the developer's case data stay in his directory and are not in the package |
| Monitoring and support/security contacts | **None named** |
| License, notices, and third-party obligations | Apache-2.0 plus the UCAR Noah-MP terms; `LICENSE`, `NOTICE`, `licenses/` |
| Known limitations, open issues, and next steps | `docs/USER_MANUAL.md` (limits), `docs/PORT_INVENTORY.md` (what is ported), `docs/PORT_ASSURANCE.md` (open gates): no expert review; the worst tiles on the developer's case are not examined; options outside the tested set are accepted but not compared with the Fortran; assimilation, routing, ensembles and restart are not validated for 5.0; our GNU-built MPI LIS gives wrong output at 32+ ranks (our build, not isolated) |
| Support period and responsibility after delivery | **Not decided** |
