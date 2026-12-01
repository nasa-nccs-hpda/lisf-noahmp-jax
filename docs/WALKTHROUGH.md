# Your first hour

What you receive, what to do with it in what order, and what you should see at each step. Allow about an hour; most of it is waiting for jobs. Platform: Discover. Commands are in `README.md`; this page is the map.

```
 receive            unpack + build        check the install       run your case         look at the result
 email + tarball -> environment on a  ->  5-day example      ->  your lis.config   ->  tables and maps
 + deck             login node (5 min)    RESULT: PASS (2 min)    on one A100 (4-6 min)  (2 min)
                                                                        |
                                                                        v
                                        change something -> check-config -> rerun
                                        needs something not ported? -> USER_MANUAL.md section 8
```

## 0. What you received

- `lisf-noahmp-jax-<version>.tar.gz` (22 MB): the code, an example with Fortran output, the tests, the scripts. Check its sha256 against the email.
- `noahmp_jax_handoff.pdf`: the deck. Twelve slides, five minutes. Slide 1 is your own experiment.
- Open the deck first. If you read nothing else, read slides 1 to 4.

## 1. Build the environment (login node, about 5 minutes)

Compute nodes on Discover cannot reach PyPI, so the Python environment is built on a login node. Copy the tarball to a work directory under `/discover/nobackup/$USER` (not `/tmp` or your home) and check its sha256, unpack it, load the Python module, install `uv`, run `uv sync` (the commands in `README.md`, "Run it (Discover)", step 1). The result is a `.venv` directory inside the repository. **You should see:** the last lines list `jax`, `netCDF4`, `pygrib`, and the command prints no error.

## 2. Check the install (batch job, about 2 minutes)

Submit `scripts/discover/example_a100.sbatch` (or `example_cpu.sbatch`) with `sbatch -A <your account>`. Your account is a Slurm account, not your username: `sacctmgr -nP show assoc user=$USER format=account,partition | grep gpu_a100` lists the ones that can use the A100 (first column). It runs a 5-day case that ships with Fortran output and compares the two. **You should see**, in `example_a100_<jobid>.out`, one `PASS` line per variable and, last, `RESULT: PASS`.

- If `sbatch` says "invalid account or account/partition": you may have given your username instead of an account, or the account may not have A100 access (use the `sacctmgr` line above). Use the CPU script, and ask Discover support about GPU access for step 3.
- If it ends `RESULT: FAIL`, that is a finding, not a mistake of yours; send us the file.

## 3. Run your own experiment (about 4 to 6 minutes)

Point three variables at your directories (your case directory, your Fortran history directory, a scratch directory) and submit `scripts/discover/r_case_a100.sbatch`. It uses your `lis.config` with only the end date and the output directory changed, runs 1 Oct to 1 Dec 2008 with your 30-minute step and hourly history, compares with your Fortran output, and writes a summary file. **You should see** in `rcase_a100_<jobid>.out`: a `TIMING` line (3 to 5 minutes), `history files written: 1464`, and a table with one row per variable (typical differences tiny, worst tiles larger; the weather input rows read 100% bit-identical).

## 4. Look at the result (2 minutes)

Run `tools/compare/plot_diff.py` on the summary file. **You should see** two pictures: your Fortran and the port side by side for one day with the difference map, and a page showing where the largest differences are and how they grow over time. The big differences are rare and sit in the northern snow and freeze-thaw zone; `USER_MANUAL.md` section 7 explains why and how to read them.

## 5. Change something

Copy your `lis.config`, change a date, an option or the parameter table, and run `lisf-noahmp-jax-check-config` on the copy first. It says what cannot run and which keys the port ignores. Then run it the same way as step 3 with your copy. `USER_MANUAL.md` section 4 says, setting by setting, what you can change and what happens.

## 6. When your experiment needs something that is not ported

Section 8 of the manual: use LIS (Fortran) as before for that part, or port it with the replay-test protocol, using an AI agent for the volume work and a person for the physics. Section 9 of the manual is written for someone who has not used an agent before, with ready-to-copy instructions.

## What this package does not do

It covers Noah-MP 5.0 with NLDAS-2 or MERRA-2 forcing, on one GPU. It is a research prototype; nobody who knows LIS or Noah-MP has reviewed the physics. `docs/PORT_INVENTORY.md` lists what is ported, file by file, and `docs/handoff.md` lists what has not been decided (who maintains it, who accepts it, how long it is supported).
