"""The handoff deck (13 slides): the result on the developer's experiment, speed, agreement, what is covered, what can be changed, how to run it,
what to do when an experiment needs more, how to work with an AI agent, what is not done, where to start. Noah-MP 5.0 only.
Numbers are typed in from docs/reports/RESULTS.md and docs/PORT_INVENTORY.md; figures from docs/figures/ (tools/compare/plot_diff.py).
usage: python3 build_deck.py   (reportlab + Pillow, no network; a text block that does not fit raises)"""
import os
import deck_layout as L
from deck_layout import AMBER, BLUE, GREEN, INK, INK2, MUTED, ORANGE, RULE, CARD, CARD2, W, H, MARGIN, banner, footer, card, header, Page
from reportlab.pdfgen import canvas

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figures")
DATE = "2026-11-30"
L.FOOTER_DATE = DATE
EYE = "NOAH-MP 5.0 ON JAX | HANDOFF"
CW, GAP = (W - 2 * MARGIN - 16) / 2, 16
SRC = "docs/reports/RESULTS.md; docs/PORT_INVENTORY.md; docs/USER_MANUAL.md"


def _page(title, subtitle, size=24):
    p = Page(title)
    return p, header(p, EYE, title, subtitle, size)


def _metric(p, x, y, w, h, value, label, detail, color=GREEN):
    card(p, x, y, w, h, color)
    p.text(x + 15, y + 6, w - 30, value, 22, INK, True, maxh=28)
    p.text(x + 15, y + 34, w - 30, label, 10, INK2, True, maxh=14)
    p.text(x + 15, y + 50, w - 30, detail, 8.8, MUTED, maxh=h - 54)


def _cards(p, x, y, w, h, title, items, accent=BLUE, size=10.2, gap=6):
    card(p, x, y, w, h, accent)
    p.text(x + 15, y + 11, w - 30, title, 12, INK, True, maxh=22)
    yy = y + 34
    for it in items:
        p.text(x + 16, yy, 12, "+", size, accent, True)
        yy += p.text(x + 30, yy, w - 46, it, size, INK2) + gap
    if yy - gap > y + h:
        L.OVERFLOWS.append("%s: card '%s' needs %.0f pt, box %.0f pt" % (p.name, title, yy - gap - y, h))


def _save(path, title, slides):
    L.OVERFLOWS.clear()
    c = canvas.Canvas(path, pagesize=(W, H)); c.setTitle(title); c.setAuthor("LISF JAX port")
    prev = os.path.join(HERE, "preview"); os.makedirs(prev, exist_ok=True)
    for i, make in enumerate(slides, 1):
        p = make(i); p.to_pdf(c); p.to_png(os.path.join(prev, "slide_%02d.png" % i))
    c.save()
    for q in L.OVERFLOWS:
        print("OVERFLOW:", q)
    if L.OVERFLOWS:
        raise RuntimeError("%d layout overflow(s) in %s" % (len(L.OVERFLOWS), path))
    print("wrote", path, len(slides), "slides")


def box(p, x, y, w, h, title, body, color=BLUE, tsize=10.5, bsize=9):
    p.rect(x, y, w, h, CARD2, 8, color)
    p.text(x + 10, y + 8, w - 20, title, tsize, color, True, maxh=16)
    p.text(x + 10, y + 26, w - 20, body, bsize, INK2, mono=False, maxh=h - 30)


def arrow(p, x1, y, x2, color=MUTED):
    p.line(x1, y, x2 - 6, y, color, 2)
    p.text(x2 - 10, y - 7, 12, ">", 14, color, True)


def varrow(p, x, y1, y2, color=MUTED):
    p.line(x, y1, x, y2 - 8, color, 2)
    p.text(x - 4, y2 - 16, 12, "v", 13, color, True)


def slides():
    def s1(n):
        p, y = _page("Noah-MP 5.0 on a GPU: your experiment in 3.5 minutes",
                     "Your NLDAS-2 case, your lis.config, 76,180 tiles, 1 Oct to 1 Dec 2008, on one A100, against your 60-rank Fortran job over the same two months.", 26)
        mw = (W - 2 * MARGIN) / 4
        for i, (v, lab, det, col) in enumerate([
                ("6 to 7x", "faster than your Fortran job", "3 min 12 s to 3 min 38 s against 22 min 30 s for the same two months (later runs, compile cache on). First run: about 5.4 min, 4.2x.", GREEN),
                ("100%", "of what your run uses is covered", "Coldstart, NLDAS-2 GRIB forcing, Noah-MP 5.0 physics, hourly history: ported and tested.", GREEN),
                ("bit-identical", "weather input", "Temperature, humidity, pressure, shortwave and longwave: every value, every file. Wind within 2e-6 m/s.", GREEN),
                ("14 s", "for the model itself", "Of about 200 s: the rest is reading forcing and writing files. The model step is 7%.", BLUE)]):
            _metric(p, MARGIN + i * mw, y + 4, mw - 8, 92, v, lab, det, col)
        cy = y + 108
        _cards(p, MARGIN, cy, CW, 214, "WHY IT IS EASY TO TRY", [
            "Same inputs: your lis.config, parameter file, NoahmpTable.TBL and forcing. No new format, no compile step.",
            "One command checks your lis.config before you run it: what cannot run, what is ignored.",
            "A 5-day example with Fortran output passes in 2 minutes and tells you the install works.",
            "A manual with hints for Noah-MP 5.0 and LIS, written for someone who has not used an AI agent.",
        ], GREEN, 10.2, 7)
        _cards(p, MARGIN + CW + GAP, cy, CW, 214, "WHAT TO KNOW", [
            "Typical tiles agree at float32 rounding level; rare worst tiles are larger (up to 6.6 mm snow, 9.6 K soil temperature) in the northern snow zone.",
            "A research prototype: nobody who knows LIS or Noah-MP has reviewed the physics.",
            "Covers Noah-MP 5.0 only, on one GPU. Not the rest of LIS.",
            "Start with README.md (slide 13).",
        ], AMBER, 10.2, 7)
        footer(p, n, SRC)
        return p

    def s2(n):
        p, y = _page("Your experiment, side by side", "30 Nov 2008 12:00. Left: Fortran LIS. Middle: JAX. Right: the difference (JAX minus Fortran), almost blank.", 24)
        p.rect(MARGIN, y + 2, W - 2 * MARGIN, 392, "#FFFFFF", 6)
        p.image(MARGIN + 6, y + 6, W - 2 * MARGIN - 12, 384, os.path.join(FIG, "rcase_snapshot.png"))
        footer(p, n, "docs/figures/rcase_snapshot.png (tools/compare/plot_diff.py); " + SRC)
        return p

    def s3(n):
        p, y = _page("Where they differ: rare, and in the northern snow zone", "Largest difference per tile over the two months, the difference over time, and how many values are within a given difference.", 24)
        h = 396; w = h * 1.5625
        p.rect(MARGIN, y + 2, w + 8, h + 4, "#FFFFFF", 6)
        p.image(MARGIN + 4, y + 4, w, h, os.path.join(FIG, "rcase_overview.png"))
        x = MARGIN + w + 24; cw = W - MARGIN - x
        _cards(p, x, y + 2, cw, h + 4, "HOW TO READ IT", [
            "Typical tile (p99): snow water equivalent 0.0017 mm, soil temperature 0.0061 K, latent heat 0.015 W/m2.",
            "Worst tiles: 6.6 mm, 9.6 K, flux differences of hundreds of W/m2 at single tile-hours.",
            "They are rare: 488 of 111.5 million latent-heat values exceed 50 W/m2.",
            "They cluster where snow comes and goes: a threshold in the physics, present in the Fortran too.",
        ], AMBER, 9.2, 5)
        footer(p, n, "docs/figures/rcase_overview.png; docs/reports/RESULTS.md")
        return p

    def s4(n):
        p, y = _page("Speed: the model is 14 seconds; the files are the rest", "Whole job step, your experiment, one A100 (JAX, three runs of each kind) and 60 MPI ranks (Fortran, one run). Bars: the last run of each kind.", 24)
        bx, bw = MARGIN + 190, 480.0; sc = bw / 1350.0
        rows = [("Fortran LIS, 60 ranks", [(1350, RULE, "")], "22 min 30 s"),
                ("JAX, first run", [(16, BLUE, ""), (121, ORANGE, ""), (14, GREEN, ""), (121, AMBER, ""), (37, MUTED, "")], "5 min 19-27 s   4.2x"),
                ("JAX, later runs (cache)", [(4, BLUE, ""), (15, ORANGE, ""), (14, GREEN, ""), (104, AMBER, ""), (46, MUTED, "")], "3 min 12-38 s   6 to 7x")]
        yy = y + 14
        for lab, parts, txt in rows:
            p.text(MARGIN, yy + 6, 180, lab, 11, INK2, True, maxh=16)
            xx = bx
            for v, col, _ in parts:
                p.rect(xx, yy, v * sc - 1, 30, col, 3); xx += v * sc
            p.text(xx + 10, yy + 8, 170, txt, 11, INK, True, maxh=16)
            yy += 50
        lx = bx
        for lab, col in (("setup", BLUE), ("compile", ORANGE), ("model", GREEN), ("read forcing", AMBER), ("write history", MUTED)):
            p.rect(lx, yy + 2, 12, 12, col, 2); p.text(lx + 18, yy, 120, lab, 9.5, INK2); lx += 128
        cy = yy + 30
        _cards(p, MARGIN, cy, CW, 190, "WHAT THIS SAYS", [
            "The model step is 14 s for two months, 7% of a later run. The Fortran run's compute share was not separated, so we claim no model-only ratio.",
            "Compile (121 s) is paid once per run; a cache removes most of it from later runs.",
            "Reading and writing 1,464 files is disk time, not arithmetic.",
        ], GREEN, 9.8, 6)
        _cards(p, MARGIN + CW + GAP, cy, CW, 190, "WHAT DID NOT HELP, AND CAVEATS", [
            "Converting the forcing to netCDF: 218 s, no gain. More reader processes: little.",
            "Remaining lever: less output (a longer output interval) or node-local scratch. Not measured.",
            "Your Fortran time is the job start to your last 30 Nov history file (22 min 30 s); your job went on to 2010 until its 3 h limit. Not a timed benchmark.",
            "Two years, if time scales linearly: about 40 min against 4.5 h (an estimate).",
        ], AMBER, 9.8, 6)
        footer(p, n, "docs/reports/RESULTS.md, section 1")
        return p

    def s5(n):
        p, y = _page("Agreement with your Fortran: numbers", "1,464 hourly files, 111.5 million tile-hours per variable; difference = |JAX - Fortran|. p99: 99% of tile-hours differ by less. max: the single largest difference, at one tile and hour. identical %: tile-hours with no difference at all.", 24)
        rows = [["Variable", "p99", "max", "identical %"],
                ["Snow water equivalent (mm)", "1.7e-3", "6.6", "82.1"],
                ["Soil temperature (K, all layers)", "6.1e-3", "9.6", "27.5"],
                ["Soil moisture (m3/m3, all layers)", "3.9e-5", "4.2e-2", "1.5"],
                ["Latent heat flux (W/m2)", "1.5e-2", "487", "0.16"],
                ["Sensible heat flux (W/m2)", "0.13", "438", "0.27"],
                ["Ground heat flux (W/m2)", "0.16", "295", "0.39"],
                ["Net shortwave (W/m2)", "3.1e-3", "251", "61.4"],
                ["Temperature, humidity, pressure, radiation (input)", "0", "0", "100"],
                ["Wind speed (input)", "9.7e-7", "1.9e-6", "83.3"]]
        p.table(MARGIN, y + 4, [380, 130, 130, 130], rows, 10, maxh=290)
        _cards(p, MARGIN, y + 306, W - 2 * MARGIN, 96, "NOT BIT-FOR-BIT, AND WHY", [
            "Both run in float32 and Noah-MP has thresholds (snow layers appear, soil freezes), so a rounding difference grows only in tiles near a threshold. Replayed from the Fortran state the same tiles agree to 0.002 W/m2; a 3e-5 K input nudge gives the same drift in the Fortran itself.",
        ], BLUE, 9.8, 5)
        footer(p, n, "docs/reports/RESULTS.md; docs/USER_MANUAL.md section 7")
        return p

    def s6(n):
        p, y = _page("What of Noah-MP 5.0 is ported, and tested",
                     "Noah-MP 5.0 as the Land Information System (LIS 7.8) runs it: the LIS driver plus the NCAR physics, 262 source files, counted against the originating repositories.", 22)
        mw = (W - 2 * MARGIN) / 4
        for i, (v, lab, det, col) in enumerate([
                ("121 / 262", "files ported and tested", "46.2%. Tested = compared with real Fortran output. Includes restart and routing, with caveats.", GREEN),
                ("9 / 262", "files ported, not tested", "3.4%. Not compared with the Fortran: the soil-moisture assimilation (LIS can run it for Noah-MP 5.0, but we have no observation data or Fortran reference run). Every physics option has a replay test (see slide 7).", AMBER),
                ("70 / 262", "files not ported", "26.7%. Other data assimilation, parameter estimation, coupling, groundwater (MMF) option.", ORANGE),
                ("62 / 262", "files need no counterpart", "23.7%. Fortran data types, initialisation, diagnostics, glue code.", BLUE)]):
            _metric(p, MARGIN + i * mw, y + 4, mw - 8, 92, v, lab, det, col)
        cy = y + 108
        _cards(p, MARGIN, cy, CW, 180, "WHAT THAT MEANS", [
            "Of the 200 files that have a function to port: 60.5% ported and tested, 4.5% ported not tested, 35% not ported.",
            "Everything your run uses is in the first group; every not-ported item lies outside it.",
            "The module-to-function map, both directions: docs/PORT_INVENTORY.md.",
        ], GREEN, 10, 6)
        _cards(p, MARGIN + CW + GAP, cy, CW, 180, "WHAT 'NOT TESTED' MEANS", [
            "Not known to be wrong: no Fortran reference run exercised it. Closing one takes one Fortran run with that option plus a replay test.",
            "Exception: 5.0 soil-moisture assimilation has no Fortran reference at all (LIS 7.8 does not register it).",
            "The mapping is by role and name, not a line-by-line trace.",
        ], AMBER, 10, 6)
        footer(p, n, "docs/PORT_INVENTORY.md; NASA-LIS/LISF 95ae9791a; NCAR/noahmp release-v5.0-LIS 0cd3385")
        return p

    def s6b(n):
        p, y = _page("Porting status: what changed since main",
                     "Noah-MP 5.0, files and physics modules excluding D (code with nothing to port). main = v0.3.2 line; now = branch scope-a-irrigation.", 24)
        p.image(MARGIN, y + 2, W - 2 * MARGIN, 186, os.path.join(FIG, "port_status_pies.png"))
        rows = [["", "main", "now", "change"],
                ["Files (200): T / P / N", "99 / 31 / 70", "121 / 9 / 70", "T +22, P -22 (restart, routing: caveats)"],
                ["Physics modules (111): T / P / N", "92 / 15 / 4", "107 / 0 / 4", "T +15, P -15 (all option modules compared)"],
                ["Lines (30,805): T / P / N", "52.5% / 17.0% / 30.5%", "65.4% / 4.1% / 30.5%", "T +12.9 points"]]
        p.table(MARGIN, y + 192, [250, 190, 190, 254], rows, 10, maxh=100)
        lw = (W - 2 * MARGIN - 2 * 10) / 3
        for i, (k, col, t, d) in enumerate([
                ("T", GREEN, "ported and tested", "replayed against the real Fortran; agrees at float32 (p99)"),
                ("P", AMBER, "ported, not tested", "the code exists and is accepted, but no test compares it with the Fortran"),
                ("N", ORANGE, "not ported", "no JAX code; the driver rejects or ignores it")]):
            lx = MARGIN + i * (lw + 10)
            p.rect(lx, y + 284, lw, 46, CARD2, 8)
            p.rect(lx + 8, y + 292, 30, 30, col, 6)
            p.text(lx + 18, y + 297, 20, k, 15, "#0F172A", True, maxh=20)
            p.text(lx + 46, y + 288, lw - 54, t, 10.5, INK, True, maxh=14)
            p.text(lx + 46, y + 303, lw - 54, d, 8.2, MUTED, maxh=26)
        _cards(p, MARGIN, y + 332, W - 2 * MARGIN, 80, "Files versus physics modules: two different counts", [
            "FILES (200): every Fortran file with something to port, in the LIS driver directory (restart, soil-moisture DA, routing, parameter estimation, WRF coupling) and in the NCAR physics; 62 files with no counterpart (D) are left out.",
            "PHYSICS MODULES (111): only the NCAR process modules (energy, water, snow, runoff, irrigation), the part you switch with options in lis.config. It is a subset of the files. The 4 N are the groundwater MMF option.",
        ], BLUE, 8.6, 3)
        footer(p, n, "docs/PORT_INVENTORY.md (main and branch); docs/reports/DISCRIMINATION_REPLAY_20261216.md")
        return p

    def s7(n):
        p, y = _page("What you can change", "Edit text files and rerun; nothing to compile. green = used, amber = limits or untested, red = ignored or rejected. lisf-noahmp-jax-check-config tells you which apply.", 24)
        G, A, R_ = ("OK", GREEN), ("LIMIT", AMBER), ("NO", ORANGE)
        rows = [["Setting", "", "Limits and why"],
                ["Period, start mode, restart", G, "Any period the forcing covers; restart is written at the end of a run only"],
                ["Forcing source and directory", A, "NLDAS-2 (GRIB or netCDF) and MERRA-2; NLDAS-2 only on its 0.125 degree grid"],
                ["Domain, landcover, soil (LDT file)", A, "Any part of the NLDAS-2 grid; a new domain needs LDT, which is not in this package"],
                ["Model and soil time step", A, "Equal; 15 and 30 minutes tested"],
                ["Output interval, directory", G, "Whole hours; the interval comes from lis.config"],
                ["Output variables", R_, "One fixed list is always written (manual section 4)"],
                ["Noah-MP 5.0 physics options", A, "Most accepted; tested values listed in the manual; soil configuration 1, urban 0, irrigation off; runoff option 5 not ported"],
                ["Parameter table (NoahmpTable.TBL)", G, "Edit values freely, one at a time; no range checks; keep the layout"],
                ["Soil layers, initial snow", R_, "Four layers only; coldstart with snow is rejected"],
                ["Ensembles, assimilation, routing", A, "Present, not validated against the Fortran for 5.0"]]
        rr = [rows[0]]
        for r in rows[1:]:
            rr.append([r[0], (r[1][0], r[1][1]), r[2]])
        p.table(MARGIN, y + 4, [290, 80, 514], rr, 11.2, maxh=400, pad=8)
        footer(p, n, "docs/USER_MANUAL.md sections 4 and 5")
        return p

    def s8(n):
        p, y = _page("How to run it (Discover)", "Compute nodes cannot reach PyPI: build the environment on a login node, then run with sbatch. Pass your account with sbatch -A.", 24)
        bw, bh, gy = 200, 150, y + 6
        xs = [MARGIN + i * (bw + 28) for i in range(4)]
        steps = [("1  BUILD", "login node, 5 min\nmodule load python\nuv sync --locked ...\n(creates .venv)", BLUE),
                 ("2  CHECK", "example_a100.sbatch\n2 min\nlast line:\nRESULT: PASS", GREEN),
                 ("3  RUN YOURS", "check-config first\nexport R_CASE R_REF\nr_case_a100.sbatch\n~18 min (run 4-6)", GREEN),
                 ("4  LOOK", "plot_diff.py\nfigs_overview.png\nfigs_snapshot.png\n2 min", AMBER)]
        for x, (t, b, c) in zip(xs, steps):
            box(p, x, gy, bw, bh, t, b, c, 12, 10)
        for i in range(3):
            arrow(p, xs[i] + bw + 2, gy + bh / 2, xs[i + 1] - 2)
        _cards(p, MARGIN, gy + bh + 18, CW, 150, "IF SOMETHING GOES WRONG", [
            "sbatch: invalid account/partition: your account has no A100 access. Use the CPU script.",
            "RESULT: FAIL on the example: send the output file; it is a finding.",
            "A key has no effect: check-config lists the keys the port ignores.",
        ], ORANGE, 9.8, 5)
        _cards(p, MARGIN + CW + GAP, gy + bh + 18, CW, 150, "FASTER NEXT TIME", [
            "export JAX_COMPILATION_CACHE_DIR=<dir>: later runs skip most of the 2-minute compile.",
            "A longer output interval writes fewer files.",
            "Step 5 of the README: change the configuration, check it, rerun.",
        ], GREEN, 9.8, 5)
        footer(p, n, "README.md")
        return p

    def s9(n):
        p, y = _page("When your experiment needs something that is not ported", "Check first with the inventory and check-config. Then decide how much it matters.", 24)
        bw, bh = 250, 88
        x1, x2, x3 = MARGIN, MARGIN + 320, MARGIN + 640
        gy = y + 10
        box(p, x1, gy, bw, bh, "Only ported and tested features?", "Run it. README step 3.", GREEN, 11, 10)
        box(p, x1, gy + 118, bw, bh + 16, "Uses ported, not-tested features", "An option or path marked not tested.\nRun your case AND the same case in LIS; compare with diff_summary.py.", AMBER, 11, 9.5)
        box(p, x1, gy + 258, bw, bh, "Uses something not ported", "Assimilation, another land model, forcing, MPI.", ORANGE, 11, 10)
        varrow(p, x1 + bw / 2, gy + bh + 4, gy + 118)
        varrow(p, x1 + bw / 2, gy + bh + 120, gy + 258)
        box(p, x2, gy + 258, bw, bh, "Is the GPU speed needed for it?", "No: run it in LIS (Fortran) as before. This package is not in the way.", MUTED, 11, 9.5)
        arrow(p, x1 + bw + 4, gy + 258 + bh / 2, x2 + 2)
        box(p, x3, gy + 258, bw + 4, bh, "Yes: port it", "The protocol below; an agent does the volume work, a person judges the physics.", BLUE, 11, 9.5)
        arrow(p, x2 + bw + 4, gy + 258 + bh / 2, x3 + 2)
        _cards(p, x2, gy, W - MARGIN - x2, 236, "THE PROTOCOL THAT WORKED FOR NOAH-MP 5.0", [
            "1. A Fortran reference run on a small case first (hooks on a build copy, never the upstream source).",
            "2. Translate one module at a time, keeping the Fortran structure.",
            "3. Replay test against recorded Fortran calls; limits fixed before you look; judge by p99.",
            "4. Closed-loop on your case, then another season.",
            "5. Break it on purpose: a test that cannot catch a deliberate error does not test that code.",
            "6. A person who knows the physics reads the diff.",
        ], BLUE, 9.3, 5)
        footer(p, n, "docs/USER_MANUAL.md section 8; docs/PORT_ASSURANCE.md")
        return p

    def s10(n):
        p, y = _page("Working with an AI agent: a first-time guide", "An agent reads files, runs commands and edits code in a folder you point it at, and shows you what it does. It can be confidently wrong: back every claim with a test or a file.", 22)
        _cards(p, MARGIN, y + 4, CW, 190, "HOW TO START", [
            "Run it where the code and data live (a Discover login node, or a session that can reach it), inside the repository so it finds AGENTS.md (the rules: never edit the upstream Fortran; patches go to a build copy; judge by p99; state the baseline of any speed claim).",
            "Ask it to read and explain first, before changing anything.",
            "Keep tasks small and testable; commit often.",
        ], BLUE, 9.6, 5)
        _cards(p, MARGIN + CW + GAP, y + 4, CW, 190, "HOW TO CHECK ITS WORK", [
            "Did the tests run, and did you see the output?",
            "Is every number it quotes in a file you can open?",
            "Did it change only the files you expected (git diff)?",
            "Does the physics make sense to you? Ask it to explain in your terms.",
            "Never give it credentials; never accept 'it should work'.",
        ], GREEN, 9.6, 5)
        _cards(p, MARGIN, y + 206, W - 2 * MARGIN, 168, "SAMPLE INSTRUCTIONS (COPY AND ADAPT)", [
            "Understand: 'Read docs/USER_MANUAL.md section 4 and my lis.config. List every setting of mine that is ignored or limited, and say why.'",
            "Check a run: 'Here is the comparison output. Which variables are worst, where are the worst tiles, is it the snow zone? Draw the map with tools/compare/plot_diff.py.'",
            "Port an option: 'Port the Noah-MP 5.0 sprinkler irrigation option to JAX. The Fortran is read-only. Build a hook on the build copy, write a replay test with limits fixed before you look, run the case closed-loop, report p99 and the worst tiles. Stop and ask if no Fortran reference exists.'",
        ], AMBER, 9.2, 4)
        footer(p, n, "docs/USER_MANUAL.md section 9; AGENTS.md")
        return p

    def s11(n):
        p, y = _page("What has not been done", "The code is yours with this handoff. These are the open items that come with it.", 24)
        _cards(p, MARGIN, y + 4, CW, 330, "TESTING AND REVIEW", [
            "No expert review: nobody who knows LIS or Noah-MP has read noahmp50_jax.py against the Fortran (1-2 days for a Noah-MP scientist).",
            "Replay tests have gaps: 4 of 9 deliberate changes to snow and ice code went undetected.",
            "The mapping Fortran to JAX is by role and name; Fortran line coverage is not measured.",
            "Narrow validation: Feb to Jul 2017, one SGP year, your Oct to Nov 2008 case; no summer or other-region reference; thresholds set by us, not approved by the code owners.",
            "Your case: the worst tiles (6.6 mm, 9.6 K, fluxes of hundreds of W/m2) are not examined.",
        ], AMBER, 9.8, 6)
        _cards(p, MARGIN + CW + GAP, y + 4, CW, 330, "NOT PORTED, NOT VALIDATED, NOT DECIDED", [
            "Rejected by the driver: irrigation, soil configurations other than 1, urban physics, runoff option 5.",
            "Not validated for 5.0: assimilation (no Fortran reference), ensembles. Restart and routing: one small case each, with caveats.",
            "Not here: parallel runs, the rest of LIS.",
            "Open fault in our own GNU Fortran build at 32 or more ranks; it affects only the 40-core speed figure.",
            "Not decided: a named maintainer, who accepts the thresholds, how long it is supported (docs/handoff.md).",
        ], ORANGE, 9.8, 6)
        footer(p, n, "docs/handoff.md; docs/PORT_INVENTORY.md; tests/README.md")
        return p

    def s12(n):
        p, y = _page("Start here", "One place to start, and where everything else is.", 28)
        banner(p, MARGIN, y + 4, W - 2 * MARGIN, 44, "Open README.md. Follow 'Run it (Discover)': build, check, run your experiment, look. About one hour.", GREEN, 13)
        rows = [["You want", "Read"],
                ["to run it, in order", "README.md, 'Run it (Discover)'"],
                ["what each setting does, what you can change, what to expect, how to work with an agent", "docs/USER_MANUAL.md"],
                ["what is ported, file by file, and the map between our code and the Fortran", "docs/PORT_INVENTORY.md"],
                ["the numbers and the evidence", "docs/reports/RESULTS.md"],
                ["the gates, thresholds and open items", "docs/PORT_ASSURANCE.md"],
                ["what is not decided (maintainer, acceptance, support)", "docs/handoff.md"],
                ["how the tests work and what they miss", "tests/README.md"]]
        p.table(MARGIN, y + 64, [520, 364], rows, 10.5, maxh=250)
        _cards(p, MARGIN, y + 322, W - 2 * MARGIN, 70, "LICENCE", [
            "Apache-2.0, plus the UCAR Noah-MP agreement for the Noah-MP translation: no sale, keep NOTICE with every copy. The GitHub repository stays private; delivery is by tarball.",
        ], BLUE, 9.8, 4)
        footer(p, n, "README.md")
        return p

    return [s1, s2, s3, s4, s5, s6, s6b, s7, s8, s9, s10, s11, s12]


if __name__ == "__main__":
    _save(os.path.join(HERE, "noahmp_jax_handoff.pdf"), "Noah-MP 5.0 on JAX: handoff", slides())
