"""Four slides on the port audit (what of LISF and Noah-MP 5.0 is ported), 2026-11-30. Numbers are typed in from docs/PORT_INVENTORY.md
(generated counts: tools/inventory/port_inventory.py). Same layout layer as the owner deck. usage: python3 build_port_audit.py"""
import os
import deck_layout as L
from deck_layout import AMBER, BLUE, GREEN, INK, INK2, MUTED, ORANGE, RULE, W, MARGIN, banner, footer
import build_owner_meeting as O

L.FOOTER_DATE = "2026-11-30"
EYE = "PORT AUDIT | 2026-11-30"
HERE = os.path.dirname(os.path.abspath(__file__))
CW, GAP = O.CW, O.GAP
SRC = "docs/PORT_INVENTORY.md; NASA-LIS/LISF 95ae9791a; NCAR/noahmp release-v5.0-LIS 0cd3385"


def stacked(p, x, y, w, label, parts, h=30):
    """One horizontal bar split into (value, color, text) parts; widths proportional to value."""
    p.text(x, y, 118, label, 10, INK2, True, maxh=14)
    tot = float(sum(v for v, _, _ in parts)); xx = x + 124; bw = w - 124
    for v, col, txt in parts:
        sw = bw * v / tot
        p.rect(xx, y - 4, sw - 2, h, col, 4)
        if sw > 46:
            p.text(xx + 6, y + 4, sw - 10, txt, 9.5, INK if col == RULE else "#0F172A", True, maxh=14)
        xx += sw


def slides():
    def s1(n):
        p, y = O._page("Noah-MP 5.0: half of the code that matters is ported and compared with the Fortran",
                       "We counted every file of Noah-MP 5.0 as LIS runs it (LIS driver plus the NCAR physics, 262 files) against the originating repositories.", EYE, 24)
        mw = (W - 2 * MARGIN) / 4
        for i, (v, lab, det, col) in enumerate([
                ("99 / 262", "ported and compared", "37.8% of files; 7 driver files and 92 physics modules checked against the real Fortran", GREEN),
                ("31", "ported, not compared", "11.8%: option branches, restart, soil-moisture DA, routing hand-off", AMBER),
                ("70", "not ported", "26.7%: other assimilation, parameter estimation, coupling, groundwater MMF", ORANGE),
                ("62", "need no counterpart", "23.7%: Fortran data types, initialisation, diagnostics, HRLDAS-only drivers", BLUE)]):
            O._metric(p, MARGIN + i * mw, y + 4, mw - 8, 84, v, lab, det, col)
        cy = y + 98
        O._cards(p, MARGIN, cy, CW, 196, "WHAT WAS AUDITED", [
            "Originating repo NASA-LIS/LISF (LIS, LDT, LVT: 4,683 source files), commit 95ae9791a.",
            "Noah-MP 5.0 physics is a separate NCAR repo, pinned by LISF: NCAR/noahmp release-v5.0-LIS, commit 0cd3385 (167 files).",
            "Every Fortran module mapped to the JAX function that covers it, and back; counted in files and in lines.",
            "The mapping is by role and name, not a line-by-line trace; 'compared' means a replay test or run covers that path.",
        ], BLUE, 10.2, 6)
        O._cards(p, MARGIN + CW + GAP, cy, CW, 196, "EXCLUDING CODE THAT NEEDS NO COUNTERPART", [
            "Of 200 files that have a function to port: 49.5% ported and compared, 15.5% ported not compared, 35.0% not ported.",
            "Of 30,805 lines: 52.5% compared, 17.0% not compared, 30.5% not ported.",
            "Every not-ported item lies outside the LIS developer's experiment: it uses no assimilation, estimation, coupling or groundwater option.",
        ], GREEN, 10.2, 6)
        banner(p, MARGIN, cy + 208, W - 2 * MARGIN, 34, "Against all of LISF the port is under 1% of source files: 2 of 28 land models, 2 of 57 forcings, 1 of 10 run modes, no LDT or LVT.", AMBER, 10.6)
        footer(p, n, SRC)
        return p

    def s2(n):
        p, y = O._page("By file and by line, the picture is the same",
                       "Noah-MP 5.0 as LIS runs it: 262 files, 46,947 lines. T compared with Fortran, P ported not compared, N not ported, D no counterpart needed.", EYE, 24)
        stacked(p, MARGIN, y + 14, W - 2 * MARGIN, "By files (262)", [(99, GREEN, "T 99  37.8%"), (31, AMBER, "P 31"), (70, ORANGE, "N 70  26.7%"), (62, RULE, "D 62")])
        stacked(p, MARGIN, y + 58, W - 2 * MARGIN, "By lines (46,947)", [(16187, GREEN, "T 16,187  34.5%"), (5223, AMBER, "P 5,223"), (9395, ORANGE, "N 9,395  20.0%"), (16142, RULE, "D 16,142")])
        rows = [["Part", "Files", "Lines", "T", "P", "N", "D"],
                ["LIS driver directory (lis/surfacemodels/land/noahmp.5.0)", "95", "18,306", "7", "16", "66", "6"],
                ["NCAR physics modules (src/)", "126", "17,044", "92", "15", "4", "15"],
                ["NCAR LIS glue, HRLDAS drivers, utility", "41", "11,597", "0", "0", "0", "41"],
                ["Total", "262", "46,947", "99", "31", "70", "62"]]
        p.table(MARGIN, y + 108, [380, 70, 90, 60, 60, 60, 60], rows, 10, maxh=150)
        O._cards(p, MARGIN, y + 232, CW, 100, "THE 15 PHYSICS MODULES NOT COMPARED", [
            "Chen97 resistance (2), Jarvis stomata, Koren99 supercooled water, CLASS snow albedo.",
            "TopModel groundwater and 3 runoff options; Green-Ampt and Smith-Parlange infiltration; sprinkler and micro irrigation.",
        ], AMBER, 9.8, 5)
        O._cards(p, MARGIN + CW + GAP, y + 232, CW, 100, "THE 4 PHYSICS MODULES NOT PORTED", [
            "The groundwater / MMF water-table option (surface runoff option 5): GroundWaterMmf, ShallowWaterTableMmf, RunoffSubSurfaceShallowMmf, RunoffSurfaceTopModelMmf.",
        ], ORANGE, 9.8, 5)
        footer(p, n, SRC + "; tools/inventory/port_inventory.py")
        return p

    def s3(n):
        p, y = O._page("The framework is large; the developer's experiment uses one slice of it",
                       "LISF is a framework of many models, forcings and run modes. The developer's case is one configuration. The port covers that configuration end to end.", EYE, 23)
        rows = [["", "LISF (the framework)", "The developer's experiment", "Ported here"],
                ["Land surface models", "28 version directories (Noah, Noah-MP, CLSM, VIC, JULES, CLM2, ...)", "Noah-MP 5.0", "Noah-MP 5.0 (+ 4.0.1 code path): 2 of 28"],
                ["Forcing", "57 sources", "NLDAS-2 (GRIB)", "NLDAS-2, MERRA-2: 2 of 57"],
                ["Run modes", "10", "retrospective, open loop", "1 of 10"],
                ["Assimilation, routing, estimation", "6 DA algorithms, 58 obs readers, 5 routers, 8 estimators", "none", "EnKF soil moisture and HYMAP2 exist; not validated for 5.0"],
                ["Domain and period", "any", "CONUS 0.125 deg, 76,180 tiles, 1 Oct to 30 Nov 2008", "run and compared: 480 files"],
                ["LDT, LVT, MPI", "798 + 451 source files", "LDT output used as given", "not ported (LDT parameter step exists, no claim)"]]
        p.table(MARGIN, y + 6, [150, 270, 230, 234], rows, 9.6, maxh=250)
        banner(p, MARGIN, y + 232, W - 2 * MARGIN, 36, "Everything the developer's run exercises is ported and was compared: LIS retrospective loop, NLDAS-2 GRIB forcing, Noah-MP 5.0 setup, coldstart, physics, history output.", GREEN, 10.2)
        O._cards(p, MARGIN, y + 280, W - 2 * MARGIN, 64, "SO WHAT", [
            "Fair to say: Noah-MP 5.0 offline with NLDAS-2 reproduces LIS for the cases tested. Not fair to say: LIS, or Noah-MP in general, is on JAX.",
        ], BLUE, 10, 4)
        footer(p, n, SRC + "; docs/reports/discover_r_case_60d_20261110.md")
        return p

    def s4(n):
        p, y = O._page("What we found, and what it does not prove",
                       "The audit surfaced limits that the earlier claims did not state. We want the LIS developer to read them first.", EYE, 24)
        O._cards(p, MARGIN, y + 4, CW, 168, "FINDINGS", [
            "The map is many-to-many: one JAX function covers several Fortran modules (tsnosoi 3, albedo 5, sflx_mp 8).",
            "The driver rejects irrigation, soil configuration other than 1, urban physics and runoff option 5, although the irrigation physics passes replay tests.",
            "Assimilation, ensembles, routing and restart exist and were checked once on Noah-MP 4.0.1; for 5.0 there is no test in the repository, and no Fortran reference for 5.0 assimilation exists.",
        ], ORANGE, 10, 6)
        O._cards(p, MARGIN + CW + GAP, y + 4, CW, 168, "WHAT THE COUNTS DO NOT PROVE", [
            "Counts are sizes, not correctness or effort; 'compared' is not measured Fortran coverage.",
            "The JAX source cites only 20 of 126 physics modules by name; the mapping is ours, not traced line by line.",
            "Agreement on the cases tested says nothing about options, seasons and regions not tested.",
        ], AMBER, 10, 6)
        O._cards(p, MARGIN, y + 184, CW, 128, "WHAT WE ADDED BECAUSE OF IT", [
            "docs/PORT_INVENTORY.md: the file-by-file map in both directions, regenerated by one script.",
            "lisf-noahmp-jax-check-config: before a run, lists the settings of your lis.config that cannot run or would be ignored.",
        ], GREEN, 10, 6)
        O._cards(p, MARGIN + CW + GAP, y + 184, CW, 128, "WHAT WOULD CLOSE THE GAPS", [
            "A Noah-MP scientist reads noahmp50_jax.py against the Fortran (ask 1).",
            "Build the Fortran with coverage and run the validated cases: which lines ran, measured.",
            "Compare 5.0 restart, ensembles and routing against the Fortran, or leave them out of the claim.",
        ], BLUE, 10, 6)
        footer(p, n, "docs/PORT_INVENTORY.md; docs/PORT_ASSURANCE.md; tests/README.md")
        return p

    return [s1, s2, s3, s4]


if __name__ == "__main__":
    O._save(os.path.join(HERE, "port_audit_20261130.pdf"), "LISF on JAX: port audit", slides())
