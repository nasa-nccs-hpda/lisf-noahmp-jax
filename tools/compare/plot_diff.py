"""Draw the differences between this port and the Fortran from diff_summary.py output.

    python tools/compare/plot_diff.py SUMMARY.npz OUTPREFIX [--title TEXT]

Writes OUTPREFIX_overview.png (where and how much: per-tile maximum difference over the run, p99 over time, distribution of |difference|)
and OUTPREFIX_snapshot.png (Fortran, port and their difference for one time, if diff_summary.py was given --snap). Needs matplotlib."""
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

NAMES = {"SWE_inst": ("Snow water equivalent", "mm"), "SoilTemp_inst": ("Soil temperature, layer 1", "K"), "Qle_inst": ("Latent heat flux", "W/m2"),
         "Qh_inst": ("Sensible heat flux", "W/m2"), "SoilMoist_inst": ("Soil moisture, layer 1", "m3/m3"), "Qg_inst": ("Ground heat flux", "W/m2")}
BG, FG, MUT = "#FFFFFF", "#0F172A", "#64748B"


def extent(S):
    la, lo = S["lat"], S["lon"]; dy = abs(la[1] - la[0]) / 2; dx = abs(lo[1] - lo[0]) / 2
    return [lo.min() - dx, lo.max() + dx, la.min() - dy, la.max() + dy]


def pct(S, v, q):
    z, n = S[v + "__stats"][0], S[v + "__stats"][1]; H = S[v + "__hist"]; E = S["edges"]; mid = np.sqrt(E[:-1] * E[1:])
    cum = z + H[0] + np.cumsum(H[1: len(E)])
    return 0.0 if q * n <= z else float(mid[min(np.searchsorted(cum, q * n), len(mid) - 1)])


def overview(S, out, title):
    vs = [v for v in ("SWE_inst", "SoilTemp_inst", "Qle_inst") if v + "__tilemax" in S]
    fig = plt.figure(figsize=(15, 9.6), facecolor=BG)
    gs = fig.add_gridspec(2, 3, height_ratios=[1.25, 1], hspace=0.28, wspace=0.22)
    ext = extent(S)
    fig.suptitle(title or "JAX minus Fortran: where the outputs differ", fontsize=16, color=FG, fontweight="bold", x=0.06, ha="left", y=0.985)
    for i, v in enumerate(vs):
        ax = fig.add_subplot(gs[0, i]); m = np.array(S[v + "__tilemax"], float); m[m <= 0] = np.nan
        hi = np.nanmax(m) if np.isfinite(m).any() else 1.0
        im = ax.imshow(m, origin="lower", extent=ext, cmap="magma_r", norm=LogNorm(vmin=max(hi * 1e-5, 1e-12), vmax=hi), aspect="auto")
        nm, un = NAMES.get(v, (v, ""))
        ax.set_title(f"{nm}\nlargest difference per tile over the run", fontsize=11, color=FG, loc="left")
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02); cb.set_label(f"max |diff| ({un}), log", fontsize=9, color=MUT)
        ax.tick_params(labelsize=8, colors=MUT); ax.set_xlabel("longitude", fontsize=8, color=MUT); ax.set_ylabel("latitude", fontsize=8, color=MUT)
    t = np.array([np.datetime64(f"{s[:4]}-{s[4:6]}-{s[6:8]}T{s[8:10]}:{s[10:12]}") for s in S["times"]])
    cols = {"SWE_inst": "#2563EB", "SoilTemp_inst": "#16A34A", "Qle_inst": "#EA580C"}
    ax = fig.add_subplot(gs[1, 0:2])
    for v in vs:
        nm, un = NAMES.get(v, (v, ""))
        p, mx = np.array(S[v + "__p99ts"], float), np.array(S[v + "__maxts"], float)
        ax.plot(t, np.where(p > 0, p, np.nan), color=cols[v], lw=1.6, label=f"{nm} ({un}): p99")
        ax.plot(t, np.where(mx > 0, mx, np.nan), color=cols[v], lw=0.8, ls=":", label=f"{nm}: worst tile")
    ax.set_yscale("log"); ax.set_title("Difference over time: typical tile (p99, solid) and worst tile (dotted)", fontsize=11, color=FG, loc="left")
    ax.grid(alpha=0.25); ax.tick_params(labelsize=8, colors=MUT); ax.legend(fontsize=7.5, ncol=3, loc="upper left", frameon=False)
    ax.set_ylabel("|JAX - Fortran|, variable's own units", fontsize=8, color=MUT)
    ax = fig.add_subplot(gs[1, 2]); E = S["edges"]; mid = np.sqrt(E[:-1] * E[1:])
    for v in vs:
        H = S[v + "__hist"][1: len(E)].astype(float); n = S[v + "__stats"][1]; zero = S[v + "__stats"][0] / n * 100
        ax.step(mid, 100 * np.cumsum(H) / n + zero, color=cols[v], lw=1.6, where="mid", label=f"{NAMES[v][0]}: {zero:.0f}% identical")
    ax.set_xscale("log"); ax.set_ylim(0, 100.5); ax.set_xlim(1e-9, None); ax.grid(alpha=0.25)
    ax.set_title("Share of values within a difference", fontsize=11, color=FG, loc="left"); ax.set_xlabel("|JAX - Fortran|", fontsize=8, color=MUT); ax.set_ylabel("% of all tile-values", fontsize=8, color=MUT)
    ax.tick_params(labelsize=8, colors=MUT); ax.legend(fontsize=7.5, loc="lower right", frameon=False)
    fig.savefig(out, dpi=140, facecolor=BG, bbox_inches="tight"); plt.close(fig)


def snapshot(S, out, title):
    vs = [v for v in ("SWE_inst", "SoilTemp_inst") if v + "__ref" in S]
    if not vs:
        return False
    fig, axs = plt.subplots(len(vs), 3, figsize=(15, 4.6 * len(vs)), facecolor=BG, squeeze=False); ext = extent(S)
    fig.suptitle(title or "Fortran, JAX and their difference at one time", fontsize=15, color=FG, fontweight="bold", x=0.06, ha="left", y=1.0)
    for r, v in enumerate(vs):
        x, y = np.array(S[v + "__ref"], float), np.array(S[v + "__new"], float)
        x[x < -999] = np.nan; y[y < -999] = np.nan; d = y - x; nm, un = NAMES[v]
        lo, hi = np.nanpercentile(x, 1), np.nanpercentile(x, 99.5)
        for c, (a, lab) in enumerate(((x, "Fortran LIS"), (y, "JAX"))):
            im = axs[r, c].imshow(a, origin="lower", extent=ext, cmap="viridis", vmin=lo, vmax=hi, aspect="auto")
            axs[r, c].set_title(f"{nm}: {lab}", fontsize=11, color=FG, loc="left"); cb = fig.colorbar(im, ax=axs[r, c], fraction=0.046, pad=0.02); cb.set_label(un, fontsize=9, color=MUT)
        lim = max(np.nanmax(np.abs(d)), 1e-12)
        im = axs[r, 2].imshow(d, origin="lower", extent=ext, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
        axs[r, 2].set_title(f"JAX minus Fortran (largest {lim:.2g} {un}; typical tile 0)" if np.nanpercentile(np.abs(d), 99) == 0 else f"JAX minus Fortran (largest {lim:.2g} {un})", fontsize=11, color=FG, loc="left")
        cb = fig.colorbar(im, ax=axs[r, 2], fraction=0.046, pad=0.02); cb.set_label(un, fontsize=9, color=MUT)
        for c in range(3):
            axs[r, c].tick_params(labelsize=8, colors=MUT)
    fig.tight_layout(); fig.savefig(out, dpi=140, facecolor=BG, bbox_inches="tight"); plt.close(fig); return True


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("summary"); ap.add_argument("prefix"); ap.add_argument("--title", default=None); ap.add_argument("--snap-title", default=None)
    a = ap.parse_args(argv); S = dict(np.load(a.summary, allow_pickle=False))
    overview(S, a.prefix + "_overview.png", a.title); print("wrote", a.prefix + "_overview.png")
    if snapshot(S, a.prefix + "_snapshot.png", a.snap_title):
        print("wrote", a.prefix + "_snapshot.png")


if __name__ == "__main__":
    main()
