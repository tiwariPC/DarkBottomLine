#!/usr/bin/env python
"""Expected limits of the 1b and 2b categories and of their combination, one plot per year (and mA, r and sigma).

  python scripts/limits/plot_limits_categories.py --limits-dir B/combine/limits --out B/plots_categories --years 2024 2025 2026

Reads limits_bbDM_<year>.txt (1b+2b combination, written by `run-all --stages limit`) and limits_bbDM_<year>_1b.txt /
limits_bbDM_<year>_2b.txt (scripts/production/run_category_limits.py). The Brazil bands are those of the combination, the 1b and 2b
medians are lines on top of it, and the lower panel shows the 1b and 2b medians relative to the combination."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import limit_plot_lib as mp
import plot_limits as pl
import matplotlib.pyplot as plt
import mplhep as hep

CAT_STYLE = {"1b": ("tab:blue", "o", "1b"), "2b": ("tab:red", "s", "2b")}


def plot_categories(a, year, mA, to_sigma):
    comb = pl.read(a.limits_dir, year, to_sigma)
    cats = {c: pl.read(a.limits_dir, f"{year}_{c}", to_sigma) for c in ("1b", "2b")}
    xs = sorted(x for (m, x) in comb if m == mA)
    fig, (ax, rx) = plt.subplots(2, 1, figsize=(8, 10.5), sharex=True, gridspec_kw={"height_ratios": [3, 1.1], "hspace": 0.05})
    mp.bands(ax, comb, mA, xs, lw=None, suffix=" (1b+2b)", med="1b + 2b, median expected")
    for c, d in cats.items():
        col, mk, lab = CAT_STYLE[c]
        x = [v for v in xs if (mA, v) in d]
        ax.plot(x, [d[(mA, v)][0.5] for v in x], mk + "-", color=col, ms=5, lw=1.6, label=f"{lab}, median expected")
        rx.plot(x, [d[(mA, v)][0.5] / comb[(mA, v)][0.5] for v in x], mk + "-", color=col, ms=5, lw=1.6)
    mp.theory(ax, xs, mA, to_sigma)
    ax.set_xlim(50 if mA == 600 else 10, max(xs))
    if mA == 600:
        ax.set_xticks([50, 100, 200, 300, 400, 500])
    ax.set_yscale("log"); mp.ylabel(ax, to_sigma); mp.headroom(ax, 600.0 if to_sigma else 60.0)
    mp.model_box(ax, mA)
    hep.cms.label("Work in Progress", data=True, lumi=round(pl.LUMI[year], 1), com=13.6, ax=ax, fontsize=20)
    ax.text(0.97, 0.58, str(year), transform=ax.transAxes, ha="right", fontsize=16)
    ax.tick_params(axis="y", labelsize=24); rx.tick_params(axis="x", labelsize=20); rx.tick_params(axis="y", labelsize=20)
    ax.legend(loc="upper left", bbox_to_anchor=(0.36, 0.985), frameon=False, labelspacing=0.35, fontsize=13, ncol=1, handlelength=1.6)
    rx.axhline(1, color="gray", lw=1.2, ls="--"); rx.set_ylabel("ratio to 1b+2b", fontsize=20)
    rx.set_xlabel(r"$\mathit{m}_{\mathsf{a}}$ (GeV)", usetex=True)
    rmax = max((d[(mA, v)][0.5] / comb[(mA, v)][0.5] for d in cats.values() for v in xs if (mA, v) in d), default=3.0)
    rtop = 4.0 if rmax <= 3.6 else rmax * 1.2
    ticks = [1, 2, 3] if rtop <= 4.0 else [1, 2, 5, 10, 20]
    rx.set_yscale("log"); rx.set_ylim(0.9, rtop); rx.set_yticks([t for t in ticks if t < rtop]); rx.set_yticklabels([str(t) for t in ticks if t < rtop])
    rx.yaxis.set_minor_formatter(plt.NullFormatter())
    pl.save(fig, a.out, f"limits_{year}_categories_{'xsec' if to_sigma else 'r'}", mA)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limits-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--years", nargs="+", default=["2024", "2025", "2026"])
    ap.add_argument("--mA", type=int, nargs="+", default=[600, 1500])
    a = ap.parse_args()
    for year in a.years:
        for mA in a.mA:
            for to_sigma in (False, True):
                plot_categories(a, year, mA, to_sigma)


if __name__ == "__main__":
    main()
