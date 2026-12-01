#!/usr/bin/env python
"""Expected limits (r) with and without the data-driven QCD, with a ratio panel, one plot per mA.

  python scripts/limits/plot_qcd_comparison.py --ref LIMITS_NOQCD.txt --new LIMITS_QCD.txt --out OUTDIR [--lumi 109.82]

Tables: "mA ma exp(2.5 16 50 84 97.5 %) observed" (the limits_bbDM_*.txt written by collect-limits)."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mplhep as hep

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--ref", required=True, help="limits table without QCD")
ap.add_argument("--new", required=True, help="limits table with the data-driven QCD")
ap.add_argument("--out", required=True)
ap.add_argument("--lumi", type=float, default=None)
ap.add_argument("--tag", default="", help="text added under the m_A label (e.g. the channel)")
ap.add_argument("--ref-label", default="without QCD")
ap.add_argument("--new-label", default="with data-driven QCD")
a = ap.parse_args()

ref, new = np.loadtxt(a.ref), np.loadtxt(a.new)
plt.style.use(hep.style.CMS)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
for mA in sorted({int(m) for m in ref[:, 0]}):
    r, n = ref[ref[:, 0] == mA], new[new[:, 0] == mA]
    common = sorted(set(r[:, 1]) & set(n[:, 1]))  # a point missing from one table (failed fit) is dropped from both
    r, n = r[np.isin(r[:, 1], common)], n[np.isin(n[:, 1], common)]
    ma = r[:, 1]
    if len(ma) == 0: continue
    fig, (ax, rx) = plt.subplots(2, 1, figsize=(10, 10), sharex=True, gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05})
    for tab, col, ls, lab in ((r, "tab:blue", "-", a.ref_label), (n, "tab:red", "--", a.new_label)):
        ax.fill_between(ma, tab[:, 3], tab[:, 5], color=col, alpha=0.15, lw=0)
        ax.plot(ma, tab[:, 4], ls, color=col, lw=2.5, marker="o", ms=6, label=lab)
    ax.set_yscale("log"); ax.set_ylabel("Expected limit on $r = \\sigma/\\sigma_{theory}$")
    ax.axhline(1, color="gray", lw=1, ls=":")
    ax.text(0.04, 0.92, f"$m_A$ = {mA} GeV", transform=ax.transAxes, fontsize=20, fontweight="bold")
    if a.tag: ax.text(0.04, 0.85, a.tag, transform=ax.transAxes, fontsize=18)
    ax.legend(loc="lower right", fontsize=18, frameon=False, title="median, $\\pm1\\sigma$ band", title_fontsize=16)
    hep.cms.label(llabel="Work in progress", data=True, lumi=a.lumi, com=13.6, loc=0, ax=ax)
    rx.plot(ma, n[:, 4] / r[:, 4], "o-", color="k", lw=1.5, ms=5)
    rx.axhline(1, color="gray", lw=1, ls=":")
    rat = n[:, 4] / r[:, 4]; lo, hi = min(rat.min(), 1.0), max(rat.max(), 1.0); pad = max(0.02, 0.15 * (hi - lo))
    rx.set_ylim(lo - pad, hi + pad); rx.set_ylabel("new / ref")
    rx.set_xlabel("$m_a$ [GeV]")
    for fmt in ("png", "pdf"):
        fig.savefig(out / f"limits_qcd_comparison_mA{mA}.{fmt}", dpi=130, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out / f"limits_qcd_comparison_mA{mA}.png")
