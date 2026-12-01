#!/usr/bin/env python
"""Closure test of the data-driven QCD estimate on the QCD MC: the QCD MC alone plays the role of the data (no MC subtraction),
only its QCD CR (DeltaPhi < cut) is given to each method, and the estimate is compared with the QCD MC itself above the cut
(the truth). Per region the yields are summed over the variable bins; per variable bin they are listed too.

usage: python scripts/qcd/closure.py --mc2d <qcd_mc_2d.npz> [--qcd-config configs/qcd.yaml] [--out closure.md] [--per-bin]
The npz comes from scripts/qcd/fill_qcd_mc_2d.py.
"""
import argparse
import copy
import sys
import warnings

import numpy as np

from darkbottomline import qcd_estimation as qe
from darkbottomline.cli import load_config

warnings.filterwarnings("ignore")


def variants(base):
    fit = base["fit"]
    big = {"p0_max": 1.0e7, "p2_max": 1.0e7}
    def spec(hi, p2, label):
        c = copy.deepcopy(base); c["method"] = "spectrum"
        c["fit"] = {**fit, **big, "p2_max": p2, "ranges": [[None, hi]], "function": "exp_const" if p2 else "exp"}
        return label, c
    out = []
    c = copy.deepcopy(base); c["method"] = "tail"; out.append(("tail (Run2: tail fit, plain sum)", c))
    c = copy.deepcopy(base); c["method"] = "tail_at_cut"; out.append(("tail_at_cut (tail fit, value at cut)", c))
    c = copy.deepcopy(base); c["method"] = "spectrum"; out.append(("spectrum, Run2 ranges / limits", c))
    out += [spec(0.5, 1e7, "spectrum exp+const, fit 0-0.5"), spec(0.4, 1e7, "spectrum exp+const, fit 0-0.4"),
            spec(0.3, 1e7, "spectrum exp+const, fit 0-0.3"), spec(0.5, 0.0, "spectrum exp, fit 0-0.5"),
            spec(0.4, 0.0, "spectrum exp, fit 0-0.4"), spec(0.3, 0.0, "spectrum exp, fit 0-0.3")]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mc2d", required=True, nargs="+")
    ap.add_argument("--qcd-config", default="configs/qcd.yaml")
    ap.add_argument("--out", default=None)
    ap.add_argument("--per-bin", action="store_true")
    a = ap.parse_args()
    qcd_cfg = load_config(a.qcd_config)["qcd"]
    qcd_cfg["zero_fraction"] = 0.0
    lines = []
    for path in a.mc2d:
        z = np.load(path, allow_pickle=True)
        names = sorted({k.split("|")[0] for k in z.files})
        lines += [f"## {path}", "", "| region | QCD MC in CR | truth (MC, dphi>0.5) | " + " | ".join(v[0] for v in variants(qcd_cfg)) + " |",
                  "|---|---|---|" + "---|" * len(variants(qcd_cfg))]
        for r in names:
            h, h2, e = z[f"{r}|h"], z[f"{r}|h2"], z[f"{r}|dphi_edges"]
            cr = (e[1:] <= qcd_cfg["dphi_cut"] + 1e-9)[:, None]
            data = np.where(cr, h, 0.0)
            truth = h[~cr[:, 0], :]
            zero = np.zeros_like(h)
            row = [r, f"{data.sum():.0f}", f"{truth.sum():.1f}"]
            perbin = []
            for label, cfg in variants(qcd_cfg):
                try:
                    res = qe.estimate_region_from_2d(data, np.where(cr, h2, 0.0), zero, zero, e, cfg)
                    est = res["values"]
                except Exception as exc:   # pragma: no cover
                    est = np.full(h.shape[1], np.nan)
                row.append(f"{est.sum():.1f} ({est.sum() / truth.sum():.2f}x)" if truth.sum() > 0 else f"{est.sum():.1f}")
                perbin.append((label, est))
            lines.append("| " + " | ".join(row) + " |")
            if a.per_bin:
                tb = truth.sum(0)
                lines.append("|  per-bin truth: " + ", ".join(f"{x:.1f}" for x in tb) + " | | | " + " | ".join(
                    ", ".join(f"{x:.1f}" for x in est) for _, est in perbin) + " |")
        lines.append("")
    text = "\n".join(lines)
    print(text)
    if a.out:
        open(a.out, "w").write(text + "\n")


if __name__ == "__main__":
    sys.exit(main())
