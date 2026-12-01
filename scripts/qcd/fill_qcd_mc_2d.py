#!/usr/bin/env python
"""Fill the QCD MC (DeltaPhi x variable) 2D histograms of every region of the data-driven estimate over the full DeltaPhi range and
save them (npz): the input of the closure test (scripts/qcd/closure.py).

usage: python scripts/qcd/fill_qcd_mc_2d.py --input <eventsel_merged> --config <year.yaml> --regions-config <regions.yaml>
           --xsection-json <json> --output <qcd_mc_2d.npz> [--qcd-config configs/qcd.yaml] [--group QCD]
"""
import argparse
import json
from pathlib import Path

import numpy as np

from darkbottomline import qcd_estimation as qe
from darkbottomline.cli import load_config
from darkbottomline.plotting import PlotManager

ap = argparse.ArgumentParser()
ap.add_argument("--input", required=True)
ap.add_argument("--config", required=True)
ap.add_argument("--regions-config", required=True)
ap.add_argument("--xsection-json", required=True)
ap.add_argument("--output", required=True)
ap.add_argument("--qcd-config", default="configs/qcd.yaml")
ap.add_argument("--plot-config", default=str(Path(__file__).resolve().parents[2] / "configs" / "plotting.yaml"))
ap.add_argument("--group", default="QCD")
a = ap.parse_args()
year_cfg = load_config(a.config)
lumi = float(year_cfg.get("lumi", year_cfg.get("luminosity", 1.0)))
qcd_cfg = load_config(a.qcd_config)["qcd"]
regions_cfg = load_config(a.regions_config)["regions"]
with open(a.xsection_json) as f:
    xs = PlotManager._normalize_cross_sections(json.load(f))
pm = PlotManager(config=load_config(a.plot_config))
res = qe.fill_mc_group_2d(a.input, pm, regions_cfg, qcd_cfg, xs, lumi, a.group)
arr = {}
for r, d in res.items():
    arr[f"{r}|h"], arr[f"{r}|h2"] = d["h"], d["h2"]
    arr[f"{r}|dphi_edges"], arr[f"{r}|var_edges"], arr[f"{r}|variable"] = d["dphi_edges"], d["var_edges"], np.array(d["variable"])
np.savez_compressed(a.output, **arr)
print("wrote", a.output, {r: round(float(d["h"].sum()), 1) for r, d in res.items()})
