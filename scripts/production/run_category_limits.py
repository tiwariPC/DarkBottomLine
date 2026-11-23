#!/usr/bin/env python
"""Per-category (1b, 2b) expected limits of each era, from the region-merged cards of a `run-all` production.

  python scripts/production/run_category_limits.py --combine-config CONFIG [--years 2024 2025 2026] [--jobs 8]

`run-all --stages merge-emu normalize-pdf datacard merge-region` must have run first. For every year and category the
card of <base>/<year>/region_merged/<category>/<mass point> (the category's SR and its CRs, i.e. the 1b-only or 2b-only
fit) gets a workspace and an AsymptoticLimits run, and the table is written as <base>/limits/limits_bbDM_<year>_<category>.txt
(same format as limits_bbDM_<year>.txt of the 1b+2b combination, which `run-all --stages limit` writes)."""
import argparse
import logging
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
from darkbottomline.combine_inputs import load_signal_grid           # noqa: E402
from darkbottomline.combine_tools import CombineDatacardWriter, CombineRunner   # noqa: E402


def _one_point(args):
    config_path, card_dir, mass_point = args
    cfg = yaml.safe_load(open(config_path))
    writer, runner = CombineDatacardWriter(cfg), CombineRunner(cfg)
    try:
        datacard = writer._find_one_datacard(Path(card_dir))
        workspace = writer.create_workspace(str(datacard), str(card_dir))
        runner.run_asymptotic_limits(workspace, str(card_dir), blind=cfg["blind"]["SR"])
        return mass_point, None
    except Exception as exc:                      # one point without a result must not stop the others
        return mass_point, f"{type(exc).__name__}: {exc}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--combine-config", required=True)
    ap.add_argument("--years", nargs="+", default=None, help="default: the active eras of the config")
    ap.add_argument("--categories", nargs="+", default=None, help="default: the categories of the config")
    ap.add_argument("--jobs", type=int, default=8)
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cfg = yaml.safe_load(open(a.combine_config))
    base = Path(cfg["output"]["base_dir"])
    years = a.years or [str(e["year"]) for e in cfg["eras"] if e.get("active", False)]
    categories = a.categories or list(cfg["categories"])
    grid = load_signal_grid(cfg["signal_grid"]["xsection_json"], cfg["signal_grid"]["model_key"], cfg["signal_grid"].get("points"))
    points = list(grid)
    runner = CombineRunner(cfg)
    for year in years:
        for cat in categories:
            card_base = base / year / "region_merged" / cat
            tasks = [(a.combine_config, str(card_base / mp), mp) for mp in points if (card_base / mp).is_dir()]
            logging.info("%s %s: %d/%d mass points have a card", year, cat, len(tasks), len(points))
            with ProcessPoolExecutor(max_workers=a.jobs) as pool:
                failed = [(mp, err) for mp, err in pool.map(_one_point, tasks) if err]
            for mp, err in failed:
                logging.error("no limit for %s %s %s: %s", year, cat, mp, err)
            txt = runner.collect_limits(str(card_base), points, str(base / "limits"), f"limits_bbDM_{year}_{cat}")
            logging.info("wrote %s", txt)


if __name__ == "__main__":
    main()
