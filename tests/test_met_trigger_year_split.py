"""MET trigger efficiency: --one-mc-for-all uses the full analysis' (run, luminosityBlock, event) year split."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

uproot = pytest.importorskip("uproot")
pytest.importorskip("mplhep")

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("met_trigger_efficiency",
                                              ROOT / "scripts" / "met_trigger" / "met_trigger_efficiency.py")
mte = importlib.util.module_from_spec(spec)
sys.modules["met_trigger_efficiency"] = mte
spec.loader.exec_module(mte)

from darkbottomline.mc_year_split import assign_year_bucket  # noqa: E402

LUMI = {"2024": 109.82, "2025": 110.628, "2026": 25.794}


def _cfg(year):
    return {"year": int(year), "one_mc_for_all": {"years": list(LUMI), "lumi_by_year": dict(LUMI), "salt": 12345}}


def test_split_config_matches_analysis_block():
    s = mte.mc_year_split_config(_cfg("2025"))
    assert s["year"] == "2025" and s["years"] == ["2024", "2025", "2026"] and s["salt"] == 12345
    assert s["fraction"] == pytest.approx(110.628 / sum(LUMI.values()))


def test_split_config_errors():
    with pytest.raises(ValueError):
        mte.mc_year_split_config({"year": 2024})
    bad = _cfg("2024")
    bad["year"] = 2023
    with pytest.raises(ValueError):
        mte.mc_year_split_config(bad)


def _ids(n=200000, seed=3):
    rng = np.random.default_rng(seed)
    return (np.ones(n, dtype=np.uint64), rng.integers(1, 5000, n).astype(np.uint64),
            rng.permutation(np.arange(1, n + 1)).astype(np.uint64))


def test_keep_mask_is_the_analysis_hash_and_disjoint():
    run, lumi, evt = _ids()
    buckets = assign_year_bucket(run, lumi, evt, list(LUMI), list(LUMI.values()), salt=12345)
    masks = {y: mte.mc_year_keep_mask(run, lumi, evt, mte.mc_year_split_config(_cfg(y))) for y in LUMI}
    for y, m in masks.items():
        assert np.array_equal(m, buckets == y)                       # same events as the analysis keeps
        assert m.mean() == pytest.approx(LUMI[y] / sum(LUMI.values()), abs=0.005)
    total = sum(m.astype(int) for m in masks.values())
    assert np.all(total == 1)                                         # disjoint and complete


def test_sumw_over_the_slice(tmp_path):
    run, lumi, evt = _ids(50000)
    gw = np.where(np.arange(50000) % 7 == 0, -3.5, 2.0)             # signed weights: only the sign counts
    path = tmp_path / "mc.root"
    with uproot.recreate(path) as f:
        f["Events"] = {"run": run, "luminosityBlock": lumi, "event": evt, "genWeight": gw}
    split = mte.mc_year_split_config(_cfg("2026"))
    with uproot.open(path) as f:
        sumw, count = mte.read_gensumw_split(f, split)
        full_sumw, full_count = mte.read_gensumw(f)
    keep = mte.mc_year_keep_mask(run, lumi, evt, split)
    assert count == keep.sum() and sumw == np.sign(gw)[keep].sum()
    assert full_count == 50000 and full_sumw == np.sign(gw).sum()
