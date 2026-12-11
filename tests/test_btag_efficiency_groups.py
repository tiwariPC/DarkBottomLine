"""b-tag efficiency maps: BTV pT bins, per-process-group maps (slimmer -> maker -> corrections lookup)."""
import importlib.util
import logging
import sys
from pathlib import Path

import numpy as np
import pytest

uproot = pytest.importorskip("uproot")

ROOT = Path(__file__).resolve().parents[1]
GROUPS = {"ttbar": ["TTto"], "vjets": ["WtoLNu", "DYto2L"], "qcd": ["QCD"], "signal": ["BBDM"]}


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / "btag" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


slimmer = _load("btag_efficiency_slimmer")
maker = _load("btag_efficiency_maker")

BTV_PT = [20, 30, 50, 70, 100, 140, 200, 300, 600, 1000]


def test_pt_binning_is_btv_recommendation_and_consistent():
    assert list(slimmer.PT_EDGES) == BTV_PT
    assert list(maker.PT_EDGES) == BTV_PT
    assert list(slimmer.ETA_EDGES) == list(maker.ETA_EDGES)


def test_group_inference_from_file_name_and_path():
    f = slimmer.infer_process_group
    assert f("WtoLNu-2Jets_Bin-PTLNu-100_TuneCP5_13p6TeV-5f.root", GROUPS) == "vjets"
    assert f("/store/mc/Run3/TTto2L2Nu_TuneCP5/NANOAODSIM/x/0000/a.root", GROUPS) == "ttbar"
    assert f("QCD_Bin-PT-120to170_Fil-MuEnriched_x.root", GROUPS) == "qcd"
    assert f("WW_TuneCP5.root", GROUPS) is None          # no prefix matches -> inclusive only
    assert f("anything.root", None) is None


def test_corrections_group_helper_matches_slimmer():
    from darkbottomline.corrections import CorrectionManager
    g = CorrectionManager.btag_efficiency_group
    assert g("TTtoLNu2Q_TuneCP5", GROUPS) == "ttbar"
    assert g("DYto2L-2Jets_x", GROUPS) == "vjets"
    assert g("WW", GROUPS) is None and g(None, GROUPS) is None and g("TTto2L2Nu", {}) is None


def _fake_slimmer_file(path, counts_by_group):
    """counts_by_group: {group|None: {(flavor): (den_scalar, pass_scalar)}} with uniform content in every (eta, pt) bin."""
    shape = (len(slimmer.ETA_EDGES) - 1, len(slimmer.PT_EDGES) - 1)
    hists = {}
    for group, flavs in counts_by_group.items():
        for flavor, (den, pas) in flavs.items():
            tag = "" if group is None else f"__{group}"
            hists[f"hist_{flavor}_efficiency_denominator{tag}"] = np.full(shape, den, float)
            for wp in maker.WORKING_POINTS:
                hists[f"hist_{flavor}_efficiency_pass_{wp}{tag}"] = np.full(shape, pas, float)
    slimmer.write_histograms(str(path), hists)


def _two_group_inputs(tmp_path):
    tt = {fl: (100.0, 80.0) for fl in ("b", "c", "light")}
    wj = {fl: (300.0, 30.0) for fl in ("b", "c", "light")}
    both = {fl: (400.0, 110.0) for fl in ("b", "c", "light")}
    _fake_slimmer_file(tmp_path / "tt.root", {None: tt, "ttbar": tt})
    _fake_slimmer_file(tmp_path / "wj.root", {None: wj, "vjets": wj})
    return both


def test_maker_writes_inclusive_and_per_group_maps(tmp_path):
    both = _two_group_inputs(tmp_path)
    hists, bad = maker.build_efficiency_map([str(tmp_path / "tt.root"), str(tmp_path / "wj.root")])
    assert not bad
    assert np.allclose(hists["hist_b_efficiency_mwp"], both["b"][1] / both["b"][0])          # 110/400, summed over groups
    assert np.allclose(hists["hist_b_efficiency_mwp__ttbar"], 0.8)
    assert np.allclose(hists["hist_light_efficiency_twp__vjets"], 0.1)
    assert "hist_b_efficiency_mwp__qcd" not in hists


def test_maker_inclusive_only_when_no_groups(tmp_path):
    _fake_slimmer_file(tmp_path / "a.root", {None: {fl: (10.0, 5.0) for fl in ("b", "c", "light")}})
    hists, _ = maker.build_efficiency_map([str(tmp_path / "a.root")])
    assert not any("__" in k for k in hists)
    assert np.allclose(hists["hist_c_efficiency_lwp"], 0.5)


def _cm(tmp_path, per_group, sample, groups_in_file=("ttbar", "vjets")):
    from darkbottomline.corrections import CorrectionManager
    both = _two_group_inputs(tmp_path)
    hists, _ = maker.build_efficiency_map([str(tmp_path / "tt.root"), str(tmp_path / "wj.root")])
    keep = {k: v for k, v in hists.items() if "__" not in k or k.split("__")[1] in groups_in_file}
    maker.write_histograms(str(tmp_path / "map.root"), keep)
    cfg = {"btagging": {"efficiency_map": str(tmp_path / "map.root"), "efficiency_per_group": per_group,
                        "efficiency_groups": GROUPS}, "data": {"sample_name": sample}}
    cm = CorrectionManager.__new__(CorrectionManager)      # only the b-tag map lookup is exercised
    cm.config = cfg
    cm._btag_efficiency_maps = None
    cm._btag_efficiency_group_maps = {}
    cm._btag_efficiency_maps_loaded = False
    cm._btag_eff_warned_groups = set()
    return cm


def _eff(cm, flavor=5, pt=120.0):
    return float(cm._lookup_btag_efficiency(np.array([flavor], dtype=np.int32), np.array([0.3]), np.array([pt]), "mwp")[0])


def test_lookup_uses_group_map_when_enabled(tmp_path):
    assert _eff(_cm(tmp_path, True, "TTtoLNu2Q_x")) == pytest.approx(0.8)           # ttbar map
    assert _eff(_cm(tmp_path, True, "WtoLNu-2Jets_x")) == pytest.approx(0.1)        # vjets map
    assert _eff(_cm(tmp_path, True, "WW_x")) == pytest.approx(110.0 / 400.0)        # no group -> inclusive


def test_lookup_inclusive_when_option_off(tmp_path):
    assert _eff(_cm(tmp_path, False, "TTtoLNu2Q_x")) == pytest.approx(110.0 / 400.0)


def test_lookup_falls_back_with_warning_for_missing_group(tmp_path, caplog):
    cm = _cm(tmp_path, True, "TTtoLNu2Q_x", groups_in_file=("vjets",))
    with caplog.at_level(logging.WARNING):
        assert _eff(cm) == pytest.approx(110.0 / 400.0)
    assert any("no 'ttbar' group" in r.message for r in caplog.records)


def test_lookup_warns_when_sample_name_unknown(tmp_path, caplog):
    cm = _cm(tmp_path, True, None)
    with caplog.at_level(logging.WARNING):
        assert _eff(cm) == pytest.approx(110.0 / 400.0)                                # inclusive map
    assert any("sample name is unknown" in r.message for r in caplog.records)


def test_old_maps_without_groups_still_load(tmp_path):
    cm = _cm(tmp_path, True, "TTtoLNu2Q_x", groups_in_file=())
    assert _eff(cm) == pytest.approx(110.0 / 400.0)


def test_pt_lookup_uses_the_new_bins(tmp_path):
    from darkbottomline.corrections import CorrectionManager
    shape = (len(maker.ETA_EDGES) - 1, len(maker.PT_EDGES) - 1)
    eff = np.tile(np.arange(shape[1], dtype=float) / 10.0, (shape[0], 1))     # efficiency = pt-bin index / 10
    maker.write_histograms(str(tmp_path / "m.root"),
                           {f"hist_{fl}_efficiency_{wp}": eff for fl in ("b", "c", "light") for wp in maker.WORKING_POINTS})
    cm = CorrectionManager.__new__(CorrectionManager)
    cm.config = {"btagging": {"efficiency_map": str(tmp_path / "m.root")}}
    cm._btag_efficiency_maps = None; cm._btag_efficiency_group_maps = {}
    cm._btag_efficiency_maps_loaded = False; cm._btag_eff_warned_groups = set()
    # pT 60 -> bin [50, 70) = index 2; 120 -> [100, 140) = 4; 450 -> [300, 600) = 7
    got = cm._lookup_btag_efficiency(np.full(3, 5, dtype=np.int32), np.zeros(3), np.array([60.0, 120.0, 450.0]), "mwp")
    assert np.allclose(got, [0.2, 0.4, 0.7])
