"""Recoil-threshold edge for the JES/JER shifted-recoil templates: the MC preselection keeps an event when the nominal
OR any shifted recoil passes recoil_min, and stores the nominal decision as pass_recoil_nominal. Every nominal result
(regions, cutflows, plots, DNN trees) requires pass_recoil_nominal == 1; only the shifted templates use the extra events."""
import copy

import awkward as ak
import numpy as np
import pytest
import yaml

from darkbottomline.plotting import _split_shifted_recoil_entry, _split_shifted_recoil_pkl
from darkbottomline.regions import Region


@pytest.fixture(scope="module")
def cfg():
    with open("configs/2024.yaml") as f:
        c = yaml.safe_load(f)
    c.setdefault("data", {})["sample_name"] = "QCD_PT-test"
    return c


def _masks(cfg, is_data, recoil, shifted):
    from darkbottomline.selections import _build_event_cut_masks
    c = copy.deepcopy(cfg)
    c["data"]["is_data"] = is_data
    c["data"]["is_signal"] = not is_data
    c["noise_filters"] = []
    n = len(recoil)
    empty = ak.zip({"pt": ak.Array([[]] * n), "eta": ak.Array([[]] * n), "phi": ak.Array([[]] * n)})
    events = ak.Array({"event": np.arange(n), "CaloMET_pt": np.full(n, 300.0)})
    objects = {k: empty for k in ("muons", "electrons", "taus", "photons", "jets", "bjets")}
    objects.update(recoil=ak.Array(recoil), met_pt=ak.Array(recoil), met_phi=ak.Array(np.zeros(n)),
                   jet_veto=ak.Array(np.zeros(n, dtype=bool)))
    objects.update({k: ak.Array(v) for k, v in shifted.items()})
    masks = _build_event_cut_masks(events, objects, c)[0]
    recoil_key = next(k for k in masks if k.lower().startswith("recoil"))
    return ak.to_list(masks[recoil_key]), ak.to_list(objects["pass_recoil_nominal"])


RECOIL = [300.0, 245.0, 245.0, 200.0]
SHIFTED = {"recoil_JESUp": [310.0, 252.0, 247.0, 210.0], "recoil_JERDown": [290.0, 240.0, 249.0, 190.0]}


def test_mc_keeps_events_passing_only_a_shifted_recoil(cfg):
    cut, nominal = _masks(cfg, False, RECOIL, SHIFTED)
    assert cut == [True, True, False, False]
    assert nominal == [True, False, False, False]


def test_data_uses_the_nominal_recoil_only(cfg):
    cut, nominal = _masks(cfg, True, RECOIL, SHIFTED)
    assert cut == nominal == [True, False, False, False]


def _region_events():
    return ak.Array({"event": np.arange(4), "Recoil": np.array([300.0, 245.0, 300.0, 260.0]),
                     "pass_recoil_nominal": np.array([1, 0, 1, 1], dtype=np.int8),
                     "n_jets": np.array([2, 2, 5, 1])})


def test_region_requires_the_nominal_flag():
    r = Region("SR", {"cuts": {"n_jets": "<=2"}})
    ev = _region_events()
    assert ak.to_list(r.apply_cuts(ev, {})) == [True, False, False, True]
    assert ak.to_list(r.apply_cuts(ev, {}, nominal_recoil=False)) == [True, True, False, True]
    _, cutflow = r._evaluate_cut_sequence(ev, {})
    assert cutflow["Total events"] == 3 and list(cutflow) == ["Total events", "n_jets"]
    assert r.apply_cuts_with_yields(ev, {}, weight=np.array([1.0, 2.0, 4.0, 8.0])) == {"n_jets": 9.0}


def test_region_without_flag_is_unchanged():
    r = Region("SR", {"cuts": {"n_jets": "<=2"}})
    ev = _region_events()[["event", "Recoil", "n_jets"]]
    assert ak.to_list(r.apply_cuts(ev, {})) == [True, True, False, True]
    assert r._evaluate_cut_sequence(ev, {})[1]["Total events"] == 4


def test_split_region_pkl():
    data = {"region_histograms": {"SR": {
        "values": {"Recoil": np.array([300.0, 245.0, 260.0]), "pass_recoil_nominal": np.array([1, 0, 1], np.int8)},
        "weight": np.array([1.0, 2.0, 3.0])}}}
    out = _split_shifted_recoil_pkl(data)
    sr, sh = out["region_histograms"]["SR"], out["region_histograms_shifted"]["SR"]
    assert sr["values"]["Recoil"].tolist() == [300.0, 260.0] and sr["weight"].tolist() == [1.0, 3.0]
    assert sh["values"]["Recoil"].tolist() == [245.0] and sh["weight"].tolist() == [2.0]


def test_split_region_pkl_all_nominal_untouched():
    data = {"region_histograms": {"SR": {
        "values": {"Recoil": np.array([300.0]), "pass_recoil_nominal": np.array([1], np.int8)},
        "weight": np.array([1.0])}}}
    out = _split_shifted_recoil_pkl(data)
    assert "region_histograms_shifted" not in out and out["region_histograms"]["SR"]["weight"].tolist() == [1.0]


def test_split_event_selection_entry():
    entry = {"branches": {"Recoil": np.array([300.0, 245.0]), "weight": np.array([1.0, 2.0]),
                          "pass_recoil_nominal": np.array([1, 0], np.int8)}}
    out = _split_shifted_recoil_entry(entry)
    assert out["branches"]["Recoil"].tolist() == [300.0] and out["branches"]["weight"].tolist() == [1.0]
    assert out["branches_shifted"]["Recoil"].tolist() == [245.0]


def test_cutflow_counts_the_nominal_recoil():
    from darkbottomline.selections import _cutflow_step_masks
    all_masks = {"Trigger": ak.Array([True, True, True]), "Recoil": ak.Array([True, True, False]),
                 "MET quality": ak.Array([True, True, True])}
    objects = {"pass_recoil_nominal": ak.Array([True, False, False])}
    steps = _cutflow_step_masks(all_masks, objects)
    assert list(steps) == list(all_masks)
    assert ak.to_list(steps["Recoil"]) == [True, False, False]
    assert _cutflow_step_masks(all_masks, {}) is all_masks
