"""Jet veto map (JME Run 3): reject the event if any jet with corrected pT > 15 GeV, tightLepVeto ID and
(chEmEF + neEmEF) < 0.9 lies where the official map is != 0. Same map for data and MC."""
import copy

import awkward as ak
import numpy as np
import pytest
import yaml

HOT = (1.10, -3.10)   # vetoed cell of Summer24Prompt24_RunBCDEFGHI_V1
COLD = (0.0, 0.0)     # not vetoed


@pytest.fixture(scope="module")
def cfg():
    with open("configs/2024.yaml") as f:
        c = yaml.safe_load(f)
    c.setdefault("data", {})["sample_name"] = "QCD_PT-test"
    return c


@pytest.fixture(scope="module")
def cm(cfg):
    from darkbottomline.corrections import CorrectionManager
    return CorrectionManager(cfg)


# one jet per event: (pt, (eta, phi), muEF, chEmEF + neEmEF split as chEmEF=em/2, neEmEF=em/2)
CASES = [
    ("in map, passes all", 40.0, HOT, 0.0, 0.2, True),
    ("outside map", 40.0, COLD, 0.0, 0.2, False),
    ("pT below 15", 10.0, HOT, 0.0, 0.2, False),
    ("fails tightLepVeto (muEF 0.9)", 40.0, HOT, 0.9, 0.05, False),
    ("EM fraction 0.95", 40.0, HOT, 0.0, 0.95, False),
]


def _events(jets_per_event):
    def col(i):
        return ak.Array([[j[i] for j in jets] for jets in jets_per_event])
    return ak.Array({
        "event": np.arange(len(jets_per_event)),
        "Jet_pt": col(0), "Jet_eta": col(1), "Jet_phi": col(2), "Jet_muEF": col(3),
        "Jet_chEmEF": col(4), "Jet_neEmEF": col(4),
        "Jet_chHEF": col(5), "Jet_neHEF": col(5),
        "Jet_chMultiplicity": ak.values_astype(col(6), np.uint8), "Jet_neMultiplicity": ak.values_astype(col(6), np.uint8),
    })


def _jet(pt, etaphi, muef, em):
    return (pt, etaphi[0], etaphi[1], muef, em / 2, 0.3, 5)


def test_minimal_selection_and_map(cm):
    ev = _events([[_jet(pt, ep, mu, em)] for _, pt, ep, mu, em, _ in CASES] + [[]])
    veto = ak.to_list(cm.get_jet_veto_mask(ev))
    assert veto == [c[-1] for c in CASES] + [False], [c[0] for c in CASES]


def test_any_jet_vetoes_the_event(cm):
    ev = _events([[_jet(40.0, COLD, 0.0, 0.2), _jet(20.0, HOT, 0.0, 0.2)],
                  [_jet(40.0, COLD, 0.0, 0.2), _jet(20.0, COLD, 0.0, 0.2)]])
    assert ak.to_list(cm.get_jet_veto_mask(ev)) == [True, False]


def test_threshold_on_the_corrected_pt(cm):
    ev = _events([[_jet(12.0, HOT, 0.0, 0.2)], [_jet(18.0, HOT, 0.0, 0.2)]])
    assert ak.to_list(cm.get_jet_veto_mask(ev)) == [False, True]
    corrected = ak.Array([[16.0], [14.0]])
    assert ak.to_list(cm.get_jet_veto_mask(ev, jet_pt=corrected)) == [True, False]


def test_missing_branch_raises(cm):
    ev = _events([[_jet(40.0, HOT, 0.0, 0.2)]])
    with pytest.raises(KeyError):
        cm.get_jet_veto_mask(ev[[f for f in ev.fields if f != "Jet_muEF"]])


def test_no_map_configured_gives_none(cfg):
    from darkbottomline.corrections import CorrectionManager
    c = copy.deepcopy(cfg)
    c["corrections"].pop("jetvetomaps")
    ev = _events([[_jet(40.0, HOT, 0.0, 0.2)]])
    assert CorrectionManager(c).get_jet_veto_mask(ev) is None


def _selection_inputs(cfg, jet_veto):
    from darkbottomline.selections import _build_event_cut_masks
    c = copy.deepcopy(cfg)
    c["data"]["is_signal"] = True
    c["noise_filters"] = []
    n = 2
    empty = ak.zip({"pt": ak.Array([[]] * n), "eta": ak.Array([[]] * n), "phi": ak.Array([[]] * n)})
    events = ak.Array({"event": np.arange(n), "CaloMET_pt": np.full(n, 300.0)})
    objects = {k: empty for k in ("muons", "electrons", "taus", "photons", "jets", "bjets")}
    objects.update(recoil=ak.Array(np.full(n, 300.0)), met_pt=ak.Array(np.full(n, 300.0)), met_phi=ak.Array(np.zeros(n)))
    if jet_veto is not None:
        objects["jet_veto"] = ak.Array(jet_veto)
    return _build_event_cut_masks, events, objects, c


def test_selection_step_uses_the_decision(cfg):
    fn, events, objects, c = _selection_inputs(cfg, [True, False])
    masks = fn(events, objects, c)[0]
    assert ak.to_list(masks["Jet veto map"]) == [False, True]


def test_selection_raises_without_decision_when_map_configured(cfg):
    fn, events, objects, c = _selection_inputs(cfg, None)
    with pytest.raises(KeyError):
        fn(events, objects, c)
