"""Scale-factor fixes of 11.12.2026: muon ID x PF-isolation from muon_Z.json, electron SFs and gap veto in supercluster eta,
MET-HLT SF only for events without a tight electron (i.e. events that can enter a MET-trigger region)."""
import awkward as ak
import correctionlib
import numpy as np
import pytest
import yaml

from darkbottomline.objects import build_electron_collection, build_z_candidates, select_electrons


@pytest.fixture(scope="module")
def cfg():
    with open("configs/2024.yaml") as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="module")
def cm(cfg):
    import copy
    from darkbottomline.corrections import CorrectionManager
    c = copy.deepcopy(cfg)
    # strict corrections need a sample name; a non-W/Z/tt name so neither EWK NLO nor top pT applies
    c.setdefault("data", {})["sample_name"] = "QCD_PT-test"
    return CorrectionManager(c)


def test_muon_sf_is_z_based_id_times_pf_isolation(cfg, cm):
    z = correctionlib.CorrectionSet.from_file(cfg["corrections"]["muonSF_Z"])
    for pt, eta in ((35.0, -2.2), (45.0, 0.5), (150.0, 1.5)):
        mu = ak.zip({"pt": ak.Array([[pt]]), "eta": ak.Array([[eta]])})
        t = float(ak.to_list(cm.get_muon_sf_nominal_up_down(mu, collection="tight_muons")["central"])[0][0])
        lo = float(ak.to_list(cm.get_muon_sf_nominal_up_down(mu, collection="z_sublead_muons")["central"])[0][0])
        assert t == pytest.approx(z["NUM_TightID_DEN_TrackerMuons"].evaluate(eta, pt, "nominal")
                                  * z["NUM_TightPFIso_DEN_TightID"].evaluate(eta, pt, "nominal"), rel=1e-12)
        assert lo == pytest.approx(z["NUM_LooseID_DEN_TrackerMuons"].evaluate(eta, pt, "nominal")
                                   * z["NUM_LoosePFIso_DEN_LooseID"].evaluate(eta, pt, "nominal"), rel=1e-12)


def _electron_events(eta, deta_sc):
    n = len(eta)
    return ak.Array({
        "Electron_pt": ak.Array([[50.0]] * n), "Electron_eta": ak.Array([[e] for e in eta]),
        "Electron_phi": ak.Array([[0.0]] * n), "Electron_cutBased": ak.Array([[4]] * n),
        "Electron_mvaIso_WP80": ak.Array([[True]] * n), "Electron_mvaIso_WP90": ak.Array([[True]] * n),
        "Electron_deltaEtaSC": ak.Array([[d] for d in deta_sc]),
    })


def test_electron_sceta_and_gap_veto_in_supercluster_eta(cfg):
    # track eta outside the gap but supercluster eta inside it (vetoed), and the reverse (kept)
    ev = _electron_events([1.40, 1.50], [0.10, 0.10])
    els = build_electron_collection(ev)
    assert ak.to_list(ak.flatten(els.sceta)) == pytest.approx([1.50, 1.60])
    mask = select_electrons(ev, cfg["objects"]["electrons"], wp="tight")
    assert ak.to_list(mask) == [[False], [True]]


def test_electron_sf_uses_sceta_also_for_the_z_sublead_leg(cfg, cm):
    el = correctionlib.CorrectionSet.from_file(cfg["corrections"]["electronSF"])["Electron-ID-SF"]
    ev = _electron_events([1.30, 1.30], [0.30, 0.30])
    els = ak.with_field(build_electron_collection(ev), ak.Array([[True], [True]]), "is_tight")
    sf = float(ak.to_list(cm.get_electron_sf_nominal_up_down(els[:1], collection="tight_electrons")["central"])[0][0])
    exp = 1.0
    for wp in ("Tight", "wp80iso", "Reco20to75"):
        exp *= el.evaluate("2024Prompt", "sf", wp, 1.60, 50.0)
    assert sf == pytest.approx(exp, rel=1e-12)
    # two electrons in one event -> Z candidate; its sub-leading leg carries sceta
    pair = ak.Array([[{"pt": 60.0, "eta": 0.1, "sceta": 0.2, "phi": 0.0, "charge": 1, "is_tight": True},
                      {"pt": 40.0, "eta": 1.3, "sceta": 1.6, "phi": 3.0, "charge": -1, "is_tight": False}]])
    no_mu = ak.Array([[{"pt": 1.0, "eta": 0.0, "phi": 0.0, "charge": 1, "is_tight": False}][:0]])
    sub = build_z_candidates(no_mu, pair)[7]
    assert ak.to_list(sub.sceta) == [[1.6]]


def test_met_hlt_sf_only_without_tight_electron(cm, cfg):
    path = cfg["triggers"]["MET"][0]
    n = 3
    events = ak.Array({"event": np.arange(n), "genWeight": np.ones(n), "Pileup_nTrueInt": np.full(n, 40.0),
                       path: np.array([True, True, False])})
    no_el = ak.Array([[], [], []])
    one_el = ak.zip({"pt": ak.Array([[], [50.0], []]), "eta": ak.Array([[], [0.5], []]), "sceta": ak.Array([[], [0.5], []]),
                     "phi": ak.Array([[], [0.0], []])})
    empty = ak.zip({"pt": no_el, "eta": no_el, "phi": no_el})
    objects = {"recoil": ak.Array(np.full(n, 300.0)), "tight_electrons": one_el, "tight_muons": empty, "jets": empty}
    w = cm.compute_event_weights(events, objects)
    sf = float(cm.get_metHLT_sf_nominal_up_down(ak.Array([300.0]))["central"][0])
    assert np.asarray(w["weight_met_hlt"]).tolist() == pytest.approx([sf, 1.0, 1.0])
