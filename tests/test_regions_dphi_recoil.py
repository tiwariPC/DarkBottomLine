"""Region cut DeltaPhi (alias DeltaPhiRecoil): min DeltaPhi(jet, MET + leptons) from the event-selection branches (RecoilPhi =
hadronic recoil); DeltaPhiMET: min DeltaPhi(jet, MET) (dPhi_jetMET)."""
import awkward as ak
import numpy as np
import pytest

from darkbottomline.regions import Region


def _events(jet_phi, recoil_phi):
    n = len(recoil_phi)
    jp = [list(x) + [0.0] * (3 - len(x)) for x in jet_phi]
    pts = [[50.0] * len(x) + [0.0] * (3 - len(x)) for x in jet_phi]
    return ak.Array({"RecoilPhi": np.asarray(recoil_phi, float), "jet_phi": jet_phi,
                     **{f"Jet{i}Phi": [p[i - 1] for p in jp] for i in (1, 2, 3)},
                     **{f"Jet{i}Pt": [p[i - 1] for p in pts] for i in (1, 2, 3)},
                     "event": np.arange(n)})


def test_jet_along_recoil_is_back_to_back_with_met_plus_leptons():
    # one jet along the hadronic recoil: MET + leptons is opposite, DeltaPhi = pi
    ev = _events([[1.0], [1.0, 1.0 + np.pi - 0.2]], [1.0, 1.0])
    r = Region("t", {"cuts": {"DeltaPhiRecoil": ">0.5"}})
    v = np.asarray(r._get_variable_value(ev, {}, "DeltaPhiRecoil"))
    assert v[0] == pytest.approx(np.pi)
    assert v[1] == pytest.approx(0.2)          # second jet 0.2 from MET + leptons


def test_three_leading_jets_fallback_matches_jagged():
    jets = [[0.3, -2.0], [2.9, -3.0, 0.1]]
    rphi = [-2.5, 0.4]
    ev = _events(jets, rphi)
    r = Region("t", {"cuts": {}})
    full = np.asarray(r._get_variable_value(ev, {}, "DeltaPhiRecoil"))
    flat = np.asarray(r._get_variable_value(ev[[f for f in ev.fields if f != "jet_phi"]], {}, "DeltaPhiRecoil"))
    assert np.allclose(full, flat)
    for i, (js, rp) in enumerate(zip(jets, rphi)):
        d = np.abs(np.asarray(js) - (rp + np.pi)) % (2 * np.pi)
        assert full[i] == pytest.approx(np.min(np.where(d > np.pi, 2 * np.pi - d, d)))


def test_deltaphi_is_recoil_and_deltaphimet_is_met():
    ev = _events([[1.0], [0.3, 2.0]], [1.0, -2.5])
    ev = ak.with_field(ev, np.array([0.7, 1.9]), "dPhi_jetMET")
    r = Region("t", {"cuts": {}})
    a = np.asarray(r._get_variable_value(ev, {}, "DeltaPhi"))
    b = np.asarray(r._get_variable_value(ev, {}, "DeltaPhiRecoil"))
    assert np.allclose(a, b)
    assert np.allclose(np.asarray(r._get_variable_value(ev, {}, "DeltaPhiMET")), [0.7, 1.9])


def test_dphi_jet_recoil_branch_wins():
    ev = ak.with_field(_events([[1.0]], [1.0]), np.array([0.25]), "dPhi_jetRecoil")
    assert np.asarray(Region("t", {"cuts": {}})._get_variable_value(ev, {}, "DeltaPhi"))[0] == pytest.approx(0.25)


def test_sr_like_recoil_equals_met_without_leptons():
    # no leptons: recoil = -MET, so the recoil dphi equals the MET dphi
    from darkbottomline.variables import _dphi_jet_met, _dphi_jet_recoil
    met_phi = np.array([0.4, -2.0])
    jets = ak.zip({"phi": ak.Array([[1.0, 3.0], [-2.2]])})
    objs = {"jets": jets, "recoil_phi": ak.Array(met_phi + np.pi)}
    assert np.allclose(_dphi_jet_recoil(objs, 2), _dphi_jet_met({"jets": jets}, met_phi), atol=1e-5)


def test_dphi_jet_met_wraps_before_the_minimum():
    # jet 1 is 0.1 from MET across phi = +-pi (raw difference 2 pi - 0.1), jet 2 is 1.0 away: the minimum is 0.1
    from darkbottomline.variables import _dphi_jet_met
    jets = ak.zip({"phi": ak.Array([[np.pi - 0.05, 2.0]])})
    met_phi = np.array([-(np.pi - 0.05)])
    assert _dphi_jet_met({"jets": jets}, met_phi)[0] == pytest.approx(0.1, abs=1e-5)
