"""JER smearing (JME hybrid method, MC only): scaling with the matched GenJet, stochastic otherwise, applied after
the JEC; up/down vary the scale factor by its uncertainty; data is never smeared."""
import copy

import awkward as ak
import correctionlib
import numpy as np
import pytest
import yaml

SMEAR_TOOL = "/cvmfs/cms-griddata.cern.ch/cat/metadata/JME/JER-Smearing/latest/jer_smear.json.gz"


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


def _events(n=400, seed=1):
    """One jet per event at eta 0.5; even events have a GenJet at dR 0.05 with pt 0.95 x jet pt, odd events none."""
    rng = np.random.default_rng(seed)
    pt = rng.uniform(40, 400, n)
    has_gen = np.arange(n) % 2 == 0
    return ak.Array({
        "run": np.full(n, 380000), "luminosityBlock": np.full(n, 10), "event": np.arange(n),
        "Rho_fixedGridRhoFastjetAll": np.full(n, 20.0),
        "Jet_pt": ak.Array([[p] for p in pt]), "Jet_eta": ak.Array([[0.5]] * n), "Jet_phi": ak.Array([[0.0]] * n),
        "Jet_genJetIdx": ak.Array([[0 if g else -1] for g in has_gen]),
        "GenJet_pt": ak.Array([[0.95 * p] if g else [] for p, g in zip(pt, has_gen)]),
        "GenJet_eta": ak.Array([[0.55] if g else [] for g in has_gen]),
        "GenJet_phi": ak.Array([[0.0] if g else [] for g in has_gen]),
    }), pt, has_gen


def test_matched_jets_agree_with_the_official_tool(cm):
    ev, pt, has_gen = _events()
    f = cm.get_jer_factors(ev, pt, "Jet")
    res, sf, _, _ = cm._jer_payloads()
    eta, rho = np.full(len(pt), 0.5), np.full(len(pt), 20.0)
    sig, s = res.evaluate(eta, pt, rho), sf.evaluate(eta, pt)
    tool = correctionlib.CorrectionSet.from_file(SMEAR_TOOL)["JERSmear"]
    exp = tool.evaluate(pt, eta, 0.95 * pt, rho, np.arange(len(pt)), sig, s)
    assert np.allclose(f[has_gen], exp[has_gen], rtol=1e-12)


def test_unmatched_jets_are_smeared_stochastically(cm):
    ev, pt, has_gen = _events(n=4000)
    f = cm.get_jer_factors(ev, pt, "Jet")
    res, sf, _, _ = cm._jer_payloads()
    sig, s = res.evaluate(np.full(len(pt), 0.5), pt, np.full(len(pt), 20.0)), sf.evaluate(np.full(len(pt), 0.5), pt)
    pull = (f[~has_gen] - 1) / (sig * np.sqrt(s * s - 1))[~has_gen]
    assert abs(pull.mean()) < 0.1 and abs(pull.std() - 1) < 0.1


def test_deterministic_and_variations(cm):
    ev, pt, has_gen = _events()
    nom = cm.get_jer_factors(ev, pt, "Jet")
    assert np.array_equal(nom, cm.get_jer_factors(ev, pt, "Jet"))
    up, dn = cm.get_jer_factors(ev, pt, "Jet", "up"), cm.get_jer_factors(ev, pt, "Jet", "down")
    # matched jets with pt > genpt: a larger SF pushes them further from the GenJet
    assert np.all(up[has_gen] > nom[has_gen]) and np.all(dn[has_gen] < nom[has_gen])


def test_missing_gen_info_raises(cm):
    ev, pt, _ = _events(n=4)
    with pytest.raises(KeyError):
        cm.get_jer_factors(ev[[f for f in ev.fields if f != "GenJet_pt"]], pt, "Jet")


def test_data_is_not_smeared(cfg):
    from darkbottomline.corrections import CorrectionManager
    c = copy.deepcopy(cfg)
    c["data"]["is_data"] = True
    ev, pt, _ = _events(n=4)
    ev = ak.with_field(ev, ak.zeros_like(ev.Jet_pt), "Jet_rawFactor")
    ev = ak.with_field(ev, ak.full_like(ev.Jet_pt, 0.5), "Jet_area")
    cm_data, cm_nojer = CorrectionManager(c), CorrectionManager({**c, "corrections": {
        k: v for k, v in c["corrections"].items() if k != "jer_tag_mc"}})
    a = cm_data.get_corrected_jet_pt_mass(ev)[0]
    b = cm_nojer.get_corrected_jet_pt_mass(ev)[0]
    assert ak.to_list(a) == ak.to_list(b)
