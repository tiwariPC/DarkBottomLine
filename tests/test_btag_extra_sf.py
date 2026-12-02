"""Extra c/light tag-rate factor (btagging.extra_sf, switched by btagging.apply_extra_sf) on top of the BTV fixed-WP SFs."""
import awkward as ak
import numpy as np
import pytest
import yaml

from darkbottomline.corrections import CorrectionManager

EXTRA = {"pt_edges": [30, 200, 300], "c": [1.5, 2.0, 2.5], "c_unc": [0.2, 0.3, 0.4],
         "light": [1.1, 1.2, 1.3], "light_unc": [0.1, 0.1, 0.1]}


@pytest.fixture(scope="module")
def managers():
    cfg = yaml.safe_load(open("configs/2024.yaml"))
    cfg["btagging"]["apply_extra_sf"] = False
    base = CorrectionManager(cfg)
    cfg2 = yaml.safe_load(open("configs/2024.yaml"))
    cfg2["btagging"]["extra_sf"] = EXTRA
    cfg2["btagging"]["apply_extra_sf"] = True
    return base, CorrectionManager(cfg2)


@pytest.mark.parametrize("year", ["2024", "2025", "2026"])
def test_year_configs_switch_off_with_valid_block(year):
    btag = yaml.safe_load(open(f"configs/{year}.yaml"))["btagging"]
    assert btag["apply_extra_sf"] is False                       # plain BTV SFs by default
    ex = btag["extra_sf"]
    n = len(ex["pt_edges"])
    assert all(len(ex[k]) == n for k in ("c", "c_unc", "light", "light_unc"))


def test_switch_off_ignores_the_block():
    cfg = yaml.safe_load(open("configs/2024.yaml"))
    cfg["btagging"]["extra_sf"] = EXTRA
    cfg["btagging"]["apply_extra_sf"] = False
    assert CorrectionManager(cfg)._btag_extra_sf(np.array([4, 0]), np.array([100.0, 100.0]), "central") is None


def test_switch_on_without_block_raises():
    cfg = yaml.safe_load(open("configs/2024.yaml"))
    cfg["btagging"].pop("extra_sf", None)
    cfg["btagging"]["apply_extra_sf"] = True
    with pytest.raises(ValueError):
        CorrectionManager(cfg)._btag_extra_sf(np.array([4]), np.array([100.0]), "central")


def _jets():
    # (flavour, pt, score): tagged/untagged b, c and light jets in the three pT bins
    rows = [(5, 250.0, 0.9), (4, 120.0, 0.5), (4, 250.0, 0.01), (0, 350.0, 0.3), (0, 50.0, 0.001), (4, 20.0, 0.4)]
    return ak.Array({"pt": [[r[1] for r in rows]], "eta": [[0.5] * len(rows)],
                     "hadronFlavour": [[r[0] for r in rows]], "btagScore": [[r[2] for r in rows]]})


def test_extra_factor_lookup(managers):
    _, m = managers
    fl = np.array([5, 4, 4, 0, 0, 4]); pt = np.array([250.0, 120.0, 250.0, 350.0, 50.0, 20.0])
    assert np.allclose(m._btag_extra_sf(fl, pt, "central"), [1.0, 1.5, 2.0, 1.3, 1.1, 1.5])   # pT < 30 uses the first bin
    assert np.allclose(m._btag_extra_sf(fl, pt, "up"), [1.0, 1.7, 2.3, 1.4, 1.2, 1.7])
    assert np.allclose(m._btag_extra_sf(fl, pt, "down"), [1.0, 1.3, 1.7, 1.2, 1.0, 1.3])
    base, _ = managers
    assert base._btag_extra_sf(fl, pt, "central") is None


def test_tagged_and_untagged_terms_use_sf_times_k(managers):
    base, m = managers
    jets = _jets()
    s0 = ak.to_numpy(ak.flatten(base._evaluate_btag_sf(jets, "central")))
    s1 = ak.to_numpy(ak.flatten(m._evaluate_btag_sf(jets, "central")))
    k = m._btag_extra_sf(np.array([5, 4, 4, 0, 0, 4]), np.array([250.0, 120.0, 250.0, 350.0, 50.0, 20.0]), "central")
    tagged = np.array([0.9, 0.5, 0.01, 0.3, 0.001, 0.4]) > 0.1272
    assert s1[0] == pytest.approx(s0[0])                         # b-jet unchanged
    assert np.allclose(s1[tagged], s0[tagged] * k[tagged])       # tagged c/light: SF * k
    # untagged: (1 - SF*k*eff)/(1 - eff), recover eff from the base factor (1 - SF*eff)/(1 - eff)
    fl = np.array([5, 4, 4, 0, 0, 4]); pt = np.array([250.0, 120.0, 250.0, 350.0, 50.0, 20.0])
    eff = m._lookup_btag_efficiency(fl.astype(np.int32), np.full(6, 0.5), pt, "mwp")
    import correctionlib  # noqa: F401
    sf_btv = np.array([base._get_btag_correction_by_name("UParTAK4_comb").evaluate("central", "M", 4, 0.5, 250.0),
                       base._get_btag_correction_by_name("UParTAK4_light").evaluate("central", "M", 0, 0.5, 50.0)])
    for i, sf in ((2, sf_btv[0]), (4, sf_btv[1])):
        assert s1[i] == pytest.approx((1 - sf * k[i] * eff[i]) / (1 - eff[i]))


def test_true_component_ignores_the_extra_factor(managers):
    base, m = managers
    jets = _jets()
    assert np.allclose(ak.to_numpy(ak.flatten(m._evaluate_btag_sf(jets, "central", component="true"))),
                       ak.to_numpy(ak.flatten(base._evaluate_btag_sf(jets, "central", component="true"))))


def test_bad_config_length_raises(managers):
    _, m = managers
    m.config["btagging"]["extra_sf"] = {**EXTRA, "c": [1.0, 1.0]}
    with pytest.raises(ValueError):
        m._btag_extra_sf(np.array([4]), np.array([100.0]), "central")
    m.config["btagging"]["extra_sf"] = EXTRA
