"""Z-candidate sub-leading lepton ID SF: a tight sub-leading lepton gets the loose SF only (no double counting)."""
import awkward as ak
import pytest
import yaml

from darkbottomline.objects import build_z_candidates


@pytest.fixture(scope="module")
def cm():
    from darkbottomline.corrections import CorrectionManager
    with open("configs/2024.yaml") as f:
        return CorrectionManager(yaml.safe_load(f))


def _sf(cm, coll, pt, eta, key="central"):
    return float(ak.to_list(cm.get_electron_sf_nominal_up_down(
        ak.zip({"pt": ak.Array([[pt]]), "eta": ak.Array([[eta]]), "sceta": ak.Array([[eta]])}), collection=coll)[key])[0][0])


def test_z_candidate_sublead_carries_is_tight():
    def lep(pts, tight):
        return ak.Array([[{"pt": p, "eta": 0.1, "phi": ph, "charge": q, "is_tight": t}
                          for p, ph, q, t in zip(pts, (0.0, 3.0), (1, -1), tight)]])
    for sub_tight in (True, False):
        out = build_z_candidates(lep([60.0, 40.0], [True, False]), lep([60.0, 40.0], [True, sub_tight]))
        z_sub_el = out[7]
        assert ak.to_list(z_sub_el.is_tight) == [[sub_tight]]
        assert ak.to_list(out[6].is_tight) == [[False]]


def test_tight_z_sublead_gets_only_the_loose_sf(cm):
    lead, sub = (80.0, 0.4), (45.0, -1.1)
    sf_t_lead, sf_t_sub = _sf(cm, "tight_electrons", *lead), _sf(cm, "tight_electrons", *sub)
    sf_z_sub = _sf(cm, "z_sublead_electrons", *sub)
    both_tight = ak.zip({"pt": ak.Array([[lead[0], sub[0]]]), "eta": ak.Array([[lead[1], sub[1]]]),
                         "sceta": ak.Array([[lead[1], sub[1]]])})
    lead_only = ak.zip({"pt": ak.Array([[lead[0]]]), "eta": ak.Array([[lead[1]]]), "sceta": ak.Array([[lead[1]]])})
    for tight, is_t in ((both_tight, True), (lead_only, False)):
        objs = {"tight_electrons": tight, "z_sublead_electrons": ak.zip(
            {"pt": ak.Array([[sub[0]]]), "eta": ak.Array([[sub[1]]]), "sceta": ak.Array([[sub[1]]]),
             "is_tight": ak.Array([[is_t]])})}
        w = cm.lepton_id_event_weights(objs, "electron", 1)
        assert float(w[0][0]) == pytest.approx(sf_t_lead * sf_z_sub, rel=1e-9)
    # Without is_tight (event selections before 09.12.2026): the tight sub-leading electron got both SFs
    objs = {"tight_electrons": both_tight,
            "z_sublead_electrons": ak.zip({"pt": ak.Array([[sub[0]]]), "eta": ak.Array([[sub[1]]]),
                                           "sceta": ak.Array([[sub[1]]])})}
    w = cm.lepton_id_event_weights(objs, "electron", 1)
    assert float(w[0][0]) == pytest.approx(sf_t_lead * sf_t_sub * sf_z_sub, rel=1e-9)
