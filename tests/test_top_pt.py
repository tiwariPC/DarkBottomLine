"""Tests for the ttbar top pT reweighting (data/corrections/top_pt.yaml, TOP-23-008 Sec. 5.7)."""
from pathlib import Path

import awkward as ak
import numpy as np
import pytest
import yaml

from darkbottomline.corrections import CorrectionManager

REPO = Path(__file__).resolve().parent.parent
TABLE = REPO / "data" / "corrections" / "top_pt.yaml"
LAST = 1 << 13
TT = "TTto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8"


def manager(sample_name, is_data=False, strict=False):
    cfg = {"corrections": {"topPt": str(TABLE), "strict": strict},
           "data": {"is_data": is_data, "sample_name": sample_name}}
    return CorrectionManager(cfg)


def events_flat(pdg, flags, pt):
    return ak.Array({"GenPart_pdgId": pdg, "GenPart_statusFlags": flags, "GenPart_pt": pt})


def sf(pt, cap=500.0):
    x = min(pt, cap)
    return (0.103 * np.exp(-0.0118 * x) - 0.000134 * x + 0.973) * (0.991 + 0.000075 * x)


def test_closed_form_weight_and_variations():
    ev = events_flat([[6, -6]], [[LAST, LAST]], [[100.0, 300.0]])
    out = manager(TT).get_top_pt_weights(ev)
    w = np.sqrt(sf(100.0) * sf(300.0))
    assert out["central"][0] == pytest.approx(w, rel=1e-12)
    assert out["down"][0] == 1.0
    assert out["up"][0] == pytest.approx(2 * w - 1, rel=1e-12)
    assert out["up"][0] - out["central"][0] == pytest.approx(out["central"][0] - out["down"][0])


def test_pt_cap_and_ordering():
    ev = events_flat([[-6, 6], [6, -6]], [[LAST, LAST]] * 2, [[900.0, 600.0], [500.0, 500.0]])
    c = manager(TT).get_top_pt_weights(ev)["central"]
    assert c[0] == pytest.approx(sf(500.0)) and c[1] == pytest.approx(sf(500.0))


def test_non_last_copy_and_missing_top_get_one():
    ev = events_flat([[6, -6], [6], []], [[1 << 12, LAST], [LAST], []], [[100.0, 100.0], [100.0], []])
    c = manager(TT).get_top_pt_weights(ev)["central"]
    assert c.tolist() == [1.0, 1.0, 1.0]


def test_flat_and_record_inputs_agree():
    flat = events_flat([[6, -6, 21]], [[LAST] * 3], [[120.0, 80.0, 50.0]])
    rec = ak.Array({"GenPart": ak.zip({"pdgId": flat["GenPart_pdgId"], "statusFlags": flat["GenPart_statusFlags"],
                                       "pt": flat["GenPart_pt"]})})
    m = manager(TT)
    assert m.get_top_pt_weights(rec)["central"].tolist() == m.get_top_pt_weights(flat)["central"].tolist()


@pytest.mark.parametrize("name", ["TWminusto2L2Nu", "DYto2L-2Jets", "WtoLNu-2Jets", ""])
def test_other_samples_not_corrected(name):
    ev = events_flat([[6, -6]], [[LAST, LAST]], [[100.0, 100.0]])
    assert manager(name).get_top_pt_weights(ev) is None


def test_data_not_corrected():
    ev = events_flat([[6, -6]], [[LAST, LAST]], [[100.0, 100.0]])
    assert manager(TT, is_data=True).get_top_pt_weights(ev) is None


def test_missing_genpart_falls_back_or_raises():
    ev = ak.Array({"run": [1]})
    assert manager(TT).get_top_pt_weights(ev) is None
    with pytest.raises(Exception):
        manager(TT, strict=True).get_top_pt_weights(ev)


def test_yaml_and_configs():
    raw = yaml.safe_load(TABLE.read_text())
    assert raw["samples"] == ["TTto2L2Nu", "TTtoLNu2Q", "TTto4Q"] and raw["pt_max"] == 500.0
    for year in ("2022", "2022EE", "2023", "2024", "2025", "2026"):
        cfg = yaml.safe_load((REPO / "configs" / f"{year}.yaml").read_text())
        assert cfg["corrections"]["topPt"] == "data/corrections/top_pt.yaml"
    comb = yaml.safe_load((REPO / "configs" / "combine.yaml").read_text())["datacard"]["systematics"]["toppt"]
    assert comb["syst_suffix"] == "weight_toppt" and comb["processes"] == ["ttbar"]


def test_output_schema_has_the_branches():
    from darkbottomline import variables
    for name in ("weight_toppt", "weight_topptUP", "weight_topptDOWN"):
        assert any(name in str(getattr(variables, a)) for a in dir(variables) if a.isupper()), name


def test_weighted_total_events_includes_top_weight_for_ttbar_only():
    ev = ak.Array({"genWeight": [1.0, -2.0, 3.0],
                   "GenPart_pdgId": [[6, -6], [6, -6], [6, -6]], "GenPart_statusFlags": [[LAST, LAST]] * 3,
                   "GenPart_pt": [[100.0, 300.0], [200.0, 50.0], [400.0, 400.0]]})
    w = [np.sqrt(sf(100.0) * sf(300.0)), np.sqrt(sf(200.0) * sf(50.0)), np.sqrt(sf(400.0) * sf(400.0))]
    assert manager(TT).get_weighted_total_events(ev) == pytest.approx(w[0] - w[1] + w[2], rel=1e-12)
    assert manager("WtoLNu-2Jets_Bin-PTLNu-100_TuneCP5").get_weighted_total_events(ev) == pytest.approx(1.0)
    assert manager(TT, is_data=True).get_weighted_total_events(ev) == 1.0
