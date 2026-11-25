"""Tests for the EWK NLO correction of W+jets / Z+jets / DY (data/corrections/ewk_nlo.yaml)."""
import importlib.util
from pathlib import Path

import awkward as ak
import numpy as np
import pytest
import yaml

from darkbottomline.corrections import CorrectionManager

REPO = Path(__file__).resolve().parent.parent
TABLE = REPO / "data" / "corrections" / "ewk_nlo.yaml"
LAST = 1 << 13          # statusFlags bit 13: isLastCopy
FIRST = 1 << 12         # bit 12: isFirstCopy
RUN2_FILE = Path("/home/ptiwari/data/run2/ExoPieUtils/scalefactortools/EWKfactory_2018.py")


def manager(sample_name, is_data=False, strict=False):
    cfg = {"corrections": {"ewkNLO": str(TABLE), "strict": strict},
           "data": {"is_data": is_data, "sample_name": sample_name}}
    return CorrectionManager(cfg)


def events_flat(pdg, flags, pt):
    return ak.Array({"GenPart_pdgId": pdg, "GenPart_statusFlags": flags, "GenPart_pt": pt})


def test_table_is_consistent():
    raw = yaml.safe_load(TABLE.read_text())
    n = len(raw["edges"])
    assert n == 23 and len(raw["w"]) == n + 1 and len(raw["z"]) == n + 1
    assert raw["edges"] == sorted(raw["edges"])
    for kind in ("w", "z"):
        v = raw[kind]
        assert all(a > b for a, b in zip(v, v[1:])), f"{kind} table must fall with pT"
        assert 0.7 < min(v) < max(v) < 1.0
    assert "syst" not in raw
    assert raw["samples"] == {"w": ["WtoLNu"], "z": ["DYto2L", "Zto2Nu"]}


@pytest.mark.skipif(not RUN2_FILE.exists(), reason="Run2 EWKfactory not available")
def test_matches_run2_functions_on_a_dense_grid():
    spec = importlib.util.spec_from_file_location("run2_ewk", RUN2_FILE)
    run2 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run2)
    for sample, fn in (("WtoLNu-2Jets_x", run2.getEWKW), ("Zto2Nu-2Jets_x", run2.getEWKZ), ("DYto2L-2Jets_x", run2.getEWKZ)):
        kind = "w" if sample.startswith("W") else "z"
        grid = np.concatenate([np.arange(0.0, 3000.0, 3.7), [169.999, 170.0, 1159.999, 1160.0]])
        ev = events_flat([[24 if kind == "w" else 23]] * len(grid), [[LAST]] * len(grid), [[p] for p in grid])
        got = manager(sample).get_ewk_weights(ev)["central"]
        assert got == pytest.approx([fn(p) for p in grid], rel=1e-12)


def test_bin_edges_and_values():
    raw = yaml.safe_load(TABLE.read_text())
    pts = [0.0, 169.9, 170.0, 199.9, 200.0, 1159.9, 1160.0, 5000.0]
    ev = events_flat([[23]] * len(pts), [[LAST]] * len(pts), [[p] for p in pts])
    got = manager("DYto2L-2Jets_Bin-MLL-50-PTLL-100_TuneCP5_13p6TeV_amcatnloFXFX-pythia8").get_ewk_weights(ev)["central"]
    z = raw["z"]
    assert got.tolist() == [z[0], z[0], z[1], z[1], z[2], z[22], z[23], z[23]]   # a value on an edge belongs to the upper bin


def test_w_uses_the_w_table_and_z_the_z_table():
    raw = yaml.safe_load(TABLE.read_text())
    ev = events_flat([[24]], [[LAST]], [[250.0]])                                # bin [230, 260)
    assert manager("WtoLNu-2Jets_Bin-PTLNu-100").get_ewk_weights(ev)["central"][0] == raw["w"][3]
    ev = events_flat([[23]], [[LAST]], [[250.0]])
    assert manager("Zto2Nu-2Jets_Bin-PTNuNu-100").get_ewk_weights(ev)["central"][0] == raw["z"][3]
    assert manager("DYto2L-2Jets_Bin-MLL-50-PTLL-100").get_ewk_weights(ev)["central"][0] == raw["z"][3]


def test_boson_selection():
    # event 0: first copy (ignored) + last copy of the Z; event 1: negative W (|pdgId| == 24) and a Z that a W sample ignores;
    # event 2: two Ws -> the first last-copy one; event 3: no boson; event 4: only a first copy -> no boson
    pdg = [[23, 23, 11], [-24, 23], [24, 24], [11, -11], [23]]
    flags = [[FIRST, LAST, LAST], [LAST, LAST], [LAST, LAST], [LAST, LAST], [FIRST]]
    pt = [[500.0, 600.0, 50.0], [300.0, 900.0], [250.0, 700.0], [100.0, 100.0], [400.0]]
    ev = events_flat(pdg, flags, pt)
    raw = yaml.safe_load(TABLE.read_text())
    z = manager("DYto2L-2Jets_x").get_ewk_weights(ev)["central"]
    assert z[0] == raw["z"][int(np.digitize(600.0, raw["edges"]))]               # the last copy, not the first copy
    assert z[1] == raw["z"][int(np.digitize(900.0, raw["edges"]))]
    assert z[2] == z[3] == z[4] == 1.0                                           # no Z last copy -> 1.0
    w = manager("WtoLNu-2Jets_x").get_ewk_weights(ev)["central"]
    assert w[1] == raw["w"][int(np.digitize(300.0, raw["edges"]))]
    assert w[2] == raw["w"][int(np.digitize(250.0, raw["edges"]))]               # the first of the two Ws
    assert w[0] == w[3] == w[4] == 1.0


def test_nanoevents_record_form_gives_the_same_result():
    pdg, flags, pt = [[23, 11], [23]], [[LAST, LAST], [LAST]], [[400.0, 10.0], [100.0]]
    flat = manager("DYto2L-2Jets_x").get_ewk_weights(events_flat(pdg, flags, pt))
    rec = ak.Array({"GenPart": ak.zip({"pdgId": pdg, "statusFlags": flags, "pt": pt})})
    assert manager("DYto2L-2Jets_x").get_ewk_weights(rec)["central"].tolist() == flat["central"].tolist()


def test_up_and_down_are_plus_minus_100_percent_of_the_correction():
    ev = events_flat([[23], []], [[LAST], []], [[400.0], []])
    out = manager("DYto2L-2Jets_x").get_ewk_weights(ev)
    assert out["down"].tolist() == [1.0, 1.0]                                     # correction switched off
    assert out["up"].tolist() == pytest.approx((2 * out["central"] - 1).tolist())
    assert out["up"][0] < out["central"][0] < out["down"][0]
    assert out["up"][0] - out["central"][0] == pytest.approx(out["central"][0] - out["down"][0])
    assert out["central"][1] == out["up"][1] == out["down"][1] == 1.0             # no boson: nothing to vary


@pytest.mark.parametrize("name", [
    "WW_TuneCP5_13p6TeV_pythia8", "WZ_TuneCP5_13p6TeV_pythia8", "WminusH-WtoLNu-Hto2B_Par-M-125_TuneCP5_13p6TeV_powhegMINLO-pythia8",
    "TbarWplustoLNu2Q_TuneCP5_13p6TeV_powheg-pythia8", "TTto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8",
    "GluGluZH-Zto2Nu-Hto2B_Par-M-125_TuneCP5_13p6TeV_powheg-pythia8", "BBDM-2HDMa-5f_TuneCP5_13p6TeV_madgraph-pythia8",
    "QCD_Bin-PT-120to170_Fil-MuEnriched_TuneCP5_13p6TeV_pythia8", "JetMET0-Run2024C-MINIv6NANOv15-v1", "", None,
])
def test_other_samples_are_not_corrected(name):
    ev = events_flat([[23, 24]], [[LAST, LAST]], [[500.0, 500.0]])
    assert manager(name).get_ewk_weights(ev) is None


def test_data_is_never_corrected():
    ev = events_flat([[23]], [[LAST]], [[500.0]])
    assert manager("DYto2L-2Jets_x", is_data=True).get_ewk_weights(ev) is None


def test_missing_genpart_branches_fall_back_to_none_or_raise_when_strict():
    ev = ak.Array({"genWeight": [1.0, 1.0]})
    assert manager("DYto2L-2Jets_x").get_ewk_weights(ev) is None
    with pytest.raises(RuntimeError):
        manager("DYto2L-2Jets_x", strict=True).get_ewk_weights(ev)


def test_not_configured_means_no_correction():
    cm = CorrectionManager({"corrections": {}, "data": {"sample_name": "DYto2L-2Jets_x"}})
    assert cm.get_ewk_weights(events_flat([[23]], [[LAST]], [[500.0]])) is None


def test_output_schema_has_the_ewk_branches():
    from darkbottomline import variables as v
    for name in ("weight_ewk", "weight_ewkUP", "weight_ewkDOWN"):
        assert name in v._SCALAR_BRANCHES and v._SCALAR_BRANCHES[name] == np.float32


def test_sample_name_from_input():
    from darkbottomline.cli import _sample_name_from_input as f
    uuid = "56c23f48-e7fd-4c82-ba72-15aa5566abcd"
    assert f([f"/x/DYto2L-2Jets_Bin-MLL-50-PTLL-100_TuneCP5_13p6TeV_amcatnloFXFX-pythia8-{uuid}.root"]).startswith("DYto2L-2Jets")
    assert f(["data/samplelist/2024/WtoLNu-2Jets_Bin-PTLNu-100_TuneCP5_13p6TeV_amcatnloFXFX-pythia8.txt"]).startswith("WtoLNu")
    assert f(["a/WtoLNu-2Jets_Bin-PTLNu-100_x.root", "a/WtoLNu-2Jets_Bin-PTLNu-200_x.root"]).startswith("WtoLNu")
    assert f(["a/WtoLNu-2Jets_x.root", "a/DYto2L-2Jets_x.root"]) is None     # mixed samples: never corrected by accident
    assert f([]) is None


def test_combine_yaml_has_the_ewk_shape_systematic():
    cfg = yaml.safe_load((REPO / "configs" / "combine.yaml").read_text())
    ewk = cfg["datacard"]["systematics"]["ewk"]
    assert ewk["type"] == "shape" and ewk["syst_suffix"] == "weight_ewk"
    assert ewk["processes"] == ["wjets", "zjets", "dyjets"]


@pytest.mark.parametrize("year", ["2022", "2022EE", "2023", "2024", "2025", "2026"])
def test_every_year_config_points_to_the_table(year):
    cfg = yaml.safe_load((REPO / "configs" / f"{year}.yaml").read_text())
    assert cfg["corrections"]["ewkNLO"] == "data/corrections/ewk_nlo.yaml"


def test_lhe_vpt_fallback_only_for_events_without_a_gen_boson(tmp_path):
    raw = yaml.safe_load(TABLE.read_text())
    raw["lhe_vpt_fallback"] = True
    alt = tmp_path / "ewk.yaml"
    alt.write_text(yaml.safe_dump(raw))
    ev = ak.Array({"GenPart_pdgId": [[23], [11, -11], [11, -11]], "GenPart_statusFlags": [[LAST], [LAST, LAST], [LAST, LAST]],
                   "GenPart_pt": [[300.0], [50.0, 50.0], [50.0, 50.0]], "LHE_Vpt": [900.0, 400.0, 0.0]})
    cfg = {"corrections": {"ewkNLO": str(alt)}, "data": {"is_data": False, "sample_name": "DYto2L-2Jets_x"}}
    got = CorrectionManager(cfg).get_ewk_weights(ev)["central"]
    z, edges = raw["z"], raw["edges"]
    assert got[0] == z[int(np.digitize(300.0, edges))]        # the gen boson wins over LHE_Vpt
    assert got[1] == z[int(np.digitize(400.0, edges))]        # no boson: LHE_Vpt
    assert got[2] == 1.0                                      # no boson and LHE_Vpt == 0
    assert manager("DYto2L-2Jets_x").get_ewk_weights(ev)["central"][1] == 1.0   # default (recipe): off


def test_sample_name_from_a_grid_url_is_the_dataset_not_the_uuid():
    """Regression: on Condor the input is root://.../store/mc/<era>/<dataset>/NANOAODSIM/.../<uuid>.root, whose stem is only a UUID.
    The sample name was then the UUID, no prefix matched and the EWK / top pT weights were silently 1 for every sample."""
    from darkbottomline.cli import _sample_name_from_input as f
    ds = "WtoLNu-2Jets_Bin-PTLNu-100_TuneCP5_13p6TeV_amcatnloFXFX-pythia8"
    url = f"root://cms-xrd-global.cern.ch//store/mc/RunIII2024Summer24NanoAODv15/{ds}/NANOAODSIM/150X_mcRun3_2024_realistic_v2-v3/120000/04093b4c-6175-4d28-bcf8-83595031aa4c.root"
    assert f([url]) == ds
    assert f([f"/eos/cms/store/mc/x/{ds}/NANOAODSIM/y/z/0e9fcb8e-7c3a-4c2e-9d11-2c55a1f3d2aa.root"]) == ds
    assert f(["root://h//store/data/Run2024C/JetMET0/NANOAOD/v1/1/04093b4c-6175-4d28-bcf8-83595031aa4c.root"]) == "JetMET0"


def test_bare_uuid_file_name_gives_no_sample_name():
    from darkbottomline.cli import _sample_name_from_input as f
    assert f(["/data/04093b4c-6175-4d28-bcf8-83595031aa4c.root"]) is None


def test_explicit_sample_name_wins_and_accepts_a_samplelist_name():
    from darkbottomline.cli import _sample_name_from_input as f
    assert f(["/data/04093b4c-6175-4d28-bcf8-83595031aa4c.root"], "DYto2L-2Jets_Bin-MLL-50-PTLL-100_x") == "DYto2L-2Jets_Bin-MLL-50-PTLL-100_x"
    assert f(["whatever.root"], "data/samplelist/2024/TTto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8.txt".split("/")[-1]) == "TTto2L2Nu_TuneCP5_13p6TeV_powheg-pythia8"


def test_mc_without_a_sample_name_warns_once_and_raises_when_strict(caplog):
    import logging
    ev = events_flat([[23]], [[LAST]], [[500.0]])
    cm = manager(None)
    with caplog.at_level(logging.WARNING):
        assert cm.get_ewk_weights(ev) is None
        assert cm.get_ewk_weights(ev) is None
    assert sum("without a sample name" in r.message for r in caplog.records) == 1
    with pytest.raises(RuntimeError):
        manager(None, strict=True).get_ewk_weights(ev)
