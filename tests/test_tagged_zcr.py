"""b-tagged Z(ll) CRs next to the untagged ones: event-number split of the untagged events, e/mu merge of the optional pair, and
rate parameters shared by the eras."""
import argparse

import awkward as ak
import numpy as np
import pytest
import uproot
import yaml

from darkbottomline.cli import _resolve_control_region_dirs, merge_emu
from darkbottomline.combine_inputs import merged_region_dir_for_role
from darkbottomline.combine_tools import CombineDatacardWriter
from darkbottomline.regions import Region

EDGES = np.array([250.0, 300.0, 400.0, 550.0, 1000.0])


def test_event_parity_divides_events_without_overlap():
    number = np.array([0, 1, 2, 4294816666, 4294816667, 9007199254740993], dtype=np.int64)    # last one: not exact as float64
    ev = ak.Array({"event": number, "njets": np.full(len(number), 2)})
    even, odd = (np.asarray(Region("t", {"cuts": {"Njets": "<=2", "EventParity": f"=={p}"}}).apply_cuts(ev, {})) for p in (0, 1))
    assert even.tolist() == [True, False, True, True, False, False]
    assert not np.any(even & odd) and np.all(even | odd)


def test_event_parity_needs_the_event_number():
    with pytest.raises(KeyError, match="EventParity"):
        Region("t", {"cuts": {"EventParity": "==0"}}).apply_cuts(ak.Array({"njets": [1, 2]}), {})


def _regions(tagged):
    cr = ["CR_Wmunu", "CR_Wenu", "CR_Zmumu", "CR_Zee"] + (["CR_ZmumuTag", "CR_ZeeTag"] if tagged else [])
    return {"1b": {"signal_region": "SR", "control_regions": cr}}


def test_tagged_pair_is_merged_only_when_the_config_uses_it(tmp_path):
    src = tmp_path / "in"; src.mkdir()
    for i, r in enumerate(["SR", "Wmunu", "Wenu", "Zmumu", "Zee", "ZmumuTag", "ZeeTag"]):
        with uproot.recreate(str(src / f"hist_1b_{r}_Recoil_log.root")) as f:
            f["DYto2LJets"] = (np.full(4, float(i)), EDGES)
    for tagged in (False, True):
        cfg = {"categories": ["1b"], "regions": _regions(tagged), "fit_variable": {"1b": "Recoil"}, "combine_emu": True, "eras": [{"year": 2024}],
               "datacard": {"systematics": {}}}
        path = tmp_path / f"c{tagged}.yaml"; path.write_text(yaml.safe_dump(cfg)); out = tmp_path / f"out{tagged}"
        merge_emu(argparse.Namespace(combine_config=str(path), input=str(src), output=str(out), category=None))
        made = {p.name for p in out.glob("*.root")}
        assert ("hist_1b_ZllTag_Recoil_log.root" in made) is tagged
        assert {"hist_1b_SR_Recoil_log.root", "hist_1b_Wlnu_Recoil_log.root", "hist_1b_Zll_Recoil_log.root"} <= made
        assert _resolve_control_region_dirs(cfg, "1b") == ["Wlnu", "Zll"] + (["ZllTag"] if tagged else [])
        if tagged:
            with uproot.open(str(out / "hist_1b_ZllTag_Recoil_log.root")) as f:
                assert f["DYto2LJets"].values().tolist() == [11.0] * 4
    assert merged_region_dir_for_role("2b", "CR_ZeeTag") == "ZllTag" and merged_region_dir_for_role("2b", "CR_Zee") == "Zll"


def _rate_lines(share, year, region_key, bin_name, is_sr):
    rp = {"wjets_1b_Wmunu": {"regions": ["1b:CR_Wmunu"], "processes": ["wjets"]}, "wjets_1b_Wenu": {"regions": ["1b:CR_Wenu"], "processes": ["wjets"]},
          "wjets_1b_Wlnu": {"regions": ["1b:CR_Wmunu"], "processes": ["wjets"], **({"share_years": True} if share else {})}}
    cfg = {"combine_emu": True, "output": {}, "advanced": {}, "regions_config": "",
           "datacard": {"rate_parameters": rp, "sr_rate_parameters": {"1b": [{"process": "wjets", "unmerged": ["wjets_1b_Wmunu", "wjets_1b_Wenu"], "merged": "wjets_1b_Wlnu"}]}}}
    lines = []; CombineDatacardWriter(cfg)._write_rate_params_block(lines, bin_name, region_key, bin_index=2, category="1b", is_sr=is_sr, year=year)
    return [l for l in lines if "rateParam" in l]


@pytest.mark.parametrize("share", [False, True])
def test_shared_rate_parameter_has_the_same_name_in_every_era(share):
    names = set()
    for year in ("2024", "2025", "2026"):
        for key, b, sr in (("1b:SR", "SR_bin2", True), ("1b:CR_Wmunu", "Wlnu_bin2", False)):
            l = _rate_lines(share, year, key, b, sr); assert len(l) == 1 and l[0].split()[2:4] == [b, "wjets"]; names.add(l[0].split()[0])
    assert names == ({"wjets_1b_Wlnu_bin2"} if share else {f"wjets_1b_Wlnu_{y}_bin2" for y in (2024, 2025, 2026)})


def test_tagged_cr_uses_the_rate_parameter_of_the_untagged_one():
    rp = {n: {"regions": r, "processes": ["dyjets"]} for n, r in (("zjets_1b_Zmumu", ["1b:CR_Zmumu", "1b:CR_ZmumuTag"]), ("zjets_1b_Zee", ["1b:CR_Zee", "1b:CR_ZeeTag"]),
                                                                  ("zjets_1b_Zll", ["1b:CR_Zmumu", "1b:CR_ZmumuTag"]))}
    cfg = {"combine_emu": True, "output": {}, "advanced": {}, "regions_config": "",
           "datacard": {"rate_parameters": rp, "sr_rate_parameters": {"1b": [{"process": "zjets", "unmerged": ["zjets_1b_Zmumu", "zjets_1b_Zee"], "merged": "zjets_1b_Zll"}]}}}
    w = CombineDatacardWriter(cfg)
    for role, b in (("CR_Zmumu", "Zll_bin1"), ("CR_ZmumuTag", "ZllTag_bin1")):
        lines = []; w._write_rate_params_block(lines, b, f"1b:{role}", bin_index=1, category="1b", is_sr=False, year="2025")
        assert [l.split()[:4] for l in lines if "rateParam" in l] == [["zjets_1b_Zll_2025_bin1", "rateParam", b, "dyjets"]]
