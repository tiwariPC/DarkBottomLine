#!/usr/bin/env python3
"""
B-tag (UParT, 2024) MC-truth tagging-efficiency SLIMMER.

Usage (single file):
    python scripts/btag/btag_efficiency_slimmer.py \
        --config configs/2024.yaml \
        --input /path/to/one_nanoaod_file.root \
        --output outputs/btageff/2024/sample_0.root \
        [--max-events 500000] [--selection analysis|loose] [--process-group ttbar]

    # Or batch several files into ONE output (sums raw counts in-process, same
    # rule as the maker's hadd-equivalent stage — never sums an already-divided
    # efficiency). Used by condorJobs/btag-efficiency/ to give each Condor job
    # a BATCH-sized slice instead of one job per input file:
    python scripts/btag/btag_efficiency_slimmer.py \
        --config configs/2024.yaml \
        --inputs /path/to/slice.txt \
        --output outputs/btageff/2024/sample_0.root \
        [--max-events 500000]

    # Then, once all per-job outputs exist, run stage 2:
    #   python scripts/btag/btag_efficiency_maker.py \
    #       --inputs "outputs/btageff/2024/*.root" \
    #       --output outputs/btageff/2024/heavyflavor_efficiency_maps.root
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Any, Dict, List, Optional, Tuple

import awkward as ak
import numpy as np
import uproot
import yaml

# `darkbottomline` (analysis selection mode) is imported from the repo root, wherever the script is started
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

# Only branches under these prefixes (plus SCALAR_BRANCHES) are read from the
# file — same optimisation as scripts/met_trigger/met_trigger_efficiency.py::load_events.
BRANCH_PREFIXES = (
    "Muon_", "Electron_", "Jet_", "PuppiMET_", "PFMET_", "MET_",
)
SCALAR_BRANCHES = ("event",)

# --selection analysis reads (almost) every branch the analysis needs for objects, JEC and the
# event selection; only these heavy, never-used branch groups are dropped.
EXCLUDED_PREFIXES = (
    "PFCand_", "JetPFCand_", "FatJetPFCand_", "JetSVs_", "FatJetSVs_", "SV_", "TrigObj_", "L1_",
    "IsoTrack_", "LowPtElectron_", "OtherPV_", "SubJet_", "boostedTau_", "SoftActivityJet", "GenVisTau_",
    "GenIsolatedPhoton_", "GenDressedLepton_", "GenJetAK8_", "SubGenJetAK8_", "Proton_", "FsrPhoton_",
    "HLTriggerFirstPath", "HLTriggerFinalPath", "CorrT1METJet_", "DeepMETResolutionTune_", "DeepMETResponseTune_",
)

# (eta, pt) binning for the efficiency-map TH2Ds: 6 signed eta bins (as the real
# Run2 production efficiency maps, bTagEffs_{2016,2017,2018}.root) and the BTV
# recommended pT bins below. Not the old bEff_Slimmer.py script's own finer
# hardcoded constants (those were never actually used for the production
# output on disk). Using the same binning for both slimmer (fill) and maker
# (output) means the maker's rebin step is a trivial 1:1 pass-through, no
# risk of the coarse-source/fine-output mismatch that silently dropped bins
# when the two grids differed.
ETA_EDGES = np.array([-2.5, -1.5, -0.5, 0.0, 0.5, 1.5, 2.5])  # 6 bins, signed
# pT binning: BTV recommendation (same bins as the SF derivation), 9 bins.
PT_EDGES = np.array([20., 30., 50., 70., 100., 140., 200., 300., 600., 1000.])

FLAVOR_LABELS = {5: "b", 4: "c", 0: "light"}

# config key -> output-histogram-name suffix, one per b-tag working point.
# XT (score_xtight) since 2026-12-23: the maps feed sf_wp "XT" (CorrectionManager._EFF_MAP_WP_SUFFIX).
WORKING_POINTS = {"score_loose": "lwp", "score": "mwp", "score_tight": "twp", "score_xtight": "xtwp"}


# ---------------------------------------------------------------------------
# Object building + selection (inlined, adapted from
# scripts/met_trigger/met_trigger_efficiency.py; darkbottomline/objects.py conventions
# for config keys/thresholds)
# ---------------------------------------------------------------------------

def build_muon_collection(events: ak.Array) -> ak.Array:
    """Zip the muon collection from flat branches (kinematics + ID + iso)."""
    fields = {
        "pt": events["Muon_pt"],
        "eta": events["Muon_eta"],
        "phi": events["Muon_phi"],
    }
    return ak.zip(fields)


def build_electron_collection(events: ak.Array) -> ak.Array:
    """Zip the electron collection from flat branches (kinematics only)."""
    return ak.zip({
        "pt": events["Electron_pt"],
        "eta": events["Electron_eta"],
        "phi": events["Electron_phi"],
    })


def select_muons(events: ak.Array, config: Dict[str, Any], wp: str = "loose") -> ak.Array:
    """Per-muon boolean mask. wp='loose' uses pt_min_loose + looseId, 'tight' uses
    pt_min + tightId. Isolation: pfIsoId >= iso_wp_{loose,tight}."""
    pt_min = config["pt_min_loose"] if wp == "loose" else config["pt_min"]
    pt_mask = events["Muon_pt"] > pt_min
    eta_mask = abs(events["Muon_eta"]) < config["eta_max"]
    iso_wp = config["iso_wp_loose"] if wp == "loose" else config["iso_wp_tight"]
    iso_mask = events["Muon_pfIsoId"] >= iso_wp
    id_mask = (events["Muon_looseId"] == 1) if wp == "loose" else (events["Muon_tightId"] == 1)
    return pt_mask & eta_mask & id_mask & iso_mask


def select_electrons(events: ak.Array, config: Dict[str, Any], wp: str = "loose") -> ak.Array:
    """Per-electron boolean mask. cutBased ID + mvaIso WP, with the ECAL
    barrel-endcap gap (1.4442<|eta|<1.566) excluded."""
    ele_eta = events["Electron_eta"]
    pt_min = config["pt_min_loose"] if wp == "loose" else config["pt_min"]
    pt_mask = events["Electron_pt"] > pt_min
    eta_mask = abs(ele_eta) < config["eta_max"]
    in_gap = (abs(ele_eta) > 1.4442) & (abs(ele_eta) < 1.566)
    gap_veto_mask = ~in_gap
    if wp == "loose":
        id_wp = config["id_wp_loose"]
        iso_mask = events["Electron_mvaIso_WP90"] == 1
    else:
        id_wp = config["id_wp_tight"]
        iso_mask = events["Electron_mvaIso_WP80"] == 1
    id_mask = events["Electron_cutBased"] >= id_wp
    return pt_mask & eta_mask & gap_veto_mask & id_mask & iso_mask


def pass_triggers(events: ak.Array, trigger_paths: List[str]) -> ak.Array:
    """OR of the given HLT paths (per-event bool). Empty/absent -> all True/skip."""
    if not trigger_paths:
        return ak.ones_like(events["event"], dtype=bool)
    present = [t for t in trigger_paths if t in events.fields]
    mask = ak.zeros_like(events["event"], dtype=bool)
    for t in present:
        mask = mask | events[t]
    return mask


def pass_met_filters(events: ak.Array, filter_names: List[str]) -> ak.Array:
    """AND of the given MET noise filters (per-event bool). Absent filters skipped."""
    if not filter_names:
        return ak.ones_like(events["event"], dtype=bool)
    mask = ak.ones_like(events["event"], dtype=bool)
    for f in filter_names:
        if f in events.fields:
            mask = mask & events[f]
    return mask


def _met_pt_phi(events: ak.Array) -> Tuple[ak.Array, ak.Array]:
    """MET (pt, phi) with the PuppiMET -> PFMET -> MET fallback."""
    def _get(*cands: str) -> ak.Array:
        for v in cands:
            if v in events.fields:
                return events[v]
        raise KeyError(f"No MET branch found among {cands}")
    return (_get("PuppiMET_pt", "PFMET_pt", "MET_pt"),
            _get("PuppiMET_phi", "PFMET_phi", "MET_phi"))


def calculate_recoil(events: ak.Array, leptons: ak.Array) -> Tuple[np.ndarray, np.ndarray]:
    """
    Hadronic recoil (pt, phi): |-(MET_vec + sum lepton pT_vec)|, matching the
    framework's recoil convention (darkbottomline/objects.py::calculate_recoil).
    `leptons` must be a single jagged collection with .pt/.phi (muons+electrons
    concatenated by the caller).
    """
    met_pt, met_phi = _met_pt_phi(events)
    lep_px = ak.sum(leptons.pt * np.cos(leptons.phi), axis=1)
    lep_py = ak.sum(leptons.pt * np.sin(leptons.phi), axis=1)
    rx = -(met_pt * np.cos(met_phi) + lep_px)
    ry = -(met_pt * np.sin(met_phi) + lep_py)
    return (ak.to_numpy(np.sqrt(rx ** 2 + ry ** 2)),
            ak.to_numpy(np.arctan2(ry, rx)))


def _clean_jet_mask(jet_eta: ak.Array, jet_phi: ak.Array, leptons: ak.Array,
                    dr_min: float) -> ak.Array:
    """Per-jet bool: True if the jet is >= dr_min from every lepton in `leptons`
    (jets in events with zero leptons pass automatically)."""
    jeta, leta = ak.unzip(ak.cartesian([jet_eta, leptons.eta], nested=True))
    jphi, lphi = ak.unzip(ak.cartesian([jet_phi, leptons.phi], nested=True))
    dphi = np.arctan2(np.sin(jphi - lphi), np.cos(jphi - lphi))
    dr = np.sqrt((jeta - leta) ** 2 + dphi ** 2)
    min_dr = ak.fill_none(ak.min(dr, axis=-1), np.inf)
    return min_dr > dr_min


def jet_selection_mask(events: ak.Array, jet_cfg: Dict[str, Any],
                       leptons: ak.Array, dr_min: float) -> ak.Array:
    """Per-jet bool: pt > pt_min, |eta| < eta_max, cleaned (dR) against
    muons+electrons. No jet-ID cut (puId branch absent in NanoAOD v12+, same
    as darkbottomline/objects.py::select_jets)."""
    pt_ok = events["Jet_pt"] > jet_cfg["pt_min"]
    eta_ok = abs(events["Jet_eta"]) < jet_cfg["eta_max"]
    clean_ok = _clean_jet_mask(events["Jet_eta"], events["Jet_phi"], leptons, dr_min)
    return pt_ok & eta_ok & clean_ok


# ---------------------------------------------------------------------------
# Config + I/O
# ---------------------------------------------------------------------------

def load_config(path: str) -> Dict[str, Any]:
    """Load a year YAML. Missing keys are surfaced loudly downstream (no defaults)."""
    with open(path) as f:
        return yaml.safe_load(f)


def load_events(tfile: "uproot.ReadOnlyDirectory", max_events, selection: str = "loose") -> ak.Array:
    """Read only the flat NanoAOD branches this script needs. `selection="analysis"` reads every branch the
    analysis chain can use (all but the EXCLUDED_PREFIXES groups) so the framework's own object building and
    event selection run on it; "loose" reads the few prefixes of the old preselection."""
    tree = tfile["Events"]
    if selection == "analysis":
        return tree.arrays(filter_name=lambda b: not b.startswith(EXCLUDED_PREFIXES), entry_stop=max_events)
    available = set(tree.keys())
    wanted = [b for b in SCALAR_BRANCHES if b in available]
    wanted += [b for b in available if any(b.startswith(p) for p in BRANCH_PREFIXES)]
    wanted += [b for b in available if b.startswith("HLT_")]
    wanted += [b for b in available if b.startswith("Flag_")]
    return tree.arrays(wanted, entry_stop=max_events)


# ---------------------------------------------------------------------------
# Main fill logic
# ---------------------------------------------------------------------------

def select_jets_analysis(events: ak.Array, config: Dict[str, Any], corrections: Any
                         ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Jets (pt, eta, hadronFlavour, discriminant) after the ANALYSIS event selection, with no b-tag selection.

    Runs the framework's own chain: build_objects (object selection, JEC pt, jet ID, lepton cleaning) then
    apply_selection (triggers, noise filters, lepton/tau/photon/jet multiplicity, recoil, leading-jet pT, Δφ(jet,MET),
    MET quality). None of these cuts looks at the b-tag, so the sample is the analysis selection before any b-tag
    category cut, as the BTV recommendation asks for the efficiency derivation."""
    from darkbottomline.objects import build_objects
    from darkbottomline.selections import apply_selection

    objects = build_objects(events, config, corrections=corrections)
    sel_events, sel_objects, cutflow = apply_selection(events, objects, config)
    jets = sel_objects["jets"]
    print(f"  analysis selection: {cutflow.get('Total', 0)} events -> {len(sel_events)} events, "
          f"{int(ak.sum(ak.num(jets, axis=1)))} jets")
    return (ak.to_numpy(ak.flatten(jets.pt)), ak.to_numpy(ak.flatten(jets.eta)),
            ak.to_numpy(ak.flatten(jets.hadronFlavour)), ak.to_numpy(ak.flatten(jets.btagScore)))


def iterate_events(tfile: "uproot.ReadOnlyDirectory", max_events, selection: str, step_size: int):
    """Events in chunks of step_size (up to max_events in total), read like load_events."""
    tree = tfile["Events"]
    total = tree.num_entries if max_events is None else min(max_events, tree.num_entries)
    for start in range(0, total, step_size):
        stop = min(start + step_size, total)
        if selection == "analysis":
            yield tree.arrays(filter_name=lambda b: not b.startswith(EXCLUDED_PREFIXES),
                              entry_start=start, entry_stop=stop)
        else:
            available = set(tree.keys())
            wanted = [b for b in SCALAR_BRANCHES if b in available]
            wanted += [b for b in available if b.startswith(BRANCH_PREFIXES + ("HLT_", "Flag_"))]
            yield tree.arrays(wanted, entry_start=start, entry_stop=stop)


def fill_slimmer_histograms(events: ak.Array, config: Dict[str, Any], selection: str = "loose",
                            corrections: Any = None) -> Dict[str, np.ndarray]:
    """Build the 27 (eta, pt) 2D COUNT histograms (per flavor b/c/light: 1
    denominator + pass/fail x 4 working points L/M/T/XT) as plain numpy arrays,
    from one file's worth of preselected+cleaned jets.
    Additive counts only — no division into an efficiency ratio (see module
    docstring: that's a separate stage-2 step, run once after hadd-ing every
    per-file output together)."""
    muon_cfg = config["objects"]["muons"]
    ele_cfg = config["objects"]["electrons"]
    jet_cfg = config["objects"]["jets"]
    btag_cfg = config["btagging"]
    dr_jet = config["cleaning"]["dr_jet"]

    if "Jet_hadronFlavour" not in events.fields:
        raise KeyError(
            "Jet_hadronFlavour absent — this script is MC-only "
            "(efficiency maps are not meaningful on data)."
        )
    if selection == "analysis":
        jet_pt, jet_eta, jet_flavor, jet_score = select_jets_analysis(events, config, corrections)
        return _fill_from_jets(jet_eta, jet_pt, jet_flavor, jet_score, btag_cfg)

    # Noise filters (event-level QC; loud is unnecessary here, just skip absent).
    filter_mask = pass_met_filters(events, config.get("noise_filters", []))

    # Loose lepton veto/cleaning collections.
    muons = build_muon_collection(events)
    loose_mu_mask = select_muons(events, muon_cfg, wp="loose")
    loose_muons = muons[loose_mu_mask]

    electrons = build_electron_collection(events)
    loose_ele_mask = select_electrons(events, ele_cfg, wp="loose")
    loose_electrons = electrons[loose_ele_mask]

    loose_leptons = ak.concatenate([loose_muons, loose_electrons], axis=1)

    # Loose "any CR/SR-like" preselection: MET>100 or recoil>200. This is a
    # denominator-enrichment gate (matches the old Run2 script's intent), not
    # the analysis's actual region cuts.
    met_pt, _ = _met_pt_phi(events)
    recoil_pt, _ = calculate_recoil(events, loose_leptons)
    preselected = filter_mask & ((ak.to_numpy(met_pt) > 100.0) | (recoil_pt > 200.0))

    # Cleaned jets passing the preselection gate.
    jet_ok = jet_selection_mask(events, jet_cfg, loose_leptons, dr_jet)
    jet_ok = jet_ok & preselected

    jet_eta = ak.flatten(events["Jet_eta"][jet_ok])
    jet_pt = ak.flatten(events["Jet_pt"][jet_ok])
    jet_flavor = ak.flatten(events["Jet_hadronFlavour"][jet_ok])
    jet_score = ak.flatten(events[btag_cfg["branch"]][jet_ok])

    return _fill_from_jets(ak.to_numpy(jet_eta), ak.to_numpy(jet_pt), ak.to_numpy(jet_flavor),
                           ak.to_numpy(jet_score), btag_cfg)


def _fill_from_jets(jet_eta: np.ndarray, jet_pt: np.ndarray, jet_flavor: np.ndarray, jet_score: np.ndarray,
                    btag_cfg: Dict[str, Any]) -> Dict[str, np.ndarray]:
    """The count histograms (per flavor: denominator and pass/fail at every working point) of a jet list."""
    hists: Dict[str, np.ndarray] = {}
    for flav_val, label in FLAVOR_LABELS.items():
        if flav_val == 0:
            in_flavor = (jet_flavor != 4) & (jet_flavor != 5)
        else:
            in_flavor = jet_flavor == flav_val

        # Denominator (all truth jets of this flavor passing preselection) is
        # shared across working points; only pass/fail differ per WP.
        den, _, _ = np.histogram2d(
            jet_eta[in_flavor], jet_pt[in_flavor], bins=[ETA_EDGES, PT_EDGES]
        )
        hists[f"hist_{label}_efficiency_denominator"] = den

        for wp_key, wp_suffix in WORKING_POINTS.items():
            is_tagged = jet_score > btag_cfg[wp_key]
            pass_, _, _ = np.histogram2d(
                jet_eta[in_flavor & is_tagged], jet_pt[in_flavor & is_tagged],
                bins=[ETA_EDGES, PT_EDGES],
            )
            fail = den - pass_

            hists[f"hist_{label}_efficiency_pass_{wp_suffix}"] = pass_
            hists[f"hist_{label}_efficiency_fail_{wp_suffix}"] = fail

    return hists


def write_histograms(output_path: str, hists: Dict[str, np.ndarray]) -> None:
    with uproot.recreate(output_path) as rf:
        for name, values in hists.items():
            rf[name] = (values, ETA_EDGES, PT_EDGES)


def _add_hists(total: Dict[str, np.ndarray], hists: Dict[str, np.ndarray]) -> None:
    """In-place accumulate `hists` (one file's counts) into `total` (running sum
    across a --inputs batch). Same raw-counts-only rule as the maker's hadd-
    equivalent stage: never sum/average an already-divided efficiency."""
    for k, v in hists.items():
        if k in total:
            total[k] += v
        else:
            total[k] = v.copy()


def infer_process_group(path: str, groups_cfg: Optional[Dict[str, Any]]) -> Optional[str]:
    """Process group of an input file: the first group of config `btagging.efficiency_groups` (group -> sample-name
    prefixes) with a prefix matching the file name or any directory of its path (/store/mc/.../<sample>/NANOAODSIM/...)."""
    if not groups_cfg:
        return None
    parts = [os.path.basename(path)] + [d for d in path.split("/") if d]
    for group, prefixes in groups_cfg.items():
        if any(part.startswith(str(prefix)) for part in parts for prefix in (prefixes or [])):
            return str(group)
    return None


def add_group_copies(hists: Dict[str, np.ndarray], group: Optional[str]) -> Dict[str, np.ndarray]:
    """The inclusive count histograms plus, when the file has a process group, a copy of each under `<name>__<group>`
    (the maker sums the groups separately and writes one map per group next to the inclusive one)."""
    if not group:
        return hists
    out = dict(hists)
    for name, values in hists.items():
        out[f"{name}__{group}"] = values.copy()
    return out


def process_one_file(path: str, config: Dict[str, Any], max_events, selection: str = "loose",
                     process_group: Optional[str] = None, corrections: Any = None,
                     step_size: int = 50000) -> Dict[str, np.ndarray]:
    group = process_group or infer_process_group(path, config["btagging"].get("efficiency_groups"))
    if selection == "analysis":
        # the framework selection treats fastsim signal (no HLT branches) and names the sample like the analysis run
        config = {**config, "data": {**config.get("data", {}), "is_signal": group == "signal", "is_data": False,
                                     "sample_name": os.path.basename(path)}}
    total: Dict[str, np.ndarray] = {}
    n_events = 0
    with uproot.open(path) as tfile:
        # chunked: the counts are additive, and the analysis selection reads many branches (memory)
        for events in iterate_events(tfile, max_events, selection, step_size):
            n_events += len(events)
            _add_hists(total, fill_slimmer_histograms(events, config, selection, corrections))
    print(f"Loaded {n_events} events from {path} (process group: {group or 'none (inclusive only)'})")
    return add_group_copies(total, group)


def read_file_list(txt_path: str) -> List[str]:
    """Parse a samplelist-style .txt: one ROOT path per line, '#' comments and
    blank lines skipped — same convention as data/samplelist/*.txt."""
    files = []
    with open(txt_path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                files.append(line)
    return files


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="Year YAML, e.g. configs/2024.yaml")
    input_group = parser.add_mutually_exclusive_group(required=True)
    input_group.add_argument("--input", help="Single NanoAOD ROOT file (local or xrootd)")
    input_group.add_argument("--inputs", help="Text file listing multiple NanoAOD ROOT "
                              "files, one per line (batches a Condor job's file slice "
                              "into ONE output — see condorJobs/btag-efficiency/)")
    parser.add_argument("--output", required=True, help="Output ROOT file path")
    parser.add_argument("--max-events", type=int, default=None,
                        help="Per-file cap (applied to each file individually, not "
                        "the batch total)")
    parser.add_argument("--selection", choices=("analysis", "loose"), default="analysis",
                        help="Jets entering the efficiency. analysis (default): jets of the events passing the full "
                        "analysis event selection (framework build_objects + apply_selection: triggers, filters, "
                        "multiplicities, recoil, jet cuts, Δφ, MET quality) with NO b-tag selection (BTV "
                        "recommendation). loose: old preselection (MET>100 or recoil>200, cleaned jets).")
    parser.add_argument("--step-size", type=int, default=50000,
                        help="Events per chunk read from each file (memory); the counts are additive")
    parser.add_argument("--process-group", default=None,
                        help="Process group of ALL the inputs (e.g. ttbar), overriding the inference from the file names "
                        "with config btagging.efficiency_groups. The maps are written per group next to the inclusive one.")
    args = parser.parse_args()

    config = load_config(args.config)
    corrections = None
    if args.selection == "analysis":
        from darkbottomline.corrections import CorrectionManager
        corrections = CorrectionManager(config)
    kw = dict(selection=args.selection, process_group=args.process_group, corrections=corrections,
              step_size=args.step_size)

    if args.input:
        hists = process_one_file(args.input, config, args.max_events, **kw)
    else:
        files = read_file_list(args.inputs)
        if not files:
            raise ValueError(f"No files listed in {args.inputs}")
        print(f"Processing {len(files)} file(s) from {args.inputs}")
        total: Dict[str, np.ndarray] = {}
        failed: List[str] = []
        for path in files:
            try:
                hists = process_one_file(path, config, args.max_events, **kw)
            except Exception as e:
                print(f"WARNING: skipping unreadable file {path}: {e}")
                failed.append(path)
                continue
            _add_hists(total, hists)
        if not total:
            raise RuntimeError(f"All {len(files)} file(s) failed to process — see warnings above")
        if failed:
            print(f"WARNING: {len(failed)}/{len(files)} file(s) skipped (see above)")
        hists = total

    for name, values in hists.items():
        print(f"  {name}: sum={values.sum():.1f}")

    import os
    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    write_histograms(args.output, hists)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
