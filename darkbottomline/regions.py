"""
Region definition and management for DarkBottomLine analysis.
"""

import warnings
import awkward as ak
import numpy as np
import yaml
from typing import Dict, Any, List, Optional, Union
import logging

from .objects import SENTINEL
from .selections import met_quality

warnings.filterwarnings("ignore", message="invalid value encountered in sqrt",
                        category=RuntimeWarning)



# Region cut keys of min DeltaPhi(jet, X): DeltaPhi (X = MET + leptons, the recoil), DeltaPhiRecoil (alias), DeltaPhiMET (X = MET).
DPHI_CUT_KEYS = ("DeltaPhi", "DeltaPhiRecoil", "DeltaPhiMET")


def _wrap_dphi(d):
    d = np.abs(d) % (2 * np.pi)
    return np.where(d > np.pi, 2 * np.pi - d, d) if not isinstance(d, ak.Array) else ak.where(d > np.pi, 2 * np.pi - d, d)


def min_dphi_jet_recoil(events, objects: Optional[Dict[str, Any]] = None) -> np.ndarray:
    """min DeltaPhi(jet, MET + leptons) per event, wrapped to [0, pi]; 0 for events without jets.

    The SR min DeltaPhi(jet, MET) with the recoil in place of MET: in the lepton CRs MET + leptons plays the role of the SR MET; in
    the SR (loose leptons vetoed) it equals min DeltaPhi(jet, MET). The recoil phi of the framework (objects recoil_phi, branch
    RecoilPhi) is the hadronic recoil, -(MET + leptons), so MET + leptons points along recoil_phi + pi.
    Sources, first found: branch dPhi_jetRecoil (event selection); all jets (objects jets, else the jagged jet_phi branch) with
    recoil_phi / RecoilPhi; the three leading jets (Jet1-3Phi with Jet<i>Pt > 0), exact for regions with at most three jets."""
    objects = objects or {}
    fields = getattr(events, "fields", None) or list(events.keys())
    n_ev = len(events)
    if "dPhi_jetRecoil" in fields:
        v = np.asarray(ak.to_numpy(ak.fill_none(ak.values_astype(ak.Array(events["dPhi_jetRecoil"]), float), 0.0)), dtype=float)
        return np.where(v >= 0, v, 0.0)
    rphi = objects.get("recoil_phi")
    if rphi is None and "RecoilPhi" in fields:
        rphi = events["RecoilPhi"]
    if rphi is None:
        raise KeyError("min DeltaPhi(jet, recoil) needs dPhi_jetRecoil or RecoilPhi (event selection), or recoil_phi (objects)")
    target = np.asarray(ak.to_numpy(ak.values_astype(ak.Array(rphi), float)), dtype=float) + np.pi
    jets = objects.get("jets")
    jphi = jets.phi if jets is not None and len(jets) == n_ev else (events["jet_phi"] if "jet_phi" in fields else None)
    if jphi is not None:
        d = _wrap_dphi(ak.Array(jphi) - target)
        return np.asarray(ak.to_numpy(ak.fill_none(ak.min(d, axis=1), 0.0)), dtype=float)
    out = np.full(n_ev, np.inf)
    for i in (1, 2, 3):
        pt, ph = f"Jet{i}Pt", f"Jet{i}Phi"
        if pt in fields and ph in fields:
            p = np.asarray(ak.to_numpy(ak.Array(events[ph])), dtype=float)
            ok = np.asarray(ak.to_numpy(ak.Array(events[pt])), dtype=float) > 0
            out = np.where(ok, np.minimum(out, _wrap_dphi(p - target)), out)
    return np.where(np.isfinite(out), out, 0.0)


class Region:
    """
    Represents a single analysis region with its cuts and properties.
    """

    def __init__(self, name: str, config: Dict[str, Any]):
        """
        Initialize region from configuration.

        Args:
            name: Region name
            config: Region configuration dictionary
        """
        self.name = name
        self.description = config.get("description", "")
        self.cuts = config.get("cuts", {})
        self.trigger = config.get("trigger", None)  # "met" | "ele" | None
        self.expected_backgrounds = config.get("expected_backgrounds", [])
        self.blind_data = config.get("blind_data", False)
        self.priority = config.get("priority", 1)
        self.transfer_factor_to_SR = config.get("transfer_factor_to_SR", None)

        # Parse cuts into evaluable expressions
        self.parsed_cuts = self._parse_cuts()

    def _parse_cuts(self) -> Dict[str, Dict[str, Any]]:
        """
        Parse cut strings into evaluable expressions.

        Returns:
            Dictionary of parsed cuts
        """
        parsed = {}

        for var, cut_str in self.cuts.items():
            if ">=" in cut_str:
                value = float(cut_str.replace(">=", ""))
                parsed[var] = {"operator": ">=", "value": value}
            elif "<=" in cut_str:
                value = float(cut_str.replace("<=", ""))
                parsed[var] = {"operator": "<=", "value": value}
            elif ">" in cut_str:
                value = float(cut_str.replace(">", ""))
                parsed[var] = {"operator": ">", "value": value}
            elif "<" in cut_str:
                value = float(cut_str.replace("<", ""))
                parsed[var] = {"operator": "<", "value": value}
            elif "==" in cut_str:
                value = float(cut_str.replace("==", ""))
                parsed[var] = {"operator": "==", "value": value}
            elif "!=" in cut_str:
                value = float(cut_str.replace("!=", ""))
                parsed[var] = {"operator": "!=", "value": value}
            else:
                try:
                    value = float(cut_str)
                    parsed[var] = {"operator": "==", "value": value}
                except ValueError:
                    logging.warning(f"Could not parse cut: {var} {cut_str}")

        return parsed

    @staticmethod
    def _initial_mask(events: ak.Array, objects: Dict[str, Any], nominal_recoil: bool = True) -> ak.Array:
        """All events; with nominal_recoil, only those with pass_recoil_nominal == 1 when the events carry that branch
        (MC event selections since 11.12.2026 also keep events whose nominal recoil fails the recoil cut but a
        JES/JER-shifted recoil passes it; they are not part of the preselection, so no cutflow step counts them)."""
        _ref_field = "event" if "event" in events.fields else (events.fields[0] if events.fields else None)
        if _ref_field is not None:
            mask = ak.ones_like(events[_ref_field], dtype=bool)
        else:
            mask = ak.Array(np.ones(len(events), dtype=bool))
        _nom_flag = (events["pass_recoil_nominal"] if "pass_recoil_nominal" in events.fields
                     else (objects or {}).get("pass_recoil_nominal"))
        if nominal_recoil and _nom_flag is not None:
            mask = mask & (ak.values_astype(_nom_flag, np.int8) == 1)
        return mask

    def _evaluate_cut_sequence(self, events: ak.Array, objects: Dict[str, Any],
                               nominal_recoil: bool = True) -> tuple[ak.Array, Dict[str, int]]:
        """Return the final mask and ordered cumulative cutflow counts for this region.

        nominal_recoil: require pass_recoil_nominal == 1 when the events carry that branch (MC event selections
        since 11.12.2026 also keep events whose nominal recoil fails the recoil cut but a JES/JER-shifted recoil
        passes it). False only for the shifted-recoil templates, which apply the cut to the shifted recoil."""
        mask = self._initial_mask(events, objects, nominal_recoil)
        n_initial = int(ak.sum(mask))
        logging.debug(f"Region {self.name}: initial (preselected) events: {n_initial}")

        cutflow: Dict[str, int] = {"Total events": n_initial}

        # Apply per-region trigger requirement first
        if self.trigger == "met":
            _trig_branch = "pass_met_trigger"
        elif self.trigger == "ele":
            _trig_branch = "pass_ele_trigger"
        else:
            _trig_branch = None

        if _trig_branch is not None:
            if _trig_branch in events.fields:
                mask = mask & (events[_trig_branch] == 1)
                _trig_label = "MET trigger" if self.trigger == "met" else "EGamma trigger"
                cutflow[_trig_label] = int(ak.sum(mask))
            else:
                raise KeyError(f"Region {self.name}: trigger branch {_trig_branch} not in the events")

        after_cuts = []
        for var, cut_info in self.parsed_cuts.items():
            operator = cut_info["operator"]
            value = cut_info["value"]

            var_value = self._get_variable_value(events, objects, var)
            if var_value is None:
                raise KeyError(f"Region {self.name}: cut variable {var} not available in the events")

            if operator == ">":
                cut_mask = var_value > value
            elif operator == ">=":
                cut_mask = var_value >= value
            elif operator == "<":
                cut_mask = var_value < value
            elif operator == "<=":
                cut_mask = var_value <= value
            elif operator == "==":
                cut_mask = var_value == value
            elif operator == "!=":
                cut_mask = var_value != value
            else:
                raise ValueError(f"Region {self.name}: unknown operator {operator!r} for {var}")

            mask = mask & ak.fill_none(cut_mask, False, axis=0)
            n_pass = int(ak.sum(mask))
            cutflow[var] = n_pass
            after_cuts.append(f"{var}: {n_pass}")

        if after_cuts:
            logging.debug(" %s", ", ".join(after_cuts))

        return mask, cutflow

    def evaluate_cutflow(self, events: ak.Array, objects: Dict[str, Any]) -> Dict[str, int]:
        """Public helper returning the cumulative cutflow for this region."""
        _, cutflow = self._evaluate_cut_sequence(events, objects)
        return cutflow

    def apply_cuts(self, events: ak.Array, objects: Dict[str, Any], nominal_recoil: bool = True) -> ak.Array:
        """Apply region cuts to events and return the final mask (nominal_recoil: see _evaluate_cut_sequence)."""
        mask, _ = self._evaluate_cut_sequence(events, objects, nominal_recoil=nominal_recoil)
        return mask

    def apply_cuts_with_yields(
        self, events: ak.Array, objects: Dict[str, Any], weight: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """Apply cuts sequentially; return ordered {cut_label: weighted_yield_after_cut}.

        Delegates to _evaluate_cut_sequence to ensure trigger cut and consistent labels.
        The returned cutflow dict maps step label → weighted yield after that step.
        """
        # Build cumulative mask + cutflow labels via the canonical sequence
        # We need per-step masks, so replay the sequence applying weight at each step.
        mask = self._initial_mask(events, objects)

        yields: Dict[str, float] = {}

        def _w_sum(m):
            m_np = np.asarray(m, dtype=bool)
            return float(weight[m_np].sum()) if weight is not None else float(m_np.sum())

        # Trigger cut first (mirrors _evaluate_cut_sequence)
        if self.trigger == "met":
            _trig_branch, _trig_label = "pass_met_trigger", "MET trigger"
        elif self.trigger == "ele":
            _trig_branch, _trig_label = "pass_ele_trigger", "EGamma trigger"
        else:
            _trig_branch, _trig_label = None, None

        if _trig_branch and _trig_branch in events.fields:
            mask = mask & (events[_trig_branch] == 1)
            yields[_trig_label] = _w_sum(mask)

        # Region cuts
        for var, cut_info in self.parsed_cuts.items():
            operator = cut_info["operator"]
            value    = cut_info["value"]
            var_value = self._get_variable_value(events, objects, var)
            if var_value is None:
                continue
            if operator == ">":    cut_mask = var_value > value
            elif operator == ">=": cut_mask = var_value >= value
            elif operator == "<":  cut_mask = var_value < value
            elif operator == "<=": cut_mask = var_value <= value
            elif operator == "==": cut_mask = var_value == value
            elif operator == "!=": cut_mask = var_value != value
            else: continue
            mask = mask & ak.fill_none(cut_mask, False, axis=0)
            yields[var] = _w_sum(mask)
        return yields

    def _zeros_like_events(self, events: ak.Array, n_ev: int, dtype=float) -> ak.Array:
        """Return a per-event zeros array regardless of whether events has an 'event' field."""
        _f = "event" if "event" in events.fields else (events.fields[0] if events.fields else None)
        if _f is not None:
            try:
                return ak.zeros_like(events[_f], dtype=dtype)
            except Exception:
                pass
        return ak.Array(np.zeros(n_ev, dtype=dtype))

    def _safe_num_axis1(self, arr, n_ev: int):
        """Per-event count; avoid axis=1 on depth-1 arrays (e.g. edge-case structures)."""
        if arr is None or (isinstance(arr, ak.Array) and len(arr) == 0):
            return np.zeros(n_ev, dtype=np.int64)
        try:
            return ak.num(arr, axis=1)
        except (Exception, BaseException):
            return np.zeros(n_ev, dtype=np.int64)

    def _missing(self, var: str, what: str):
        raise KeyError(f"Region {self.name}: cannot compute {var}: {what} not in the events or objects")

    def _get_variable_value(self, events: ak.Array, objects: Dict[str, Any], var: str) -> Optional[ak.Array]:
        """
        Get variable value from events or objects. Raises KeyError when the inputs
        of a variable are missing (never a silent zero, which would pass or fail a cut).
        """
        n_ev = len(events)
        # Special variables
        if var == "MET":
            # MET without the lepton correction — used for W CR MET > 100. Same MET as
            # Recoil and mT: the Type-1 MET of build_objects, or the stored MET_pt
            # branch (= that MET) in event-selected files.
            if "met_pt" in objects:
                return ak.fill_none(objects["met_pt"], 0.0)
            met_pt = next((events[v] for v in ("MET_pt", "PuppiMET_pt", "PFMET_pt") if v in events.fields), None)
            if met_pt is None:
                self._missing(var, "MET_pt")
            return ak.fill_none(met_pt, 0.0)
        if var == "Recoil":
            # Global recoil = |-(MET_vec + sum pT(loose leptons))|, precomputed in build_objects
            if "recoil" in objects:
                return ak.fill_none(objects["recoil"], 0.0)
            # Flat-branch fallback (event-selected files store "Recoil" as a scalar branch)
            for _fname in ("Recoil", "recoil"):
                if _fname in events.fields:
                    return ak.fill_none(events[_fname], 0.0)
            self._missing(var, "recoil")
        if var == "Nbjets":
            if "bjets" in objects:
                return self._safe_num_axis1(objects["bjets"], n_ev)
            # Flat-branch fallback: n_bjets scalar per event
            if "n_bjets" in events.fields:
                return events["n_bjets"]
            self._missing(var, "n_bjets")
        if var == "Njets":
            if "jets" in objects:
                return self._safe_num_axis1(objects["jets"], n_ev)
            for _fname in ("njets", "n_jets"):
                if _fname in events.fields:
                    return events[_fname]
            self._missing(var, "njets")
        if var == "NjetsMin":
            # Lower bound on jet multiplicity — same variable as Njets, distinct key for clarity
            if "jets" in objects:
                return self._safe_num_axis1(objects["jets"], n_ev)
            for _fname in ("njets", "n_jets"):
                if _fname in events.fields:
                    return events[_fname]
            self._missing(var, "njets")
        if var == "EventParity":
            # event number modulo 2 (0 even, 1 odd): divides a selection into two halves without common events, the same way
            # in data and MC (e.g. the untagged Z(ll) events of 2 jets, which pass the jet cuts of both categories)
            if "event" not in events.fields:
                self._missing(var, "event")
            return ak.values_astype(events["event"], np.int64) % 2
        if var == "Bjet1bAnyCond":
            # Nbjets==1 and that b-jet is the pT-leading or the subleading jet (Bjet1bCond needs the leading one)
            if all(f in events.fields for f in ("n_bjets", "is_lead_bjet", "is_sublead_bjet")):
                flag = (events["n_bjets"] == 1) & ((events["is_lead_bjet"] == 1) | (events["is_sublead_bjet"] == 1))
                return ak.values_astype(flag, np.int64)
            if "jets" not in objects or "btag_score" not in objects:
                self._missing(var, "n_bjets/is_lead_bjet/is_sublead_bjet or jets with btag_score")
            jets = objects["jets"]
            if len(ak.flatten(jets)) == 0:
                return ak.Array(np.zeros(n_ev, dtype=np.int64))
            wp = objects["btag_score"]
            def _pos_b(idx):
                b = ak.pad_none(jets.btagScore, idx + 1, clip=True)[:, idx]
                return ak.fill_none(b, SENTINEL) > wp
            nb = self._safe_num_axis1(objects.get("bjets", ak.Array([])), n_ev)
            flag = (nb == 1) & (_pos_b(0) | _pos_b(1))
            return ak.values_astype(ak.fill_none(flag, False, axis=0), np.int64)
        if var in ("LeadingBjet", "SubleadingBjet", "Bjet1bCond", "Bjet2bCond"):
            # Positional b-tag flags. LeadingBjet/SubleadingBjet: is the pt-leading
            # (subleading) jet b-tagged. Bjet1bCond/Bjet2bCond: composite category
            # condition merging the b-count with the positional requirement into a
            # single region cut (one cutflow step):
            #   Bjet1bCond = (Nbjets==1) & (lead jet b-tagged)
            #   Bjet2bCond = (Nbjets==2) & (lead & sublead jets b-tagged)
            _flat = {
                "LeadingBjet": "is_lead_bjet", "SubleadingBjet": "is_sublead_bjet",
                "Bjet1bCond": "Bjet1bCond", "Bjet2bCond": "Bjet2bCond",
            }[var]
            # Flat-branch path (EVENTSELECTION.root): use precomputed int flag.
            if _flat in events.fields:
                return ak.values_astype(events[_flat], np.int64)
            # Objects path: recompute from jet btagScore vs WP (jets are pT ordered, build_objects).
            if "jets" not in objects or "btag_score" not in objects:
                self._missing(var, f"{_flat} or jets with btag_score")
            jets = objects["jets"]
            if len(ak.flatten(jets)) == 0:
                return ak.Array(np.zeros(n_ev, dtype=np.int64))
            wp = objects["btag_score"]
            def _pos_b(idx):
                b = ak.pad_none(jets.btagScore, idx + 1, clip=True)[:, idx]
                return ak.fill_none(b, SENTINEL) > wp
            if var == "LeadingBjet":
                flag = _pos_b(0)
            elif var == "SubleadingBjet":
                flag = _pos_b(1)
            else:
                nb = self._safe_num_axis1(objects.get("bjets", ak.Array([])), n_ev)
                if var == "Bjet1bCond":
                    flag = (nb == 1) & _pos_b(0)
                else:
                    flag = (nb == 2) & _pos_b(0) & _pos_b(1)
            return ak.values_astype(ak.fill_none(flag, False, axis=0), np.int64)
        if var == "Jet1Pt":
            if "jets" not in objects:
                for _fname in ("Jet1Pt", "jet1_pt"):
                    if _fname in events.fields:
                        return ak.fill_none(events[_fname], 0.0)
                self._missing(var, "jets")
            jets = objects["jets"]
            if len(ak.flatten(jets)) == 0:
                return self._zeros_like_events(events, n_ev, dtype=float)
            return ak.fill_none(ak.max(jets.pt, axis=1), 0.0, axis=0)
        if var == "Nleptons":
            if "tight_muons" in objects or "tight_electrons" in objects or "tight_taus" in objects:
                n_muons = self._safe_num_axis1(objects.get("tight_muons", ak.Array([])), n_ev)
                n_electrons = self._safe_num_axis1(objects.get("tight_electrons", ak.Array([])), n_ev)
                n_taus = self._safe_num_axis1(objects.get("tight_taus", ak.Array([])), n_ev)
                return n_muons + n_electrons + n_taus
            # Flat-branch fallback
            if not all(f in events.fields for f in ("n_muons", "n_electrons", "n_taus")):
                self._missing(var, "n_muons/n_electrons/n_taus")
            return events["n_muons"] + events["n_electrons"] + events["n_taus"]
        if var == "Nmuons":
            if "tight_muons" in objects:
                return self._safe_num_axis1(objects["tight_muons"], n_ev)
            if "n_muons" in events.fields:
                return events["n_muons"]
            self._missing(var, "n_muons")
        if var == "Nelectrons":
            if "tight_electrons" in objects:
                return self._safe_num_axis1(objects["tight_electrons"], n_ev)
            if "n_electrons" in events.fields:
                return events["n_electrons"]
            self._missing(var, "n_electrons")
        if var == "NmuonsTight":
            # W/Top CR signal lepton: tight ID + pt>pt_min (Run 2: tightId && pt>30)
            if "tight_muons" in objects:
                return self._safe_num_axis1(objects["tight_muons"], n_ev)
            if "n_tight_muons" in events.fields:
                return events["n_tight_muons"]
            self._missing(var, "n_tight_muons")
        if var == "NelectronsTight":
            if "tight_electrons" in objects:
                return self._safe_num_axis1(objects["tight_electrons"], n_ev)
            if "n_tight_electrons" in events.fields:
                return events["n_tight_electrons"]
            self._missing(var, "n_tight_electrons")
        if var == "NmuonsZ":
            if "n_z_muons" in objects:
                return objects["n_z_muons"]
            # Flat-branch from EVENTSELECTION.root (written by variables.py)
            if "n_z_muons" in events.fields:
                return events["n_z_muons"]
            self._missing(var, "n_z_muons")
        if var == "NelectronsZ":
            if "n_z_electrons" in objects:
                return objects["n_z_electrons"]
            # Flat-branch from EVENTSELECTION.root (written by variables.py)
            if "n_z_electrons" in events.fields:
                return events["n_z_electrons"]
            self._missing(var, "n_z_electrons")
        if var == "Ntaus":
            if "tight_taus" in objects:
                return self._safe_num_axis1(objects["tight_taus"], n_ev)
            if "n_taus" in events.fields:
                return events["n_taus"]
            self._missing(var, "n_taus")
        if var == "NAdditionalJets":
            if "jets" in objects or "bjets" in objects:
                n_jets = self._safe_num_axis1(objects.get("jets", ak.Array([])), n_ev)
                n_bjets = self._safe_num_axis1(objects.get("bjets", ak.Array([])), n_ev)
                return n_jets - n_bjets
            # Flat-branch fallback
            _nj = next((events[f] for f in ("njets", "n_jets") if f in events.fields), None)
            if _nj is None or "n_bjets" not in events.fields:
                self._missing(var, "njets/n_bjets")
            return _nj - events["n_bjets"]
        if var in ("MT", "MTMin", "MTMax"):
            # MTMin/MTMax: aliases so a region can cut mT on both sides (YAML
            # cut keys are unique), same pattern as MllMin/MllMax.
            # Flat-branch path (event-selected files): the stored mt (Type-1 MET since 11.12.2026; event
            # selections before that used the NanoAOD PuppiMET for mt and must be rerun)
            if "tight_muons" not in objects and "tight_electrons" not in objects:
                for _fname in ("mt", "MT", "w_mt"):
                    if _fname in events.fields:
                        return ak.fill_none(events[_fname], 0.0)
                self._missing(var, "mt")
            if "mt_mu" not in objects or "mt_el" not in objects:
                self._missing(var, "mt_mu/mt_el")
            # Transverse mass: precomputed in build_objects (mt_mu / mt_el)
            n_tight_mu = self._safe_num_axis1(objects.get("tight_muons"), n_ev)
            n_tight_el = self._safe_num_axis1(objects.get("tight_electrons"), n_ev)
            mt_mu = objects.get("mt_mu", self._zeros_like_events(events, n_ev, dtype=float))
            mt_el = objects.get("mt_el", self._zeros_like_events(events, n_ev, dtype=float))
            mt = ak.where(n_tight_mu > 0, mt_mu, ak.where(n_tight_el > 0, mt_el, 0.0))
            return ak.fill_none(mt, 0.0, axis=0)
        if var in ("Mll", "MllMin", "MllMax"):
            # Flat-branch path: reading from EVENTSELECTION.root (objects={})
            if "n_z_muons" not in objects and "n_z_electrons" not in objects:
                for _fname in ("mll", "Mll", "z_mass"):
                    if _fname in events.fields:
                        return ak.fill_none(ak.values_astype(events[_fname], float), 0.0)
                self._missing(var, "mll")
            # Z candidate mass: muon pair if NmuonsZ==2 else electron pair if NelectronsZ==2
            n_z_mu = objects.get("n_z_muons", self._zeros_like_events(events, n_ev, dtype=int))
            n_z_el = objects.get("n_z_electrons", self._zeros_like_events(events, n_ev, dtype=int))
            mll_mu = objects.get("mll_mu", self._zeros_like_events(events, n_ev, dtype=float))
            mll_el = objects.get("mll_el", self._zeros_like_events(events, n_ev, dtype=float))
            mll = ak.where(n_z_mu == 2, mll_mu, ak.where(n_z_el == 2, mll_el, 0.0))
            # axis=0 to avoid axis=-1 exceeding depth (1) on record/1D arrays
            try:
                return ak.fill_none(mll, 0.0, axis=0)
            except (Exception, BaseException):
                try:
                    return np.asarray(ak.to_numpy(ak.ravel(mll)), dtype=np.float64)
                except (Exception, BaseException):
                    return np.zeros(n_ev, dtype=np.float64)
        if var == "Zpt":
            # pT of the Z candidate dilepton system, computed in build_z_candidates
            # from the same candidate leptons as Mll.
            # Flat-branch path (reading EVENTSELECTION.root): use the Zpt branch.
            if "Zpt" in events.fields:
                return ak.fill_none(ak.values_astype(events["Zpt"], float), 0.0)
            # Objects path: merge muon/electron candidate pT by Z-candidate flavor.
            z_pt_mu = objects.get("z_pt_mu")
            z_pt_el = objects.get("z_pt_el")
            if z_pt_mu is not None and z_pt_el is not None:
                n_z_mu = objects.get("n_z_muons", self._zeros_like_events(events, n_ev, dtype=int))
                n_z_el = objects.get("n_z_electrons", self._zeros_like_events(events, n_ev, dtype=int))
                zpt = ak.where(n_z_mu == 2, z_pt_mu, ak.where(n_z_el == 2, z_pt_el, 0.0))
                try:
                    return ak.fill_none(zpt, 0.0, axis=0)
                except (Exception, BaseException):
                    return np.zeros(n_ev, dtype=np.float64)
            self._missing(var, "Zpt")
        if var in ("DeltaPhi", "DeltaPhiRecoil"):
            # min DeltaPhi(jet, MET + leptons), the SR cut in the CR frame (= min DeltaPhi(jet, MET) in the SR): see min_dphi_jet_recoil
            return min_dphi_jet_recoil(events, objects)
        if var == "DeltaPhiMET":
            # Flat-branch path (reading EVENTSELECTION.root): min DeltaPhi(jet, MET) from all jets (jet_phi) and MET_phi; the stored
            # dPhi_jetMET of event selections before 10.12.2026 is wrong (wrapped after the minimum, see variables._dphi_jet_met).
            if "jet_phi" in events.fields and "MET_phi" in events.fields:
                d = _wrap_dphi(ak.Array(events["jet_phi"]) - np.asarray(ak.to_numpy(events["MET_phi"]), dtype=float))
                return np.asarray(ak.to_numpy(ak.fill_none(ak.min(d, axis=1), 0.0)), dtype=float)
            if "dPhi_jetMET" in events.fields:
                return ak.fill_none(ak.values_astype(events["dPhi_jetMET"], float), 0.0)
            if "jets" not in objects or "met_phi" not in objects:
                self._missing(var, "jet_phi + MET_phi, dPhi_jetMET or jets + met_phi")
            jets = objects["jets"]
            met_phi = objects["met_phi"]

            # Check if jets array is empty or has no structure
            if len(ak.flatten(jets)) == 0 or len(jets) == 0:
                return self._zeros_like_events(events, n_ev, dtype=float)

            try:
                n_jets_per_event = self._safe_num_axis1(jets, n_ev)
                has_jets = np.any(np.asarray(n_jets_per_event) > 0)
                if has_jets:
                    delta_phi = ak.min(_wrap_dphi(jets.phi - met_phi), axis=1)
                    return ak.fill_none(delta_phi, 0.0, axis=0)
            except (Exception, BaseException):
                pass

            return self._zeros_like_events(events, n_ev, dtype=float)
        if var == "LeptonPt":
            muons = objects.get("tight_muons", ak.Array([]))
            electrons = objects.get("tight_electrons", ak.Array([]))
            taus = objects.get("tight_taus", ak.Array([]))
            try:
                all_leptons = ak.concatenate([muons, electrons, taus], axis=1)
                if len(ak.flatten(all_leptons)) == 0:
                    return self._zeros_like_events(events, n_ev, dtype=float)
                return ak.fill_none(ak.max(all_leptons.pt, axis=1), 0.0, axis=0)
            except (Exception, BaseException):
                return self._zeros_like_events(events, n_ev, dtype=float)
        if var == "metQuality":
            # MET quality = |MET - caloMET| / Recoil (Run 2: < 0.5 in the SR and every CR)
            pf_met = next((events[v] for v in ("MET_pt", "PuppiMET_pt", "PFMET_pt") if v in events.fields), None)
            if pf_met is None or "CaloMET_pt" not in events.fields:
                raise KeyError("metQuality needs MET_pt and CaloMET_pt in the events; "
                               "CaloMET_pt is written by the event selection (variables._met_variables)")
            recoil = self._get_variable_value(events, objects, "Recoil")
            return met_quality(pf_met, events["CaloMET_pt"], recoil)

        # Direct from events/objects (axis=0 to avoid depth-1 fill_none error)
        if hasattr(events, var):
            try:
                return ak.fill_none(getattr(events, var), 0, axis=0)
            except Exception:
                return getattr(events, var)
        for obj_name, obj_data in objects.items():
            if hasattr(obj_data, var):
                try:
                    return ak.fill_none(getattr(obj_data, var), 0, axis=0)
                except Exception:
                    return getattr(obj_data, var)
        self._missing(var, var)


class RegionManager:
    """
    Manages multiple analysis regions and their application.
    """

    def __init__(self, config_path: str):
        """
        Initialize region manager from configuration file.

        Args:
            config_path: Path to regions configuration file
        """
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)

        self.regions = {}
        self.settings = self.config.get("settings", {})
        self.validation = self.config.get("validation", {})

        # Create region objects
        for region_name, region_config in self.config.get("regions", {}).items():
            if not region_config.get("enabled", True):
                logging.info(f"Region {region_name} is disabled (enabled: false in {config_path}); skipped")
                continue
            self.regions[region_name] = Region(region_name, region_config)

        logging.debug(f"Loaded {len(self.regions)} regions: {list(self.regions.keys())}")

    def get_region(self, name: str) -> Optional[Region]:
        return self.regions.get(name)

    def get_variable_value(self, events: ak.Array, objects: Dict[str, Any], var: str) -> Optional[ak.Array]:
        """Value of a region-cut variable for all events (same code the cuts use; region independent)."""
        region = next(iter(self.regions.values()), None)
        return None if region is None else region._get_variable_value(events, objects, var)

    def get_all_regions(self) -> Dict[str, Region]:
        return self.regions

    def apply_regions(self, events: ak.Array, objects: Dict[str, Any],
                      nominal_recoil: bool = True) -> Dict[str, ak.Array]:
        region_masks = {}
        for region_name, region in self.regions.items():
            mask = region.apply_cuts(events, objects, nominal_recoil=nominal_recoil)
            region_masks[region_name] = ak.fill_none(mask, False, axis=0)
        return region_masks

    def get_region_cutflows(self, events: ak.Array, objects: Dict[str, Any], only_control_regions: bool = True) -> Dict[str, Dict[str, int]]:
        """Collect ordered cumulative cutflows for regions."""
        cutflows: Dict[str, Dict[str, int]] = {}
        for region_name, region in self.regions.items():
            if only_control_regions and "CR_" not in region_name:
                continue
            cutflows[region_name] = region.evaluate_cutflow(events, objects)
        return cutflows

    def validate_regions(self, events: ak.Array, objects: Dict[str, Any]) -> Dict[str, Any]:
        if not self.validation.get("check_orthogonality", True):
            return {"status": "skipped"}
        region_masks = self.apply_regions(events, objects)
        validation_results = {
            "status": "completed",
            "regions": {},
            "overlaps": {},
            "warnings": []
        }
        for region_name, mask in region_masks.items():
            n_events = ak.sum(mask)
            validation_results["regions"][region_name] = {
                "n_events": n_events,
                "fraction": float(n_events) / len(events) if len(events) > 0 else 0.0
            }
            min_events = self.settings.get("min_events", 10)
            if n_events < min_events:
                validation_results["warnings"].append(
                    f"Region {region_name} has only {n_events} events (minimum: {min_events})"
                )
        if self.validation.get("check_overlap", True):
            max_overlap = self.settings.get("max_overlap", 0.1)
            names = list(region_masks.keys())
            for i in range(len(names)):
                for j in range(i + 1, len(names)):
                    m1 = region_masks[names[i]]
                    m2 = region_masks[names[j]]
                    overlap = ak.sum(m1 & m2)
                    total1 = ak.sum(m1)
                    total2 = ak.sum(m2)
                    if total1 > 0 and total2 > 0:
                        frac = float(overlap) / min(total1, total2)
                        validation_results["overlaps"][f"{names[i]}_{names[j]}"] = {
                            "n_overlap": overlap,
                            "fraction": frac,
                        }
                        if frac > max_overlap:
                            validation_results["warnings"].append(
                                f"High overlap between {names[i]} and {names[j]}: {frac:.2f}"
                            )
        return validation_results

    def get_region_summary(self) -> Dict[str, Any]:
        summary = {"n_regions": len(self.regions), "regions": {}}
        for region_name, region in self.regions.items():
            summary["regions"][region_name] = {
                "description": region.description,
                "n_cuts": len(region.cuts),
                "expected_backgrounds": region.expected_backgrounds,
                "blind_data": region.blind_data,
                "priority": region.priority,
                "transfer_factor": region.transfer_factor_to_SR,
            }
        return summary

    def get_signal_regions(self) -> List[str]:
        return [name for name in self.regions if ("SR" in name)]

    def get_control_regions(self) -> List[str]:
        return [name for name in self.regions if ("CR" in name)]

    def get_validation_regions(self) -> List[str]:
        return [name for name in self.regions if ("VR" in name)]
