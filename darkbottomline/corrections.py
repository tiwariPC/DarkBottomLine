"""
Correction and scale factor calculations using correctionlib.
"""

import awkward as ak
import gzip
import json
import logging
import numpy as np
import re
import tempfile
from pathlib import Path
from typing import Dict, Any, Optional, Union, List, Tuple

from darkbottomline.selections import pass_triggers

try:
    from correctionlib import CorrectionSet
    CORRECTIONLIB_AVAILABLE = True
except ImportError:
    CORRECTIONLIB_AVAILABLE = False
    logging.warning("correctionlib not available. Corrections will be disabled.")

try:
    import correctionlib.schemav2 as _correctionlib_schemav2
    _SCHEMAV2_AVAILABLE = True
except ImportError:
    _SCHEMAV2_AVAILABLE = False


# Reduced 11-source JES uncertainty scheme (JetMET POG grouping for analyses
# only mildly sensitive to JES): 6 sources fully correlated across all data-
# taking periods (no year suffix), plus 5 sources uncorrelated across
# periods (year-suffixed — e.g. "Absolute_2024" for a 2024 config,
# "Absolute_2023" for 2023; the year comes from config["year"], NOT a
# hardcoded constant, since this framework has a configs/*.yaml per year
# from 2022 through 2026). Each name must match a
# "{tag}_Regrouped_{name}_{algo}" correction in the jetJEC file (confirmed
# present as Summer24Prompt24_V5_MC_Regrouped_{name}_AK4PFPuppi for 2024;
# verify the equivalent exists in each other year's jet_jerc.json.gz before
# relying on this for a non-2024 config).
#
# Single source of truth: darkbottomline/objects.py (the 11x2=22-variant
# shifted-recoil rebuild), darkbottomline/variables.py (branch naming) and
# darkbottomline/plotting.py (_kin_systs) all call jes_sources(year) rather
# than redefining this list, so the three stay in sync by construction.
_JES_SOURCES_UNCORRELATED = ("Absolute", "BBEC1", "EC2", "HF", "FlavorQCD", "RelativeBal")
_JES_SOURCES_YEAR_SUFFIXED_BASE = ("Absolute", "BBEC1", "EC2", "HF", "RelativeSample")


def jes_sources(year) -> "tuple[str, ...]":
    """11 reduced-scheme JES uncertainty source names for the given data-taking
    year (int or str, e.g. 2024 or "2024") — 6 fully-correlated + 5 that are
    uncorrelated across years and therefore year-suffixed with the real year
    (e.g. "Absolute_2024"). The JetMET POG table writes this suffix
    generically as "_year" (meaning "gets a per-year suffix"), but both the
    jetJEC correction-file lookup ("{tag}_Regrouped_{name}_{algo}") and this
    framework's branch-naming convention use the REAL year number, not the
    literal word "year" — so these names double as both the correction-file
    lookup key and (with a "JEC" prefix) the branch-label source, no
    separate label-conversion step needed. See the module-level comment
    above for the full scheme description."""
    year_str = str(year)
    return _JES_SOURCES_UNCORRELATED + tuple(
        f"{src}_{year_str}" for src in _JES_SOURCES_YEAR_SUFFIXED_BASE
    )


def _to_edge_float(x: Any) -> float:
    """Convert correctionlib edge value to float for ordering."""
    if isinstance(x, (int, float)):
        return float(x)
    if x == "inf" or x == "+inf":
        return float("inf")
    if x == "-inf":
        return float("-inf")
    return float(x)


def _make_edges_strictly_increasing(edges: List[Any]) -> List[Any]:
    """
    Return a new list of edges that is strictly increasing (no duplicates).
    Nudges duplicate finite values; skips duplicate inf/-inf so correctionlib's
    hi <= lo check passes (parsed "inf" becomes float('inf'), so duplicate inf fails).
    """
    if not edges or len(edges) < 2:
        return list(edges)
    try:
        sorted_edges = sorted(edges, key=_to_edge_float)
        out: List[Any] = [sorted_edges[0]]
        for i in range(1, len(sorted_edges)):
            prev_f = _to_edge_float(out[-1])
            curr_f = _to_edge_float(sorted_edges[i])
            if curr_f > prev_f:
                out.append(sorted_edges[i])
            elif curr_f <= prev_f and float("-inf") < prev_f < float("inf"):
                nudge = prev_f + max(1.0e-6, abs(prev_f) * 1.0e-10)
                out.append(nudge)
            # else: duplicate inf/-inf; skip (do not append) so list stays strictly increasing
        return out
    except (TypeError, ValueError):
        return list(edges)


def _fix_all_edges_in_place(node: Any) -> None:
    """
    Traverse entire JSON and fix every "edges" list to be strictly increasing.
    When duplicate inf/-inf are skipped, edges get shorter; trim content to match
    (content length must equal product of (len(edges[i])-1) for MultiBinning, len(edges)-1 for Binning).
    Modifies node in place.
    """
    if isinstance(node, dict):
        if "edges" in node:
            edges_val = node["edges"]
            if isinstance(edges_val, list):
                if len(edges_val) > 0 and isinstance(edges_val[0], list):
                    # MultiBinning: fix each dimension's edges
                    for dim in range(len(edges_val)):
                        if isinstance(edges_val[dim], list):
                            node["edges"][dim] = _make_edges_strictly_increasing(edges_val[dim])
                    # Content length must equal product of (len(edges[i])-1)
                    new_len = 1
                    for dim_edges in node["edges"]:
                        if isinstance(dim_edges, list):
                            new_len *= max(0, len(dim_edges) - 1)
                    content = node.get("content")
                    if isinstance(content, list) and len(content) > new_len:
                        node["content"] = content[:new_len]
                else:
                    # Binning: single edge array
                    node["edges"] = _make_edges_strictly_increasing(edges_val)
                    new_len = max(0, len(node["edges"]) - 1)
                    content = node.get("content")
                    if isinstance(content, list) and len(content) > new_len:
                        node["content"] = content[:new_len]
        for v in node.values():
            _fix_all_edges_in_place(v)
    elif isinstance(node, list):
        for item in node:
            _fix_all_edges_in_place(item)


def _fix_binning_edges(node: Any) -> None:
    """
    Recursively fix correction JSON so all binning edges are strictly increasing.
    Modifies node in place. Handles Binning (sort edges, reorder content, remove
    duplicate edges) and MultiBinning (sort each dimension's edges).
    Then runs a second pass that fixes every "edges" key in the tree (catches any
    structure we might have missed).
    See: https://cms-analysis-corrections.docs.cern.ch/ and correctionlib schema v2.
    """
    if not isinstance(node, dict):
        return
    nodetype = node.get("nodetype")
    # Some correction JSONs use 'category' nodes that are structurally
    # equivalent to binning nodes for the purposes of edges/content fixing.
    # Treat 'category' as 'binning' here so we can repair non-monotonic edges
    # and make the JSON acceptable to correctionlib.from_string.
    if nodetype == "category":
        node["nodetype"] = "binning"
        nodetype = "binning"

    if nodetype == "binning":
        edges = node.get("edges")
        content = node.get("content")
        if isinstance(edges, list) and isinstance(content, list) and len(content) == len(edges) - 1:
            try:
                order = sorted(range(len(edges)), key=lambda i: _to_edge_float(edges[i]))
                sorted_edges = [edges[i] for i in order]
                new_edges: List[Any] = [sorted_edges[0]]
                new_content: List[Any] = []
                for i in range(1, len(sorted_edges)):
                    if _to_edge_float(sorted_edges[i]) > _to_edge_float(new_edges[-1]):
                        new_edges.append(sorted_edges[i])
                        new_content.append(content[order[i - 1]])
                if len(new_edges) >= 2 and len(new_content) == len(new_edges) - 1:
                    node["edges"] = new_edges
                    node["content"] = new_content
                else:
                    node["edges"] = sorted_edges
                    node["content"] = [content[order[i]] for i in range(len(sorted_edges) - 1)]
                edges_final = node["edges"]
                for j in range(1, len(edges_final)):
                    try:
                        p, c = _to_edge_float(edges_final[j - 1]), _to_edge_float(edges_final[j])
                        if c <= p and float("-inf") < p < float("inf"):
                            edges_final[j] = p + max(1.0e-6, abs(p) * 1.0e-10)
                    except (TypeError, ValueError):
                        pass
            except (TypeError, ValueError):
                pass
        for c in node.get("content", []):
            _fix_binning_edges(c)
        flow = node.get("flow")
        if flow is not None and isinstance(flow, dict):
            _fix_binning_edges(flow)
    elif nodetype == "multibinning":
        edges_arr = node.get("edges")
        if isinstance(edges_arr, list):
            for dim, edges in enumerate(edges_arr):
                if isinstance(edges, list):
                    try:
                        node["edges"][dim] = _make_edges_strictly_increasing(edges)
                    except (TypeError, ValueError):
                        pass
        for c in node.get("content", []):
            if isinstance(c, dict):
                _fix_binning_edges(c)
        flow = node.get("flow")
        if flow is not None and isinstance(flow, dict):
            _fix_binning_edges(flow)
    else:
        for v in node.values():
            if isinstance(v, dict):
                _fix_binning_edges(v)
            elif isinstance(v, list):
                for item in v:
                    if isinstance(item, dict):
                        _fix_binning_edges(item)


def _resolve_correction_path(file_path: str) -> Optional[Path]:
    """Resolve correction file path: try as-is, then relative to package (project) root."""
    path = Path(file_path)
    if path.exists():
        return path
    # When running as module (e.g. python -m darkbottomline.cli), cwd may not be project root
    try:
        project_root = Path(__file__).resolve().parent.parent
        alt = project_root / file_path
        if alt.exists():
            return alt
    except Exception:
        pass
    return None


def _load_correction_file_with_edges_fix(file_path: str) -> Optional[CorrectionSet]:
    """Load a correction file; fix non-monotonic or duplicate bin edges then load via from_string."""
    path = _resolve_correction_path(file_path)
    if path is None:
        logging.debug("Correction file not found for edge fix: %s", file_path)
        return None
    try:
        with gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else open(path, encoding="utf-8") as f:
            data = json.load(f)
    except Exception as e:
        logging.debug("Failed to read correction file for edge fix: %s", e)
        return None
    _fix_binning_edges(data)
    _fix_all_edges_in_place(data)  # Second pass: fix every "edges" in tree (any structure)
    try:
        # C library validates edges; pydantic-validated JSON (type-coerced) is accepted
        if _SCHEMAV2_AVAILABLE and data.get("schema_version") == 2:
            cs_py = _correctionlib_schemav2.CorrectionSet.parse_obj(data)
            json_str = cs_py.json(exclude_unset=True)
            return CorrectionSet.from_string(json_str)
        return CorrectionSet.from_string(json.dumps(data))
    except Exception as e:
        err_str = str(e)
        truncated = err_str[:200] + " [...]" if len(err_str) > 200 else err_str
        logging.debug(
            "CorrectionSet.from_string failed after bin-edge fix for %s (will fall back to from_file): %s",
            file_path,
            truncated,
        )
        return None


class CorrectionManager:
    """
    Manager class for loading and applying corrections using correctionlib.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize correction manager with configuration.

        Args:
            config: Configuration dictionary containing correction file paths
        """
        self.config = config
        self.corrections = {}
        self._load_corrections()
        self._ewk_table: Optional[Dict[str, Any]] = self._load_ewk_table()
        self._top_pt_cfg: Optional[Dict[str, Any]] = self._load_top_pt_config()
        self._btag_efficiency_maps: Optional[Dict[str, Any]] = None
        self._btag_efficiency_group_maps: Dict[str, Dict[str, Any]] = {}
        self._btag_efficiency_maps_loaded = False
        self._btag_eff_warned_groups: set = set()
        # config.corrections.strict (default False, unchanged legacy
        # behavior): when True, get_jet_id_mask/get_corrected_jet_pt_mass/
        # get_type1_met_shift RAISE instead of silently returning None on
        # missing config/branches or an evaluation exception — so a
        # misconfigured run fails loudly instead of quietly reverting to
        # raw/uncorrected physics. Opt-in: set this explicitly if you want
        # to be certain a correction is actually applying, not falling back.
        self.strict = bool(self.config.get("corrections", {}).get("strict", False))

    def _fallback_or_raise(self, message: str, exc: Optional[Exception] = None):
        """Shared strict-mode behavior for correction fallback points: log a
        warning and return None (legacy behavior) or raise RuntimeError (if
        self.strict) with the given message. Callers do
        `return self._fallback_or_raise("...")` at each place that would
        otherwise silently fall back."""
        if self.strict:
            raise RuntimeError(f"[strict corrections] {message}") from exc
        logging.warning(message)
        return None

    def _load_corrections(self):
        """Load correction files using correctionlib."""
        if not CORRECTIONLIB_AVAILABLE:
            logging.warning("correctionlib not available. Skipping correction loading.")
            return

        correction_paths = self.config.get("corrections", {})
        # Only process keys that are correction file paths (skip electronSF_name, etc.)
        file_correction_keys = {k for k, v in correction_paths.items()
                                if isinstance(v, str) and v.endswith(('.json', '.json.gz'))}

        for correction_type in file_correction_keys:
            file_path = correction_paths[correction_type]
            if not file_path:
                continue
            loaded = False
            # For electron SF, try edge-fix load first (EGM JSON can have non-monotonic bin edges)
            if correction_type in ("electronSF", "electronHLT"):
                cs = _load_correction_file_with_edges_fix(file_path)
                if cs is not None:
                    self.corrections[correction_type] = cs
                    logging.debug(
                        f"Loaded {correction_type} corrections from {file_path} "
                        "(bin edges fixed for correctionlib)"
                    )
                    loaded = True
            # For b-tag SF (.gz): load via gzip + from_string (BTV convention)
            if not loaded and correction_type == "btagSF" and file_path.endswith(".gz"):
                resolved_path = _resolve_correction_path(file_path)
                path_to_try = str(resolved_path) if resolved_path is not None else file_path
                try:
                    with gzip.open(path_to_try, "rt") as f:
                        data = f.read().strip()
                    self.corrections[correction_type] = CorrectionSet.from_string(data)
                    logging.debug(f"Loaded {correction_type} corrections from {path_to_try} (gzip)")
                    loaded = True
                except Exception as e:
                    logging.warning(f"Failed to load {correction_type} (gzip): {e}")
            if not loaded:
                resolved_path = _resolve_correction_path(file_path)
                path_to_try = str(resolved_path) if resolved_path is not None else file_path
                try:
                    self.corrections[correction_type] = CorrectionSet.from_file(path_to_try)
                    logging.debug(f"Loaded {correction_type} corrections from {path_to_try}")
                    loaded = True
                except Exception as e:
                    err_msg = str(e).lower()
                    if "monotone" in err_msg or "monotonic" in err_msg:
                        cs = _load_correction_file_with_edges_fix(file_path)
                        if cs is not None:
                            self.corrections[correction_type] = cs
                            logging.debug(
                                f"Loaded {correction_type} corrections from {file_path} "
                                "(applied bin-edge fix for non-monotonic edges)"
                            )
                            loaded = True
                    if not loaded:
                        logging.warning(f"Failed to load {correction_type} corrections: {e}")

    # ------------------------------------------------------------------
    # EWK NLO correction of V+jets as a function of the generator-level boson pT
    # (Run2 EWKfactory_20xx.py getEWKW/getEWKZ). Table: data/corrections/ewk_nlo.yaml,
    # enabled with corrections.ewkNLO in the year config.
    # ------------------------------------------------------------------
    def _load_ewk_table(self) -> Optional[Dict[str, Any]]:
        """Read corrections.ewkNLO (yaml: samples, edges, w, z); None if not configured or unreadable."""
        path = self.config.get("corrections", {}).get("ewkNLO")
        if not path:
            return None
        resolved = _resolve_correction_path(str(path))
        try:
            import yaml
            with open(resolved if resolved is not None else path) as f:
                raw = yaml.safe_load(f)
            edges = np.asarray(raw["edges"], dtype=float)
            table = {
                "edges": edges,
                "w": np.asarray(raw["w"], dtype=float),
                "z": np.asarray(raw["z"], dtype=float),
                "samples": {k: [str(x) for x in v] for k, v in raw["samples"].items()},
                "lhe_fallback": bool(raw.get("lhe_vpt_fallback", False)),
            }
            for kind in ("w", "z"):
                if len(table[kind]) != len(edges) + 1:
                    raise ValueError(f"'{kind}' has {len(table[kind])} values for {len(edges)} edges (need edges + 1)")
            return table
        except Exception as exc:
            self._fallback_or_raise(f"Could not load the EWK NLO table {path}: {exc}", exc)
            return None

    def _ewk_boson_kind(self) -> Optional[str]:
        """'w' or 'z' when this run's sample (config.data.sample_name) starts with one of the yaml prefixes, else None."""
        if self._ewk_table is None:
            return None
        data_cfg = self.config.get("data", {})
        if data_cfg.get("is_data", False):
            return None
        name = str(data_cfg.get("sample_name") or "")
        if not name:
            self._warn_no_sample_name()
            return None
        for kind in ("w", "z"):
            if any(name.startswith(prefix) for prefix in self._ewk_table["samples"].get(kind, [])):
                return kind
        return None

    @staticmethod
    def _gen_boson_pt(events: ak.Array, kind: str):
        """pT of the first last-copy generator W ('w': |pdgId| == 24) or Z ('z': pdgId == 23) per event.

        Returns (pt, has_boson) as numpy arrays, or None when the GenPart branches are missing. Works on flat NanoAOD
        branches (GenPart_pdgId, ...) and on NanoEvents records (events.GenPart). The isLastCopy flag is statusFlags
        bit 13 (hasFlags is not available on flat arrays).
        """
        fields = events.fields
        if "GenPart_pdgId" in fields and "GenPart_statusFlags" in fields and "GenPart_pt" in fields:
            pdg, flags, pt = events["GenPart_pdgId"], events["GenPart_statusFlags"], events["GenPart_pt"]
        elif "GenPart" in fields:
            gp = events["GenPart"]
            pdg, flags, pt = gp["pdgId"], gp["statusFlags"], gp["pt"]
        else:
            return None
        target = 24 if kind == "w" else 23
        last_copy = np.bitwise_and(ak.values_astype(flags, np.int64), 1 << 13) != 0
        boson_pt = ak.firsts(pt[(abs(pdg) == target) & last_copy])
        has = ~ak.is_none(boson_pt)
        return (np.asarray(ak.to_numpy(ak.fill_none(boson_pt, 0.0)), dtype=float),
                np.asarray(ak.to_numpy(has), dtype=bool))

    def get_ewk_weights(self, events: ak.Array) -> Optional[Dict[str, np.ndarray]]:
        """EWK NLO factor (central, up, down) per event for W+jets / Z+jets / DY samples, None when it does not apply.

        Applies to MC samples whose name (config.data.sample_name) starts with a prefix of the ewk_nlo.yaml `samples`
        block; the W table is used for W samples and the Z table for Z and DY samples, looked up in the generator-level
        boson pT. Events without a generator boson (or a NaN factor) get 1.0 (or, with lhe_vpt_fallback in the yaml, the
        factor at LHE_Vpt when it is > 0). The uncertainty is +/-100% of the correction, symmetric around the nominal:
        down = 1 (correction switched off), up = 2 * central - 1 (events without a boson stay at 1).
        """
        kind = self._ewk_boson_kind()
        if kind is None:
            return None
        got = self._gen_boson_pt(events, kind)
        if got is None:
            self._fallback_or_raise(
                f"EWK NLO correction needs GenPart_pdgId/statusFlags/pt for sample "
                f"'{self.config['data'].get('sample_name')}' but they are missing; using weight 1")
            return None
        pt, has = got
        tab = self._ewk_table
        if tab["lhe_fallback"] and "LHE_Vpt" in events.fields:
            # events whose GenPart has no last-copy boson (the gamma*/Z is not stored in ~5% of DY events): use LHE_Vpt
            lhe = np.asarray(ak.to_numpy(ak.fill_none(events["LHE_Vpt"], 0.0)), dtype=float)
            use = ~has & (lhe > 0)
            pt, has = np.where(use, lhe, pt), has | use
        central = tab[kind][np.digitize(pt, tab["edges"])]
        central = np.where(has & ~np.isnan(central), central, 1.0)
        return {"central": central, "up": 2.0 * central - 1.0, "down": np.ones_like(central)}

    # ------------------------------------------------------------------
    # Top pT reweighting of ttbar (TOP-23-008 Sec. 5.7): NNLO QCD + NLO EW / NLO POWHEG fit at 13 TeV times the
    # 13 -> 13.6 TeV extrapolation, per top and antitop. Parameters: data/corrections/top_pt.yaml,
    # enabled with corrections.topPt in the year config.
    # ------------------------------------------------------------------
    def _load_top_pt_config(self) -> Optional[Dict[str, Any]]:
        """Read corrections.topPt (yaml: samples, nnlo, ext, pt_max); None if not configured or unreadable."""
        path = self.config.get("corrections", {}).get("topPt")
        if not path:
            return None
        resolved = _resolve_correction_path(str(path))
        try:
            import yaml
            with open(resolved if resolved is not None else path) as f:
                raw = yaml.safe_load(f)
            return {
                "samples": [str(x) for x in raw["samples"]],
                "nnlo": {k: float(raw["nnlo"][k]) for k in ("a", "b", "c", "d")},
                "ext": {k: float(raw["ext"][k]) for k in ("p0", "p1")},
                "pt_max": float(raw.get("pt_max", 500.0)),
            }
        except Exception as exc:
            self._fallback_or_raise(f"Could not load the top pT reweighting config {path}: {exc}", exc)
            return None

    def _top_pt_applies(self) -> bool:
        """True for MC whose sample name (config.data.sample_name) starts with one of the yaml `samples` prefixes."""
        if self._top_pt_cfg is None:
            return False
        data_cfg = self.config.get("data", {})
        if data_cfg.get("is_data", False):
            return False
        name = str(data_cfg.get("sample_name") or "")
        if not name:
            self._warn_no_sample_name()
            return False
        return any(name.startswith(p) for p in self._top_pt_cfg["samples"])

    def _warn_no_sample_name(self) -> None:
        """MC without config.data.sample_name: the sample-specific corrections (EWK NLO, top pT) silently do nothing, so say so once
        (raise under corrections.strict). Pass --sample-name, or an input whose path or file name carries the dataset name."""
        if getattr(self, "_warned_no_sample_name", False):
            return
        self._warned_no_sample_name = True
        self._fallback_or_raise(
            "MC input without a sample name (config.data.sample_name): the EWK NLO (W/Z/DY) and top pT (tt-bar) weights are NOT applied "
            "(weight 1). Pass --sample-name <dataset>, or use an input whose path or file name carries the dataset name.")

    @staticmethod
    def _gen_top_pts(events: ak.Array):
        """pT of the first last-copy generator top (pdgId 6) and antitop (-6) per event.

        Returns (pt_top, pt_antitop, has_both) as numpy arrays, or None when the GenPart branches are missing.
        Same GenPart access as _gen_boson_pt (flat NanoAOD branches or NanoEvents records; isLastCopy = statusFlags
        bit 13). The AN extrapolation fit used status-62 tops; the last copy is used here, as for the EWK correction.
        """
        fields = events.fields
        if "GenPart_pdgId" in fields and "GenPart_statusFlags" in fields and "GenPart_pt" in fields:
            pdg, flags, pt = events["GenPart_pdgId"], events["GenPart_statusFlags"], events["GenPart_pt"]
        elif "GenPart" in fields:
            gp = events["GenPart"]
            pdg, flags, pt = gp["pdgId"], gp["statusFlags"], gp["pt"]
        else:
            return None
        last_copy = np.bitwise_and(ak.values_astype(flags, np.int64), 1 << 13) != 0
        top = ak.firsts(pt[(pdg == 6) & last_copy])
        anti = ak.firsts(pt[(pdg == -6) & last_copy])
        has = ~ak.is_none(top) & ~ak.is_none(anti)
        to_np = lambda a: np.asarray(ak.to_numpy(ak.fill_none(a, 0.0)), dtype=float)
        return to_np(top), to_np(anti), np.asarray(ak.to_numpy(has), dtype=bool)

    def get_top_pt_weights(self, events: ak.Array) -> Optional[Dict[str, np.ndarray]]:
        """Top pT weight (central, up, down) per event for ttbar samples, None when it does not apply.

        SF(t) = SF_nnlo(pT) * SF_ext(pT) with pT capped at pt_max; central = sqrt(SF(t) * SF(tbar)). Events without a
        generator top and antitop get 1.0. Uncertainty (AN Sec. 6.2): down = 1 (uncorrected), up = 2 * central - 1
        (the difference to the uncorrected shape, symmetrised around the nominal).
        """
        if not self._top_pt_applies():
            return None
        got = self._gen_top_pts(events)
        if got is None:
            self._fallback_or_raise(
                f"Top pT reweighting needs GenPart_pdgId/statusFlags/pt for sample "
                f"'{self.config['data'].get('sample_name')}' but they are missing; using weight 1")
            return None
        pt_t, pt_tbar, has = got
        cfg = self._top_pt_cfg
        n, e = cfg["nnlo"], cfg["ext"]

        def sf(pt):
            x = np.minimum(pt, cfg["pt_max"])
            return (n["a"] * np.exp(n["b"] * x) + n["c"] * x + n["d"]) * (e["p0"] + e["p1"] * x)

        central = np.where(has, np.sqrt(sf(pt_t) * sf(pt_tbar)), 1.0)
        return {"central": central, "up": 2.0 * central - 1.0, "down": np.ones_like(central)}

    def get_jet_id_mask(self, events: ak.Array) -> Optional[ak.Array]:
        """
        Per-jet tight jet-ID pass/fail mask from the BTV jetid CorrectionSet
        (config.corrections.jetid; config.corrections.jetid_name selects the WP,
        default AK4PUPPI_Tight — NOT TightLeptonVeto, since this analysis
        already does dedicated jet-lepton dR cleaning in objects.py
        (clean_jets_from_leptons), so TightLeptonVeto's built-in lepton veto
        would duplicate that; see https://twiki.cern.ch/twiki/bin/view/CMS/JetID13p6TeV).
        Evaluated on the raw per-jet energy-fraction/multiplicity branches
        (Jet_chHEF, Jet_neHEF, Jet_chEmEF, Jet_neEmEF, Jet_muEF,
        Jet_chMultiplicity, Jet_neMultiplicity — all present in NanoAODv15;
        "multiplicity" input is derived as chMultiplicity + neMultiplicity per
        the JSON's own description). Returns None if unconfigured/unavailable/
        any required branch is missing, so callers can fall back to no jet-ID
        cut (same as before this correction existed) rather than silently
        zeroing out jets. Set config.corrections.strict: true to raise
        instead of falling back (see CorrectionManager._fallback_or_raise).
        """
        corr = self._get_correction_by_name("jetid", "jetid_name", ("AK4PUPPI_Tight",))
        if corr is None:
            return self._fallback_or_raise("jet-ID correction not configured/loaded (config.corrections.jetid)")
        required = ("Jet_eta", "Jet_chHEF", "Jet_neHEF", "Jet_chEmEF",
                    "Jet_neEmEF", "Jet_muEF", "Jet_chMultiplicity", "Jet_neMultiplicity")
        missing = [b for b in required if b not in events.fields]
        if missing:
            return self._fallback_or_raise(f"jet-ID: missing required branches {missing}")
        try:
            eta = events["Jet_eta"]
            chHEF = events["Jet_chHEF"]
            neHEF = events["Jet_neHEF"]
            chEmEF = events["Jet_chEmEF"]
            neEmEF = events["Jet_neEmEF"]
            muEF = events["Jet_muEF"]
            chMult = events["Jet_chMultiplicity"]
            neMult = events["Jet_neMultiplicity"]
            multiplicity = chMult + neMult
            result = self._evaluate_correction_jagged_or_flat(
                corr, events["Jet_pt"],
                eta, chHEF, neHEF, chEmEF, neEmEF, muEF, chMult, neMult, multiplicity,
            )
            if result is None:
                return self._fallback_or_raise("jet-ID correction evaluation returned None")
            return ak.values_astype(result, bool) if not isinstance(result, bool) else result
        except Exception as e:
            return self._fallback_or_raise(f"Failed to evaluate jet ID correction: {e}", exc=e)

    def get_pileup_weight(
        self,
        events: ak.Array,
        systematic: str = "central"
    ) -> ak.Array:
        """
        Get pileup reweighting factors using correctionlib.

        Uses NanoAOD branch Pileup_nTrueInt and the first correction in the pileup
        CorrectionSet (e.g. Collisions*_goldenJSON). Variation: "nominal" for central,
        "up"/"down" if supported by the file.
        """
        if "pileup" not in self.corrections:
            logging.warning("Pileup corrections not available")
            return ak.ones_like(events.event, dtype=float)

        try:
            # NanoAOD: flat branch Pileup_nTrueInt (number of true interactions)
            pileup = getattr(events, "Pileup_nTrueInt", None)
            if pileup is None:
                pileup = events["Pileup_nTrueInt"] if "Pileup_nTrueInt" in events.fields else None
            if pileup is None:
                logging.warning("Pileup_nTrueInt not found in events, using unit weights")
                return ak.ones_like(events.event, dtype=float)

            cs = self.corrections["pileup"]
            # Use name from config (e.g. Collisions2022_355100_357900_eraBCD_GoldenJson) or first key
            corr_name = self.config.get("corrections", {}).get("pileup_name")
            if not corr_name or corr_name not in cs:
                corr_name = next(iter(cs.keys()), None)
            if corr_name is None:
                return ak.ones_like(pileup, dtype=float)
            corr = cs[corr_name]

            # Map "central" -> "nominal"; use "up"/"down" if correction supports it
            variation = "nominal" if systematic == "central" else systematic
            n_true_int = np.asarray(ak.to_numpy(pileup), dtype=float)
            try:
                weights = np.asarray(corr.evaluate(n_true_int, variation), dtype=float)
                return ak.Array(weights)
            except Exception:
                # Fallback to nominal if up/down not supported
                if variation != "nominal":
                    try:
                        weights = np.asarray(corr.evaluate(n_true_int, "nominal"), dtype=float)
                        return ak.Array(weights)
                    except Exception:
                        pass
                raise

        except Exception as e:
            logging.warning(f"Failed to apply pileup correction: {e}")
            return ak.ones_like(events.event, dtype=float)

    def _evaluate_correction_jagged_or_flat(self, corr, count_ref: ak.Array, *eval_args) -> Optional[ak.Array]:
        """
        Coffea/correctionlib pattern: try evaluate with jagged arrays first, else flatten -> evaluate -> unflatten.
        See: https://coffea-hep.readthedocs.io/en/latest/notebooks/applying_corrections.html
        count_ref: array (e.g. objects.pt) used to get per-event counts for unflatten.
        eval_args: arguments to corr.evaluate(*eval_args); can be jagged or scalars.
        Returns result as ak.Array matching count_ref structure, or None on failure.
        """
        if corr is None:
            return None
        try:
            result = corr.evaluate(*eval_args)
            if isinstance(result, ak.Array):
                return result
        except Exception:
            pass
        try:
            flat_args = []
            for a in eval_args:
                if isinstance(a, (ak.Array, np.ndarray)):
                    flat_args.append(np.asarray(ak.ravel(a)))
                else:
                    flat_args.append(a)
            result = np.asarray(corr.evaluate(*flat_args), dtype=float)
            try:
                counts = np.asarray(ak.num(count_ref, axis=1))
            except Exception:
                return ak.Array(result)
            if len(counts) > 0 and int(counts.sum()) == len(result):
                return ak.unflatten(result, counts)
            return ak.Array(result)
        except Exception:
            return None

    def _get_correction_by_name(self, cs_key: str, name_key: str, fallback_names: tuple = ()):
        """Return correction from CorrectionSet by config name, or first key. Avoids 'in cs' which can raise."""
        if cs_key not in self.corrections:
            return None
        cs = self.corrections[cs_key]
        name = self.config.get("corrections", {}).get(name_key)
        if name:
            try:
                return cs[name]
            except (IndexError, KeyError, TypeError):
                pass
        for fb in fallback_names:
            try:
                return cs[fb]
            except (IndexError, KeyError, TypeError):
                continue
        try:
            keys = list(cs.keys()) if hasattr(cs, "keys") else []
            if keys:
                return cs[keys[0]]
        except Exception:
            pass
        return None

    # ------------------------------------------------------------------
    # YAML-driven per-object scale factors (muon ID/iso, electron ID, electron HLT)
    #
    # Config block (top level of configs/{year}.yaml):
    #   lepton_sf:
    #     <sf_kind>:                 # muon | electron_id | electron_hlt
    #       <object_collection>:     # e.g. tight_muons, z_sublead_electrons
    #         - file: <key under corrections:>   # correction file path key
    #           name: <correction name inside that file>
    #           pt_range: [min, max]             # optional; SF = 1 outside (component not applicable)
    #           inputs: [...]                    # evaluate() args in order; "$pt", "$eta",
    #                                            # "$abseta", "$syst" are substituted, anything
    #                                            # else is passed through as a literal
    #           syst: {central: .., up: .., down: ..}   # string for "$syst"
    # Components for an object are multiplied. Every missing key / unknown
    # correction / failed evaluate raises (no silent fallback to 1.0).
    # ------------------------------------------------------------------
    _SF_COMPONENT_KEYS = ("file", "name", "inputs", "syst")

    def _sf_components(self, sf_kind: str, collection: str) -> list:
        try:
            components = self.config["lepton_sf"][sf_kind][collection]
        except (KeyError, TypeError) as e:
            raise KeyError(
                f"config is missing lepton_sf.{sf_kind}.{collection} "
                f"(YAML-driven scale factors, see CorrectionManager._sf_components)"
            ) from e
        if not isinstance(components, list):
            raise TypeError(f"lepton_sf.{sf_kind}.{collection} must be a list of components")
        for comp in components:
            missing = [k for k in self._SF_COMPONENT_KEYS if k not in comp]
            if missing:
                raise KeyError(f"lepton_sf.{sf_kind}.{collection} component {comp} missing keys {missing}")
        return components

    def _sf_correction(self, comp: dict):
        file_key, name = comp["file"], comp["name"]
        if file_key not in self.corrections:
            raise KeyError(
                f"correction file '{file_key}' (corrections.{file_key}) is not loaded; "
                f"check the path and that correctionlib can read it"
            )
        cs = self.corrections[file_key]
        try:
            return cs[name]
        except (IndexError, KeyError) as e:
            keys = list(cs.keys()) if hasattr(cs, "keys") else []
            raise KeyError(f"correction '{name}' not in {file_key}; available: {keys}") from e

    def _evaluate_sf_components(
        self, objects_: ak.Array, sf_kind: str, collection: str
    ) -> Dict[str, ak.Array]:
        """Return {"central","up","down"} jagged SFs (product over YAML components)."""
        components = self._sf_components(sf_kind, collection)
        pt_j = objects_.pt
        counts = np.asarray(ak.num(pt_j, axis=1))
        flat_pt = np.asarray(ak.ravel(pt_j), dtype=float)
        flat_eta = np.asarray(ak.ravel(objects_.eta), dtype=float)
        flat_abseta = np.abs(flat_eta)
        # $sceta: supercluster eta (electrons, objects.electron_sceta); only the collections that carry it
        flat_sceta = np.asarray(ak.ravel(objects_.sceta), dtype=float) if "sceta" in ak.fields(objects_) else None
        out = {k: np.ones(len(flat_pt), dtype=float) for k in ("central", "up", "down")}
        if len(flat_pt) > 0:
            for comp in components:
                corr = self._sf_correction(comp)
                lo, hi = comp.get("pt_range", (-np.inf, np.inf))
                mask = (flat_pt >= lo) & (flat_pt < hi)
                if not np.any(mask):
                    continue
                subst = {"$pt": flat_pt[mask], "$eta": flat_eta[mask], "$abseta": flat_abseta[mask]}
                if "$sceta" in comp["inputs"]:
                    if flat_sceta is None:
                        raise KeyError(f"lepton_sf.{sf_kind}.{collection}: $sceta needs a 'sceta' field on the collection")
                    subst["$sceta"] = flat_sceta[mask]
                for key in ("central", "up", "down"):
                    syst_str = comp["syst"][key]
                    args = [
                        syst_str if a == "$syst" else subst.get(a, a) if isinstance(a, str) else a
                        for a in comp["inputs"]
                    ]
                    out[key][mask] *= np.asarray(corr.evaluate(*args), dtype=float)
        return {k: ak.unflatten(v, counts) for k, v in out.items()}

    def get_muon_sf_nominal_up_down(
        self, muons: ak.Array, collection: str = "tight_muons"
    ) -> Dict[str, ak.Array]:
        return self._evaluate_sf_components(muons, "muon", collection)

    def get_muon_sf(
        self, muons: ak.Array, systematic: str = "central", collection: str = "tight_muons"
    ) -> ak.Array:
        return self.get_muon_sf_nominal_up_down(muons, collection)[systematic]

    def get_electron_sf_nominal_up_down(
        self, electrons: ak.Array, collection: str = "tight_electrons"
    ) -> Dict[str, ak.Array]:
        return self._evaluate_sf_components(electrons, "electron_id", collection)

    def get_electron_sf(
        self, electrons: ak.Array, systematic: str = "central", collection: str = "tight_electrons"
    ) -> ak.Array:
        return self.get_electron_sf_nominal_up_down(electrons, collection)[systematic]

    def lepton_id_event_weights(
        self, objects: Dict[str, Any], flavor: str, n_events: int
    ) -> Tuple[ak.Array, ak.Array, ak.Array]:
        """Per-event (central, up, down) lepton ID SF of one flavour ("muon" or "electron").

        Product of the tight_<flavor>s SF over the tight leptons, times the z_sublead_<flavor>s (loose) SF of the
        Z-candidate sub-leading lepton. The Z(ll) selection requires the sub-leading lepton to be loose only, so it
        gets the loose SF alone: when it is also tight (is_tight, from objects.build_z_candidates) it is in
        tight_<flavor>s too, and its tight SF is divided out again. Until 09.12.2026 such a lepton got both SFs
        (69 % of the 2024 Z(ee) events have two tight electrons: Z(ee) MC 2.3 % low with the cut-based SFs alone, 7.6 %
        with cut-based x MVA x reco). A sub-leading collection without is_tight keeps that old product (as in
        event-selection files written before the fix).
        """
        var_func = self.get_muon_sf_nominal_up_down if flavor == "muon" else self.get_electron_sf_nominal_up_down
        keys = ("central", "up", "down")
        out = [np.ones(n_events, dtype=float) for _ in keys]
        tight = objects.get(f"tight_{flavor}s")
        if tight is not None and len(ak.ravel(tight.pt)) > 0:
            var = var_func(tight, collection=f"tight_{flavor}s")
            out = [np.asarray(ak.to_numpy(self._per_event_product(var[k])), dtype=float) for k in keys]
        sub = objects.get(f"z_sublead_{flavor}s")
        if sub is not None and len(ak.ravel(sub.pt)) > 0:
            zvar = var_func(sub, collection=f"z_sublead_{flavor}s")
            if "is_tight" in ak.fields(sub):
                tvar = var_func(sub, collection=f"tight_{flavor}s")
                zvar = {k: ak.where(sub.is_tight, zvar[k] / tvar[k], zvar[k]) for k in keys}
            out = [o * np.asarray(ak.to_numpy(self._per_event_product(zvar[k])), dtype=float) for o, k in zip(out, keys)]
        return tuple(ak.Array(o) for o in out)

    def get_electronHLT_sf_nominal_up_down(
        self, electrons: ak.Array, collection: str = "tight_electrons"
    ) -> Dict[str, ak.Array]:
        return self._evaluate_sf_components(electrons, "electron_hlt", collection)

    def get_electronHLT_sf(
        self, electrons: ak.Array, systematic: str = "central", collection: str = "tight_electrons"
    ) -> ak.Array:
        return self.get_electronHLT_sf_nominal_up_down(electrons, collection)[systematic]

    def _get_metHLT_sf_correction(self):
        """Return the MET-HLT-SF correction evaluator from the loaded CorrectionSet."""
        if "metHlt" not in self.corrections:
            return None
        cs = self.corrections["metHlt"]
        for name in ("MET-HLT-SF", "met_hlt_sf", "met_hlt"):
            try:
                return cs[name]
            except (IndexError, KeyError, TypeError):
                continue
        if hasattr(cs, "keys"):
            first = next(iter(cs.keys()), None)
            if first is not None:
                return cs[first]
        return None

    def get_metHLT_sf_nominal_up_down(self, recoil: ak.Array) -> Dict[str, ak.Array]:
        """
        Get MET trigger scale factors as central, up, and down.
        Uses MET-HLT-SF with ValType sf/sfup/sfdown. Signature: evaluate(val_type, recoil).
        Per-event (flat), unlike per-object electron/muon SFs.
        """
        ones = ak.ones_like(recoil, dtype=float)
        out = {"central": ones, "up": ones, "down": ones}
        corr = self._get_metHLT_sf_correction()
        if corr is None or len(ak.ravel(recoil)) == 0:
            return out
        flat_recoil = np.asarray(ak.ravel(recoil), dtype=float)
        for val_type, key in [("sf", "central"), ("sfup", "up"), ("sfdown", "down")]:
            try:
                val = np.asarray(corr.evaluate(val_type, flat_recoil), dtype=float)
                out[key] = ak.Array(val)
            except Exception as e:
                logging.warning(f"MET HLT SF evaluate failed for {val_type}: {e}")
        return out

    def get_metHLT_sf(
        self,
        recoil: ak.Array,
        systematic: str = "central",
    ) -> ak.Array:
        """Get MET trigger scale factors (central, up, or down)."""
        var = self.get_metHLT_sf_nominal_up_down(recoil)
        if systematic == "up":
            return var["up"]
        if systematic == "down":
            return var["down"]
        return var["central"]

    # sf_wp letter (config.btagging.sf_wp) -> efficiency-map histogram suffix
    # (scripts/btag/btag_efficiency_slimmer.py's WORKING_POINTS: lwp/mwp/twp) and
    # -> the config.btagging discriminant-threshold key for that same WP.
    _EFF_MAP_WP_SUFFIX = {"L": "lwp", "M": "mwp", "T": "twp", "XT": "xtwp", "XXT": "xxtwp"}
    _WP_SCORE_KEY = {"L": "score_loose", "M": "score", "T": "score_tight", "XT": "score_xtight", "XXT": "score_xxtight"}
    # Maps every efficiency file must have; the XT/XXT maps are optional (loaded when present; using sf_wp XT/XXT with a
    # file without them fails at the lookup).
    _EFF_MAP_REQUIRED = ("lwp", "mwp", "twp")
    _EFF_MAP_OPTIONAL = ("xtwp", "xxtwp")

    def _load_btag_efficiency_maps(self) -> Optional[Dict[str, Any]]:
        """
        Load the MC-truth tagging-efficiency map (config.btagging.efficiency_map,
        a plain ROOT file from scripts/btag/btag_efficiency_slimmer.py +
        btag_efficiency_maker.py — NOT a correctionlib JSON, loaded via uproot).

        Returns {"b": {"lwp": (eff_2d, eta_edges, pt_edges), "mwp": ..., "twp": ...},
                 "c": {...}, "light": {...}} or None if unavailable/unconfigured.
        Cached after first call (lazy, since this needs the full BTV fixed-WP
        reweighting formula, which isn't always exercised).
        """
        if self._btag_efficiency_maps_loaded:
            return self._btag_efficiency_maps
        self._btag_efficiency_maps_loaded = True

        file_path = self.config.get("btagging", {}).get("efficiency_map")
        if not file_path:
            return None
        resolved = _resolve_correction_path(file_path)
        path_to_open = str(resolved) if resolved is not None else file_path
        import uproot
        maps: Dict[str, Any] = {}
        with uproot.open(path_to_open) as f:
            for flavor in ("b", "c", "light"):
                maps[flavor] = {}
                for wp_suffix in self._EFF_MAP_REQUIRED + self._EFF_MAP_OPTIONAL:
                    name = f"hist_{flavor}_efficiency_{wp_suffix}"
                    if wp_suffix in self._EFF_MAP_OPTIONAL and name not in f:
                        continue
                    hist = f[name]
                    eff = hist.values()
                    eta_edges = hist.axis(0).edges()
                    pt_edges = hist.axis(1).edges()
                    maps[flavor][wp_suffix] = (eff, eta_edges, pt_edges)
            # Per-process-group maps (hist_<flavor>_efficiency_<wp>__<group>, written by btag_efficiency_maker.py when the
            # slimmer inputs carry process groups). Optional: files without them only have the inclusive maps above.
            group_maps: Dict[str, Dict[str, Any]] = {}
            pattern = re.compile(r"^hist_(b|c|light)_efficiency_(lwp|mwp|twp|xtwp|xxtwp)__(.+?)(?:;\d+)?$")
            for key in f.keys():
                m = pattern.match(key)
                if not m:
                    continue
                flavor, wp_suffix, group = m.groups()
                hist = f[key]
                group_maps.setdefault(group, {}).setdefault(flavor, {})[wp_suffix] = (
                    hist.values(), hist.axis(0).edges(), hist.axis(1).edges())
        self._btag_efficiency_maps = maps
        self._btag_efficiency_group_maps = {
            g: gm for g, gm in group_maps.items()
            if all(fl in gm and all(w in gm[fl] for w in self._EFF_MAP_REQUIRED) for fl in ("b", "c", "light"))}
        logging.debug(f"Loaded b-tag efficiency maps from {path_to_open} "
                      f"(process groups: {sorted(self._btag_efficiency_group_maps)})")
        return self._btag_efficiency_maps

    @staticmethod
    def btag_efficiency_group(sample_name: Optional[str], groups_cfg: Optional[Dict[str, Any]]) -> Optional[str]:
        """Process group of a sample for the b-tag efficiency maps: the first group of `btagging.efficiency_groups`
        (group -> list of sample-name prefixes) with a prefix matching the sample name, else None (inclusive map)."""
        name = str(sample_name or "")
        if not name or not groups_cfg:
            return None
        for group, prefixes in groups_cfg.items():
            if any(name.startswith(str(prefix)) for prefix in (prefixes or [])):
                return str(group)
        return None

    def _btag_efficiency_maps_for_sample(self, maps: Dict[str, Any]) -> Dict[str, Any]:
        """The efficiency maps to use for this run's sample: the sample's process-group maps when
        config.btagging.efficiency_per_group is true and the file has them, else the inclusive maps."""
        btag_cfg = self.config.get("btagging", {})
        if not btag_cfg.get("efficiency_per_group", False):
            return maps
        sample_name = self.config.get("data", {}).get("sample_name")
        group = self.btag_efficiency_group(sample_name, btag_cfg.get("efficiency_groups"))
        if group is None:
            # A missing sample name (e.g. an input named <uuid>.root) would otherwise fall back to the inclusive map silently
            if not sample_name and not getattr(self, "_btag_eff_warned_no_sample", False):
                self._btag_eff_warned_no_sample = True
                logging.warning("btagging.efficiency_per_group is on but the sample name is unknown (config.data.sample_name; "
                                "pass --sample-name for inputs named <uuid>.root): using the inclusive efficiency map")
            return maps
        if group in self._btag_efficiency_group_maps:
            return self._btag_efficiency_group_maps[group]
        if group not in self._btag_eff_warned_groups:
            self._btag_eff_warned_groups.add(group)
            logging.warning(f"btagging.efficiency_per_group is on but the efficiency map has no '{group}' group "
                            f"(have {sorted(self._btag_efficiency_group_maps)}); using the inclusive map")
        return maps

    def _lookup_btag_efficiency(
        self,
        flavor_flat: np.ndarray,
        eta: np.ndarray,
        pt: np.ndarray,
        wp_suffix: str,
    ) -> Optional[np.ndarray]:
        """Per-jet MC-truth tagging efficiency at the given working point, from
        the loaded efficiency map. `eta` is SIGNED (map binning is signed eta,
        matching the real Run2 production maps), `flavor_flat` is hadronFlavour
        (5=b, 4=c, else=light). Returns None if the map isn't available."""
        maps = self._load_btag_efficiency_maps()
        if maps is None:
            return None
        maps = self._btag_efficiency_maps_for_sample(maps)
        eff_out = np.zeros(len(pt), dtype=float)
        for flavor, flav_vals in (("b", (5,)), ("c", (4,)), ("light", None)):
            if flav_vals is not None:
                mask = np.isin(flavor_flat, flav_vals)
            else:
                mask = ~np.isin(flavor_flat, (4, 5))
            if not np.any(mask):
                continue
            eff_2d, eta_edges, pt_edges = maps[flavor][wp_suffix]
            eta_idx = np.clip(np.digitize(eta[mask], eta_edges) - 1, 0, len(eta_edges) - 2)
            pt_idx = np.clip(np.digitize(pt[mask], pt_edges) - 1, 0, len(pt_edges) - 2)
            eff_out[mask] = eff_2d[eta_idx, pt_idx]
        return eff_out

    def _btag_extra_sf(self, flavor: np.ndarray, pt: np.ndarray, systematic: str) -> Optional[np.ndarray]:
        """Per-jet extra factor k on the fixed-WP SF of c (hadronFlavour 4) and light (0) jets, from config
        btagging.extra_sf = {pt_edges, c, c_unc, light, light_unc}: values per jet-pT bin (pt_edges are the lower bin
        edges; below the first edge the first bin is used, the last bin is open-ended). b-jets get 1. For the
        systematic "up"/"down" the factor is k +/- unc, so the k uncertainty rides on the existing b-tag variations
        (weight_btag_mistag for the c+light component). Switched by the single boolean btagging.apply_extra_sf:
        None (no extra factor) unless it is true; true without an extra_sf block is a config error."""
        btag = self.config.get("btagging", {})
        if not btag.get("apply_extra_sf", False):
            return None
        cfg = btag.get("extra_sf")
        if not cfg:
            raise ValueError("btagging.apply_extra_sf is true but the config has no btagging.extra_sf block")
        if not getattr(self, "_extra_sf_logged", False):
            logging.info("b-tag: extra c/light tag-rate factor applied on the BTV SFs (btagging.extra_sf): %s", cfg)
            self._extra_sf_logged = True
        edges = np.asarray(cfg["pt_edges"], dtype=float)
        idx = np.clip(np.searchsorted(edges, np.asarray(pt, dtype=float), side="right") - 1, 0, len(edges) - 1)
        sign = 1.0 if systematic == "up" else (-1.0 if systematic == "down" else 0.0)
        k = np.ones(len(pt), dtype=float)
        for flav_mask, key in ((np.asarray(flavor) == 4, "c"), ((np.asarray(flavor) != 4) & (np.asarray(flavor) != 5), "light")):
            vals = np.asarray(cfg.get(key, [1.0] * len(edges)), dtype=float)
            unc = np.asarray(cfg.get(f"{key}_unc", [0.0] * len(edges)), dtype=float)
            if len(vals) != len(edges) or len(unc) != len(edges):
                raise ValueError(f"btagging.extra_sf.{key}/{key}_unc need one value per pt_edges entry ({len(edges)})")
            k = np.where(flav_mask, vals[idx] + sign * unc[idx], k)
        return k

    def _btag_sf_config(self) -> Dict[str, Any]:
        """Read b-tag SF settings from config.btagging (config-driven, no hardcoding).

        sf_name: base correction name (e.g. 'particleNet', 'deepJet', 'UParTAK4').
        sf_type: 'shape'    -> continuous, correction '{sf_name}_shape',
                              evaluate(systematic, flavor, abseta, pt, discriminant).
                 'fixed_wp' -> per-WP, corrections '{sf_name}_comb' (flavor 4,5) and
                              '{sf_name}_light' (flavor 0),
                              evaluate(systematic, sf_wp, flavor, abseta, pt).
        sf_wp: WP letter (L/M/T/XT/XXT), required for fixed_wp.
        """
        btag = self.config.get("btagging", {})
        return {
            "name": btag.get("sf_name"),
            "type": btag.get("sf_type", "shape"),
            "wp": btag.get("sf_wp"),
        }

    def _get_btag_correction_by_name(self, name: str):
        """Look up a single correction inside the btagSF CorrectionSet by name."""
        if name is None or "btagSF" not in self.corrections:
            return None
        cs = self.corrections["btagSF"]
        try:
            return cs[name]
        except (IndexError, KeyError, TypeError):
            return None

    def _evaluate_btag_sf(
        self,
        jets: ak.Array,
        systematic: str,
        component: Optional[str] = None,
    ) -> Optional[ak.Array]:
        """
        B-tag SF for one systematic. Dispatches on config sf_type:
          shape    : one correction, evaluate(syst, flavor, abseta, pt, discr).
                     Returns the per-jet SF directly (continuous discriminant
                     already encodes tag status, no reweighting needed).
          fixed_wp : flavor {4,5} -> comb, flavor {0} -> light,
                     evaluate(syst, wp, flavor, abseta, pt); no discriminant.
                     Applies the full BTV fixed-WP reweighting formula when
                     an efficiency map is configured (config.btagging.
                     efficiency_map): per-jet factor is SF for tagged jets,
                     (1-SF*eff)/(1-eff) for untagged jets (same formula as the
                     Run2 reference, ExoPieUtils/scalefactortools/
                     btag_SFMaker.py::getJetWeight) — the per-event product
                     over ALL jets (not just tagged ones) is then the correct
                     event weight. Falls back to the raw per-jet SF (valid
                     only for tagged jets) if no efficiency map is available.

        `component` splits the per-jet factor into two independent weights,
        matching the Run2 reference's weightB/weightFakeB split
        (ExoPieAnalyzer/bbMETAnalyzer.py: `if flavlist[i] != 5: fakebWgt *=
        ... else: bWgt *= ...` — true b-jets vs everything else, each with
        its own product and its own up/down systematic, then multiplied
        together for the total b-tag weight):
          "true"   -> only true b-jets (hadronFlavour==5) get their real
                      factor; all other jets are set to 1.0 (no contribution).
          "mistag" -> only non-b jets (c and light) get their real factor;
                      b-jets are set to 1.0.
          None     -> no split, every jet contributes its own factor (used
                      internally when computing the un-split combined SF).
        Flavor: 0=udsg, 4=c, 5=b (hadronFlavour). Returns jagged per-jet
        factor array (multiply over all jets in the event) or None.
        """
        cfg = self._btag_sf_config()
        name = cfg["name"]
        if name is None:
            return None

        flavor = getattr(jets, "hadronFlavour", None)
        if flavor is None:
            flavor = ak.zeros_like(jets.pt, dtype=np.int32)
        eta_signed = np.asarray(ak.ravel(jets.eta), dtype=float)
        eta = np.abs(eta_signed)
        pt = np.asarray(ak.ravel(jets.pt), dtype=float)
        flavor_flat = np.asarray(ak.ravel(flavor), dtype=np.int32)
        n = len(pt)
        if n == 0:
            return ak.ones_like(jets.pt, dtype=float)
        counts = np.asarray(ak.num(jets.pt, axis=1))

        if cfg["type"] == "fixed_wp" and cfg["wp"] is not None:
            # Load outside the broad try/except below so a missing/corrupt
            # efficiency-map file raises instead of silently disabling the
            # fixed-WP reweighting formula.
            self._load_btag_efficiency_maps()

        try:
            if cfg["type"] == "shape":
                corr = self._get_btag_correction_by_name(f"{name}_shape")
                if corr is None:
                    return None
                discr = np.asarray(ak.ravel(jets.btagScore), dtype=float)
                sf = np.asarray(
                    corr.evaluate(systematic, flavor_flat, eta, pt, discr),
                    dtype=float,
                )
            elif cfg["type"] == "fixed_wp":
                wp = cfg["wp"]
                if wp is None:
                    return None
                comb = self._get_btag_correction_by_name(f"{name}_comb")
                light = self._get_btag_correction_by_name(f"{name}_light")
                if comb is None or light is None:
                    return None
                # comb handles heavy flavor (b=5, c=4); light handles udsg (0).
                # Evaluate the appropriate correction per jet flavor bucket.
                sf = np.ones(n, dtype=float)
                is_light = flavor_flat == 0
                is_heavy = ~is_light
                if np.any(is_heavy):
                    sf[is_heavy] = np.asarray(
                        comb.evaluate(
                            systematic, wp,
                            flavor_flat[is_heavy], eta[is_heavy], pt[is_heavy],
                        ),
                        dtype=float,
                    )
                if np.any(is_light):
                    sf[is_light] = np.asarray(
                        light.evaluate(
                            systematic, wp,
                            flavor_flat[is_light], eta[is_light], pt[is_light],
                        ),
                        dtype=float,
                    )

                # Extra data/MC tag-rate factors for c and light jets on top of the BTV SFs (config btagging.extra_sf,
                # on/off with btagging.apply_extra_sf), applied before the tagged/untagged formula so both terms use SF*k.
                extra = self._btag_extra_sf(flavor_flat, pt, systematic)
                if extra is not None:
                    sf = sf * extra

                wp_suffix = self._EFF_MAP_WP_SUFFIX.get(wp)
                score_key = self._WP_SCORE_KEY.get(wp)
                eff = (
                    self._lookup_btag_efficiency(flavor_flat, eta_signed, pt, wp_suffix)
                    if wp_suffix is not None and score_key is not None else None
                )
                if eff is not None:
                    discr = np.asarray(ak.ravel(jets.btagScore), dtype=float)
                    is_tagged = discr > self.config["btagging"][score_key]
                    safe_eff = np.clip(eff, 0.0, 0.999999)
                    untagged_factor = (1.0 - sf * safe_eff) / (1.0 - safe_eff)
                    sf = np.where(is_tagged, sf, untagged_factor)
            else:
                return None

            if sf.shape != (n,):
                return None

            if component == "true":
                sf = np.where(flavor_flat == 5, sf, 1.0)
            elif component == "mistag":
                sf = np.where(flavor_flat == 5, 1.0, sf)

            return ak.unflatten(ak.Array(sf), counts)
        except Exception:
            return None

    def get_btag_sf(
        self,
        jets: ak.Array,
        systematic: str = "central",
        component: Optional[str] = None,
    ) -> ak.Array:
        """
        Get b-tagging scale factors for one systematic (central/up/down).
        SF type (shape vs fixed_wp) and correction name driven by config.btagging.
        """
        ones = ak.ones_like(jets.pt, dtype=float)
        if not jets.pt.layout or len(ak.ravel(jets.pt)) == 0:
            return ones
        out = self._evaluate_btag_sf(jets, systematic, component=component)
        if out is not None:
            return out
        logging.warning("B-tag SF evaluate failed")
        return ones

    def get_btag_sf_nominal_up_down(
        self, jets: ak.Array, component: Optional[str] = None
    ) -> Dict[str, ak.Array]:
        """Get b-tag SF as central, up, down. `component`: "true" (true
        b-jets only) or "mistag" (c+light jets only) — see _evaluate_btag_sf."""
        ones = ak.ones_like(jets.pt, dtype=float)
        out = {"central": ones, "up": ones, "down": ones}
        if "btagSF" not in self.corrections:
            return out
        for key, syst in [("central", "central"), ("up", "up"), ("down", "down")]:
            val = self._evaluate_btag_sf(jets, syst, component=component)
            if val is not None:
                out[key] = val
        return out

    def _get_rho(self, events: ak.Array) -> Optional[np.ndarray]:
        """Get per-event rho (median energy density) from NanoAOD events."""
        for field in ("fixedGridRhoFastjetAll", "Rho_fixedGridRhoFastjetAll", "rho"):
            try:
                val = getattr(events, field, None)
                if val is None and field in events.fields:
                    val = events[field]
                if val is not None:
                    return np.asarray(ak.to_numpy(val), dtype=float)
            except Exception:
                continue
        return None

    # ------------------------------------------------------------------
    # JEC: proper jet-pT/mass rescaling + Type-1 MET recompute.
    #
    # NanoAOD's stored Jet_pt/Jet_mass are ALREADY JEC-corrected at central
    # production. The old get_jet_jec_weight_nominal_up_down (removed) took
    # the OLD, already-corrected Jet_pt as input to the L1L2L3Res compound
    # correction and used the result as a per-event WEIGHT — this silently
    # double-counted the correction (measured +37% inflation on a real DY
    # sample, scaling with njets) and never touched jet pt, so njets/n_bjets
    # category assignment never reflected any JEC update either.
    #
    # Per the official JERC recommendation (user-provided): "undo the
    # existing JECs and reapply the recommended versions" — i.e. recover
    # raw pt via Jet_rawFactor, then reapply the full chain from scratch.
    # Jet ID is unaffected by any of this: its energy-fraction branches
    # (Jet_chHEF etc.) are ratios invariant under the jet's overall pt/mass
    # rescaling, and get_jet_id_mask already reads them straight from
    # NanoAOD without recomputing — no interaction with the code below.
    #
    # JER smearing (MC only, since 11.12.2026): applied AFTER the JEC chain,
    # hybrid method (get_jer_factors): scaling with the matched GenJet
    # (dR < 0.2, |pt - genpt| < 3 sigma pt), stochastic otherwise. The same
    # smeared jets enter the jet collection and the Type-1 MET; JER up/down
    # vary the scale factor by its uncertainty.
    # ------------------------------------------------------------------

    def _evaluate_jec_chain(
        self,
        flat_raw_pt: np.ndarray,
        flat_eta: np.ndarray,
        flat_phi: np.ndarray,
        flat_area: np.ndarray,
        flat_rho: np.ndarray,
        flat_run: Optional[np.ndarray],
        is_data: bool,
        jes_source: Optional[str] = None,
        jes_direction: Optional[str] = None,
    ) -> Optional[np.ndarray]:
        """
        Per-jet JEC chain (Type1MET.pdf steps 3-6) on an ALREADY raw flat pT
        array (muon-subtracted when called from the Type-1 MET sum, full raw
        pT for the jet collection itself): L1FastJet -> L2Relative ->
        [L2L3Residual if data] -> [(1 +- source uncertainty) if
        jes_source given, else central/unvaried]. Returns the corrected
        flat pt array (same shape as flat_raw_pt), or None if the required
        individual (non-compound) correction entries aren't found.

        jes_source: None for central (JES-corrected, no variation). A
        regrouped-source name ("Absolute", "BBEC1_2024", ...) together with
        jes_direction ("up"/"down") applies that source's fractional
        uncertainty via Regrouped_{source} (correctionlib "up"/"down"
        systematic on that single correction object) instead of the
        unvaried chain — used only by the 11-source JES systematic rebuild,
        not by the nominal/central path.
        """
        if "jetJEC" not in self.corrections:
            return None
        cs = self.corrections["jetJEC"]

        try:
            # Every level goes through _jec_key, which picks the tag for this
            # sample type: corrections.jetJEC_tag_data for data,
            # corrections.jetJEC_tag_mc for MC.
            l1_key = self._jec_key("L1FastJet", is_data)
            l2_key = self._jec_key("L2Relative", is_data)
            if l1_key is None or l2_key is None:
                return None
            l1_corr = cs[l1_key]
            l2_corr = cs[l2_key]

            def _eval_factor(corr, pt_in: np.ndarray) -> np.ndarray:
                """correctionlib JEC levels return a multiplicative FACTOR
                (close to 1.0), not a corrected pT — the running pT must be
                multiplied by this, not replaced with it."""
                input_names = [i.name for i in corr.inputs]
                arg_map = {
                    "JetA": flat_area, "JetEta": flat_eta, "JetPt": pt_in,
                    "Rho": flat_rho, "JetPhi": flat_phi,
                    "run": flat_run if flat_run is not None else np.ones_like(pt_in),
                }
                args = [arg_map[name] for name in input_names]
                return np.asarray(corr.evaluate(*args), dtype=float)

            p_l1 = flat_raw_pt * _eval_factor(l1_corr, flat_raw_pt)
            p_2 = p_l1 * _eval_factor(l2_corr, p_l1)

            if is_data:
                # A missing data residual is a hard failure (None -> caller's
                # fallback/strict handling), not "skip the residual".
                res_key = self._jec_key("L2L3Residual", is_data)
                if res_key is None:
                    return None
                p_out = p_2 * _eval_factor(cs[res_key], p_2)
            else:
                p_out = p_2
                if jes_source is not None and jes_direction is not None:
                    # JES uncertainty sources exist for MC only.
                    corr_cfg = self.config.get("corrections", {})
                    mc_tag = corr_cfg.get("jetJEC_tag_mc", "")
                    algo = corr_cfg.get("jetJEC_algo", "AK4PFPuppi")
                    regrouped_key = f"{mc_tag}_Regrouped_{jes_source}_{algo}"
                    if regrouped_key not in cs:
                        logging.warning(f"JEC: {regrouped_key} not in the jetJEC file "
                                        f"(check corrections.jetJEC_tag_mc)")
                        return None
                    unc_corr = cs[regrouped_key]
                    # Regrouped_{source} takes only (JetEta, JetPt) and
                    # returns the fractional uncertainty MAGNITUDE (no
                    # "up"/"down" argument) — the +/- direction is applied
                    # here, not passed into evaluate().
                    delta = np.asarray(
                        unc_corr.evaluate(flat_eta, p_2), dtype=float
                    )
                    p_out = p_2 * (1.0 + delta) if jes_direction == "up" else p_2 * (1.0 - delta)
            return p_out
        except Exception as e:
            logging.warning(f"JEC chain evaluation failed: {e}")
            return None

    def get_corrected_jet_pt_mass(
        self, events: ak.Array, jets: Optional[ak.Array] = None,
        jes_source: Optional[str] = None, jes_direction: Optional[str] = None,
        jer_variation: str = "nom",
    ) -> Optional["tuple[ak.Array, ak.Array]"]:
        """
        Recover raw pt (Jet_pt * (1 - Jet_rawFactor)) and reapply the JEC
        chain from scratch (see module-level note above). No muon
        subtraction here — that is only for the Type-1 MET sum.
        Returns (corrected_pt, corrected_mass) as jagged arrays matching
        events["Jet_pt"]'s structure, or None if jetJEC isn't configured or
        the required branches are missing (callers fall back to raw
        Jet_pt/Jet_mass, same "no correction, old behavior" philosophy as
        get_jet_id_mask — set config.corrections.strict: true to raise
        instead). For MC with corrections.jer_tag_mc set, the JEC-corrected pt
        is then JER-smeared (get_jer_factors; jer_variation nom/up/down).

        jes_source/jes_direction: forwarded to _evaluate_jec_chain for the
        11-source JES systematic rebuild; leave both None for central.
        """
        if "jetJEC" not in self.corrections:
            return self._fallback_or_raise("JEC not configured/loaded (config.corrections.jetJEC)")
        required = ("Jet_pt", "Jet_eta", "Jet_phi", "Jet_rawFactor")
        missing = [b for b in required if b not in events.fields]
        if missing:
            return self._fallback_or_raise(f"JEC: missing required branches {missing}")
        try:
            jet_pt = events["Jet_pt"]
            n_flat = len(ak.ravel(jet_pt))
            if n_flat == 0:
                return jet_pt, events["Jet_mass"] if "Jet_mass" in events.fields else ak.zeros_like(jet_pt)

            flat_pt = np.asarray(ak.ravel(jet_pt), dtype=float)
            flat_eta = np.asarray(ak.ravel(events["Jet_eta"]), dtype=float)
            flat_phi = np.asarray(ak.ravel(events["Jet_phi"]), dtype=float)
            flat_rawfactor = np.asarray(ak.ravel(events["Jet_rawFactor"]), dtype=float)
            flat_area = (
                np.asarray(ak.ravel(events["Jet_area"]), dtype=float)
                if "Jet_area" in events.fields else np.full(n_flat, 0.5)
            )
            counts = np.asarray(ak.num(jet_pt, axis=1))
            rho_per_event = self._get_rho(events)
            flat_rho = np.repeat(rho_per_event, counts) if rho_per_event is not None else np.full(n_flat, 15.0)
            is_data = bool(self.config.get("data", {}).get("is_data", False))
            flat_run = (
                np.repeat(np.asarray(ak.to_numpy(events["run"]), dtype=float), counts)
                if is_data and "run" in events.fields else None
            )

            # Full raw pt, NOT muon-subtracted: muon subtraction belongs only
            # to the Type-1 MET sum (get_type1_met_shift). Correcting the
            # muon-subtracted pt here drops the muon from the jet itself
            # (~15% low pt for the ~6% of jets carrying a muon).
            flat_raw_pt = flat_pt * (1.0 - flat_rawfactor)

            corrected_flat_pt = self._evaluate_jec_chain(
                flat_raw_pt, flat_eta, flat_phi, flat_area, flat_rho,
                flat_run, is_data, jes_source=jes_source, jes_direction=jes_direction,
            )
            if corrected_flat_pt is None:
                return self._fallback_or_raise("JEC chain evaluation returned None (see preceding warning for the specific cause)")
            if not is_data and self.jer_enabled():
                corrected_flat_pt = corrected_flat_pt * self.get_jer_factors(
                    events, corrected_flat_pt, collection="Jet", variation=jer_variation)

            corrected_pt = ak.unflatten(ak.Array(corrected_flat_pt), counts)
            # Scale mass by the same overall pt ratio to keep mass/pt
            # consistent (JEC rescales the full 4-vector uniformly).
            if "Jet_mass" in events.fields:
                flat_mass = np.asarray(ak.ravel(events["Jet_mass"]), dtype=float)
                safe_pt = np.where(flat_pt != 0.0, flat_pt, 1.0)
                corrected_flat_mass = flat_mass * (corrected_flat_pt / safe_pt)
                corrected_mass = ak.unflatten(ak.Array(corrected_flat_mass), counts)
            else:
                corrected_mass = ak.zeros_like(corrected_pt)
            return corrected_pt, corrected_mass
        except Exception as e:
            return self._fallback_or_raise(f"Failed to compute corrected jet pt/mass: {e}", exc=e)

    def get_type1_met_shift(
        self, events: ak.Array,
        jes_source: Optional[str] = None, jes_direction: Optional[str] = None,
        jer_variation: str = "nom",
    ) -> Optional["tuple[np.ndarray, np.ndarray]"]:
        """
        Type-1 MET shift (Type1MET.pdf Sec 1.2-1.5): per-event
        (delta_met_x, delta_met_y) to ADD to baseline MET_x/y (sign already
        folded in below — see the per-jet accumulation). Propagates the
        Jet branch UNION CorrT1METJet branch (merged, uniformly processed)
        through the same JEC chain as get_corrected_jet_pt_mass, computing
        ΔpT = p_full - p_L1 per eligible jet (p_full > 15 GeV, |eta| < 5.2,
        EM fraction < 0.9 where available — CorrT1METJet has no
        chEmEF/neEmEF branches in this NanoAOD version, so that cut is
        skipped for those entries per the PDF's own footnote).
        Returns None if jetJEC isn't configured or MET/jet branches are
        missing (set config.corrections.strict: true to raise instead).
        MC with corrections.jer_tag_mc: p_full is JER-smeared with the same
        factors as the jet collection (jer_variation nom/up/down).
        """
        if "jetJEC" not in self.corrections:
            return self._fallback_or_raise("Type-1 MET: JEC not configured/loaded (config.corrections.jetJEC)")
        _t1_required = ("Jet_pt", "Jet_eta", "Jet_phi", "Jet_rawFactor")
        _t1_missing = [b for b in _t1_required if b not in events.fields]
        if _t1_missing:
            return self._fallback_or_raise(f"Type-1 MET: missing required branches {_t1_missing}")
        try:
            is_data = bool(self.config.get("data", {}).get("is_data", False))
            n_events = len(events)

            def _jet_branch_inputs():
                """(raw_pt_musub, eta, phi, area, muonSubtrDeltaPhi, em_frac_or_none, counts) for Jet_*."""
                jet_pt = events["Jet_pt"]
                counts = np.asarray(ak.num(jet_pt, axis=1))
                flat_pt = np.asarray(ak.ravel(jet_pt), dtype=float)
                n_flat = len(flat_pt)
                flat_rawfactor = np.asarray(ak.ravel(events["Jet_rawFactor"]), dtype=float)
                flat_musub = (
                    np.asarray(ak.ravel(events["Jet_muonSubtrFactor"]), dtype=float)
                    if "Jet_muonSubtrFactor" in events.fields else np.zeros(n_flat)
                )
                flat_raw_pt = flat_pt * (1.0 - flat_rawfactor)
                flat_raw_pt_musub = flat_raw_pt * (1.0 - flat_musub)
                flat_eta = np.asarray(ak.ravel(events["Jet_eta"]), dtype=float)
                flat_phi = np.asarray(ak.ravel(events["Jet_phi"]), dtype=float)
                flat_area = (
                    np.asarray(ak.ravel(events["Jet_area"]), dtype=float)
                    if "Jet_area" in events.fields else np.full(n_flat, 0.5)
                )
                flat_dphi = (
                    np.asarray(ak.ravel(events["Jet_muonSubtrDeltaPhi"]), dtype=float)
                    if "Jet_muonSubtrDeltaPhi" in events.fields else np.zeros(n_flat)
                )
                if "Jet_chEmEF" in events.fields and "Jet_neEmEF" in events.fields:
                    flat_emfrac = (
                        np.asarray(ak.ravel(events["Jet_chEmEF"]), dtype=float)
                        + np.asarray(ak.ravel(events["Jet_neEmEF"]), dtype=float)
                    )
                else:
                    flat_emfrac = None
                return flat_raw_pt_musub, flat_eta, flat_phi, flat_area, flat_dphi, flat_emfrac, counts, flat_raw_pt, "Jet"

            def _corrt1_branch_inputs():
                """Same tuple shape as above, for CorrT1METJet_* (EM fraction always None)."""
                if "CorrT1METJet_rawPt" not in events.fields:
                    return None
                pt_ref = events["CorrT1METJet_rawPt"]
                counts = np.asarray(ak.num(pt_ref, axis=1))
                flat_rawpt = np.asarray(ak.ravel(pt_ref), dtype=float)
                n_flat = len(flat_rawpt)
                flat_musub = (
                    np.asarray(ak.ravel(events["CorrT1METJet_muonSubtrFactor"]), dtype=float)
                    if "CorrT1METJet_muonSubtrFactor" in events.fields else np.zeros(n_flat)
                )
                flat_raw_pt_musub = flat_rawpt * (1.0 - flat_musub)
                flat_eta = np.asarray(ak.ravel(events["CorrT1METJet_eta"]), dtype=float)
                flat_phi = np.asarray(ak.ravel(events["CorrT1METJet_phi"]), dtype=float)
                flat_area = (
                    np.asarray(ak.ravel(events["CorrT1METJet_area"]), dtype=float)
                    if "CorrT1METJet_area" in events.fields else np.full(n_flat, 0.5)
                )
                flat_dphi = (
                    np.asarray(ak.ravel(events["CorrT1METJet_muonSubtrDeltaPhi"]), dtype=float)
                    if "CorrT1METJet_muonSubtrDeltaPhi" in events.fields else np.zeros(n_flat)
                )
                return flat_raw_pt_musub, flat_eta, flat_phi, flat_area, flat_dphi, None, counts, flat_rawpt, "CorrT1METJet"

            parts = [_jet_branch_inputs()]
            corrt1 = _corrt1_branch_inputs()
            if corrt1 is not None:
                parts.append(corrt1)

            rho_per_event = self._get_rho(events)
            flat_run_full = (
                np.asarray(ak.to_numpy(events["run"]), dtype=float)
                if is_data and "run" in events.fields else None
            )

            delta_met_x = np.zeros(n_events, dtype=float)
            delta_met_y = np.zeros(n_events, dtype=float)
            smear = (not is_data) and self.jer_enabled()
            for raw_pt_musub, eta, phi, area, dphi, emfrac, counts, raw_pt_full, coll in parts:
                n_flat = len(raw_pt_musub)
                if n_flat == 0:
                    continue
                flat_rho = np.repeat(rho_per_event, counts) if rho_per_event is not None else np.full(n_flat, 15.0)
                flat_run = np.repeat(flat_run_full, counts) if flat_run_full is not None else None

                p_l1 = self._eval_l1_only(raw_pt_musub, eta, phi, area, flat_rho, flat_run, is_data)
                if p_l1 is None:
                    if self.strict:
                        raise RuntimeError(
                            "[strict corrections] Type-1 MET: _eval_l1_only failed for one jet "
                            "collection (see preceding warning) — would otherwise silently "
                            "contribute zero to the Type-1 sum for these jets"
                        )
                    continue
                p_full = self._evaluate_jec_chain(
                    raw_pt_musub, eta, phi, area, flat_rho, flat_run, is_data,
                    jes_source=jes_source, jes_direction=jes_direction,
                )
                if p_full is None:
                    if self.strict:
                        raise RuntimeError(
                            "[strict corrections] Type-1 MET: _evaluate_jec_chain failed for one "
                            "jet collection (see preceding warning) — would otherwise silently "
                            "contribute zero to the Type-1 sum for these jets"
                        )
                    continue

                if smear:
                    # JER factor from the full (not muon-subtracted) corrected jet pt, the same factor as the jet collection
                    p_full_jet = self._evaluate_jec_chain(
                        raw_pt_full, eta, phi, area, flat_rho, flat_run, is_data,
                        jes_source=jes_source, jes_direction=jes_direction,
                    )
                    if p_full_jet is None:
                        raise RuntimeError("Type-1 MET: JEC chain failed for the JER factor of " + coll)
                    p_full = p_full * self.get_jer_factors(events, p_full_jet, collection=coll, variation=jer_variation)

                eligible = (p_full > 15.0) & (np.abs(eta) < 5.2)
                if emfrac is not None:
                    eligible &= (emfrac < 0.9)

                delta_pt = np.where(eligible, p_full - p_l1, 0.0)
                event_idx = np.repeat(np.arange(len(counts)), counts)
                np.subtract.at(delta_met_x, event_idx, delta_pt * np.cos(phi + dphi))
                np.subtract.at(delta_met_y, event_idx, delta_pt * np.sin(phi + dphi))

            return delta_met_x, delta_met_y
        except RuntimeError:
            raise  # strict-mode raises from inside the try block above — don't swallow them below
        except Exception as e:
            return self._fallback_or_raise(f"Failed to compute Type-1 MET shift: {e}", exc=e)

    def _jec_key(self, level_name: str, is_data: bool) -> Optional[str]:
        """Correction-set key for one JEC level, for data or MC.

        The tags come only from the year config: corrections.jetJEC_tag_mc
        for MC and corrections.jetJEC_tag_data for data. The key must exist
        exactly as f"{tag}_{level}_{algo}"; nothing is guessed. In
        particular data never falls back to an MC key: the MC L2L3Residual
        is an identity, so that silently drops the residual correction.
        Returns None (with a warning) if the tag is unset or the key is
        missing; callers turn that into a fallback or, in strict mode, an error.
        """
        corr_cfg = self.config.get("corrections", {})
        algo = corr_cfg.get("jetJEC_algo", "AK4PFPuppi")
        tag_key = "jetJEC_tag_data" if is_data else "jetJEC_tag_mc"
        tag = corr_cfg.get(tag_key)
        if "jetJEC" not in self.corrections:
            return None
        if not tag:
            logging.warning(f"JEC: corrections.{tag_key} not set in the config")
            return None
        key = f"{tag}_{level_name}_{algo}"
        if key not in self.corrections["jetJEC"]:
            logging.warning(f"JEC: {key} not in the jetJEC file (check corrections.{tag_key})")
            return None
        return key

    def _eval_l1_only(
        self, flat_raw_pt, flat_eta, flat_phi, flat_area, flat_rho, flat_run, is_data,
    ) -> Optional[np.ndarray]:
        """L1FastJet-only correction (Type1MET.pdf's p_L1, the ΔpT baseline)."""
        if "jetJEC" not in self.corrections:
            return None
        cs = self.corrections["jetJEC"]

        try:
            l1_key = self._jec_key("L1FastJet", is_data)
            if l1_key is None:
                return None
            l1_corr = cs[l1_key]
            input_names = [i.name for i in l1_corr.inputs]
            arg_map = {
                "JetA": flat_area, "JetEta": flat_eta, "JetPt": flat_raw_pt,
                "Rho": flat_rho, "JetPhi": flat_phi,
                "run": flat_run if flat_run is not None else np.ones_like(flat_raw_pt),
            }
            args = [arg_map[name] for name in input_names]
            l1_factor = np.asarray(l1_corr.evaluate(*args), dtype=float)
            return flat_raw_pt * l1_factor
        except Exception as e:
            logging.warning(f"L1FastJet-only evaluation failed: {e}")
            return None

    # ------------------------------------------------------------------
    # JER smearing (JME hybrid method, MC only)
    # ------------------------------------------------------------------
    def jer_enabled(self) -> bool:
        """True when JER smearing is configured (corrections.jer_tag_mc, e.g. "Summer24Prompt24_JRV2_MC")."""
        return "jetJEC" in self.corrections and bool(self.config.get("corrections", {}).get("jer_tag_mc"))

    def _jer_payloads(self):
        """(PtResolution, ScaleFactor, SFUncertainty or None) from the jetJEC file for corrections.jer_tag_mc."""
        ccfg = self.config.get("corrections", {})
        tag, algo = ccfg["jer_tag_mc"], ccfg.get("jetJEC_algo", "AK4PFPuppi")
        cs = self.corrections["jetJEC"]
        keys = {k: f"{tag}_{k}_{algo}" for k in ("PtResolution", "ScaleFactor", "SFUncertainty")}
        for k in ("PtResolution", "ScaleFactor"):
            if keys[k] not in cs:
                raise KeyError(f"JER: {keys[k]} not in the jetJEC file (check corrections.jer_tag_mc)")
        sf = cs[keys["ScaleFactor"]]
        has_syst = "systematic" in [i.name for i in sf.inputs]
        unc = cs[keys["SFUncertainty"]] if keys["SFUncertainty"] in cs else None
        if not has_syst and unc is None:
            raise KeyError(f"JER: neither a systematic input in {keys['ScaleFactor']} nor {keys['SFUncertainty']}")
        return cs[keys["PtResolution"]], sf, unc, has_syst

    @staticmethod
    def _splitmix64(x: np.ndarray) -> np.ndarray:
        with np.errstate(over="ignore"):
            z = x + np.uint64(0x9E3779B97F4A7C15)
            z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            return z ^ (z >> np.uint64(31))

    @classmethod
    def _jer_normals(cls, events: ak.Array, counts: np.ndarray, salt: int) -> np.ndarray:
        """One standard-normal number per jet, a fixed function of (run, luminosityBlock, event, jet index, collection):
        identical in every call, for the nominal and every JES/JER variation, and independent of the executor/chunking."""
        n_ev = len(counts)
        def _col(name):
            return (np.asarray(ak.to_numpy(events[name]), dtype=np.int64).astype(np.uint64)
                    if name in events.fields else np.zeros(n_ev, dtype=np.uint64))
        h = cls._splitmix64(_col("run"))
        h = cls._splitmix64(h ^ _col("luminosityBlock"))
        h = cls._splitmix64(h ^ _col("event"))
        h = np.repeat(h, counts)
        starts = np.repeat(np.cumsum(counts) - counts, counts)
        idx = (np.arange(int(counts.sum())) - starts).astype(np.uint64)
        h1 = cls._splitmix64(h ^ (idx + (np.uint64(salt) << np.uint64(32))))
        h2 = cls._splitmix64(h1)
        u1 = ((h1 >> np.uint64(11)).astype(np.float64) + 0.5) * 2.0 ** -53
        u2 = ((h2 >> np.uint64(11)).astype(np.float64) + 0.5) * 2.0 ** -53
        return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)

    def _jer_gen_match(self, events: ak.Array, collection: str):
        """(flat matched GenJet pt or -1, flat dR to it) per jet. Jet: Jet_genJetIdx; CorrT1METJet: nearest GenJet."""
        for b in ("GenJet_pt", "GenJet_eta", "GenJet_phi"):
            if b not in events.fields:
                raise KeyError(f"JER: {b} missing (needed for the hybrid smearing of MC)")
        g = ak.zip({"pt": events["GenJet_pt"], "eta": events["GenJet_eta"], "phi": events["GenJet_phi"]})
        eta, phi = events[f"{collection}_eta"], events[f"{collection}_phi"]
        if collection == "Jet":
            if "Jet_genJetIdx" not in events.fields:
                raise KeyError("JER: Jet_genJetIdx missing")
            idx = events["Jet_genJetIdx"]
            valid = (idx >= 0) & (idx < ak.num(g, axis=1))
            gp = ak.pad_none(g, 1, axis=1)
            m = gp[ak.where(valid, idx, 0)]
            gpt = ak.where(valid, ak.fill_none(m.pt, -1.0), -1.0)
            dphi = (phi - ak.fill_none(m.phi, 0.0) + np.pi) % (2 * np.pi) - np.pi
            dr = ak.where(valid, np.sqrt((eta - ak.fill_none(m.eta, 0.0)) ** 2 + dphi ** 2), 99.0)
        else:
            j = ak.zip({"eta": eta, "phi": phi})
            pairs = ak.cartesian([j, g], axis=1, nested=True)
            dphi = (pairs["0"].phi - pairs["1"].phi + np.pi) % (2 * np.pi) - np.pi
            drs = np.sqrt((pairs["0"].eta - pairs["1"].eta) ** 2 + dphi ** 2)
            best = ak.argmin(drs, axis=2, keepdims=True)
            dr = ak.fill_none(ak.flatten(drs[best], axis=2), 99.0)
            gpt = ak.fill_none(ak.flatten(pairs["1"].pt[best], axis=2), -1.0)
        return np.asarray(ak.ravel(gpt), dtype=float), np.asarray(ak.ravel(dr), dtype=float)

    def get_jer_factors(self, events: ak.Array, flat_pt: np.ndarray, collection: str = "Jet",
                        variation: str = "nom") -> np.ndarray:
        """Per-jet JER smearing factor (JME hybrid method) for the JEC-corrected flat pt of `collection`
        ("Jet" or "CorrT1METJet"): matched GenJet (dR < R/2 = 0.2 and |pt - genpt| < 3 sigma pt) ->
        1 + (s - 1)(pt - genpt)/pt; otherwise 1 + N(0,1) sigma sqrt(max(s^2 - 1, 0)); floored at 0.01/pt as in CMSSW.
        sigma = PtResolution(eta, pt, rho), s = ScaleFactor(eta, pt) (+/- SFUncertainty for up/down).
        Every input problem raises: a configured JER must never be dropped silently."""
        if variation not in ("nom", "up", "down"):
            raise ValueError(f"JER variation {variation!r}")
        res_c, sf_c, unc_c, has_syst = self._jer_payloads()
        pt = np.asarray(flat_pt, dtype=float)
        counts = np.asarray(ak.num(events[f"{collection}_eta"], axis=1))
        if int(counts.sum()) != len(pt):
            raise ValueError(f"JER: {len(pt)} pt values for {int(counts.sum())} {collection} jets")
        if len(pt) == 0:
            return np.ones(0)
        eta = np.asarray(ak.ravel(events[f"{collection}_eta"]), dtype=float)
        rho_ev = self._get_rho(events)
        if rho_ev is None:
            raise KeyError("JER: no rho branch (Rho_fixedGridRhoFastjetAll)")
        rho = np.repeat(rho_ev, counts)
        sigma = np.asarray(res_c.evaluate(eta, pt, rho), dtype=float)
        if has_syst:
            s = np.asarray(sf_c.evaluate(eta, pt, variation), dtype=float)
        else:
            s = np.asarray(sf_c.evaluate(eta, pt), dtype=float)
            if variation != "nom":
                d = np.asarray(unc_c.evaluate(eta, pt), dtype=float)
                s = s + d if variation == "up" else s - d
        genpt, dr = self._jer_gen_match(events, collection)
        matched = (genpt > 0) & (dr < 0.2) & (np.abs(pt - genpt) < 3.0 * sigma * pt)
        safe = np.where(pt > 0, pt, 1.0)
        f_scale = 1.0 + (s - 1.0) * (pt - genpt) / safe
        normals = self._jer_normals(events, counts, salt=0 if collection == "Jet" else 1)
        f_stoch = 1.0 + normals * sigma * np.sqrt(np.maximum(s * s - 1.0, 0.0))
        f = np.where(matched, f_scale, f_stoch)
        return np.maximum(f, 0.01 / safe)

    def get_jet_veto_mask(self, events: ak.Array, jet_pt: Optional[ak.Array] = None) -> Optional[ak.Array]:
        """
        Per-EVENT jet-veto-map decision (True = reject the event), JME Run 3 recommendation: reject an event if any
        jet passing the minimal selection lies in a vetoed region. Minimal selection:
          - jet pT > corrections.jetvetomaps_pt_min (15 GeV), on the corrected pT (jet_pt, as build_jet_collection
            gives it; NanoAOD Jet_pt when not given),
          - tightLepVeto jet ID (NanoAODv15 has no Jet_jetId: AK4PUPPI_TightLeptonVeto from the jetid file,
            corrections.jetvetomaps_jetid_name),
          - (chEmEF + neEmEF) < 0.9.
        Vetoed region: map type corrections.jetvetomaps_type ("jetvetomap", the official map) != 0 at the jet
        (eta, phi). One map per year: the same map for every era of the year and for MC.
        Returns None only when no map is configured (corrections.jetvetomaps unset); any missing input or failed
        evaluation raises (the veto must never be dropped silently).
        """
        if "jetvetomaps" not in self.corrections:
            return None
        ccfg = self.config.get("corrections", {})
        required = ("Jet_pt", "Jet_eta", "Jet_phi", "Jet_chEmEF", "Jet_neEmEF",
                    "Jet_chHEF", "Jet_neHEF", "Jet_muEF", "Jet_chMultiplicity", "Jet_neMultiplicity")
        missing = [b for b in required if b not in events.fields]
        if missing:
            raise KeyError(f"jet veto map: missing branches {missing}")
        jetid_corr = self._get_correction_by_name("jetid", "jetvetomaps_jetid_name", ("AK4PUPPI_TightLeptonVeto",))
        if jetid_corr is None:
            raise KeyError("jet veto map: the tightLepVeto jet ID (corrections.jetid, AK4PUPPI_TightLeptonVeto) is not loaded")
        pt = events["Jet_pt"] if jet_pt is None else jet_pt
        pt_min = float(ccfg.get("jetvetomaps_pt_min", 15.0))
        em_mask = (events["Jet_chEmEF"] + events["Jet_neEmEF"]) < 0.9
        id_result = self._evaluate_correction_jagged_or_flat(
            jetid_corr, events["Jet_pt"],
            events["Jet_eta"], events["Jet_chHEF"], events["Jet_neHEF"],
            events["Jet_chEmEF"], events["Jet_neEmEF"], events["Jet_muEF"],
            events["Jet_chMultiplicity"], events["Jet_neMultiplicity"],
            events["Jet_chMultiplicity"] + events["Jet_neMultiplicity"],
        )
        if id_result is None:
            raise RuntimeError("jet veto map: tightLepVeto jet-ID evaluation failed")
        minimal_mask = (pt > pt_min) & em_mask & ak.values_astype(id_result, bool)

        cs = self.corrections["jetvetomaps"]
        name = ccfg.get("jetvetomaps_name")
        if not name:
            raise KeyError("jet veto map: corrections.jetvetomaps_name is not set")
        vetomap_corr = cs[name]
        map_type = ccfg.get("jetvetomaps_type", "jetvetomap")
        eta = events["Jet_eta"][minimal_mask]
        phi = events["Jet_phi"][minimal_mask]
        counts = np.asarray(ak.num(eta, axis=1))
        flat_eta = np.clip(np.asarray(ak.ravel(eta), dtype=float), -5.19, 5.19)      # map range |eta| < 5.191
        flat_phi = np.clip(np.asarray(ak.ravel(phi), dtype=float), -3.1415, 3.1415)  # phi = +-pi exactly at the edges
        if len(flat_eta) == 0:
            return ak.Array(np.zeros(len(events), dtype=bool))
        flat_veto = np.asarray(vetomap_corr.evaluate(map_type, flat_eta, flat_phi), dtype=float) != 0.0
        return ak.values_astype(ak.any(ak.unflatten(flat_veto, counts), axis=1), bool)

    def _per_event_product(self, jagged_sf: ak.Array) -> ak.Array:
        """
        Reduce per-object scale factors to per-event: product over objects in each event.
        Events with no objects get 1.0 so they do not change the total weight.
        """
        try:
            prod = ak.prod(jagged_sf, axis=1)
            return ak.fill_none(prod, 1.0)
        except Exception:
            n_events = len(jagged_sf)
            return np.ones(n_events, dtype=float)

    def get_weighted_total_events(self, events: ak.Array) -> float:
        """
        Compute the normalization sum from all events before any selection.
        For MC: sum of sign(genWeight) over all events (+1 or -1 per event); for ttbar samples each event is also
        multiplied by the central top pT weight (shape-only reweighting, see get_top_pt_weights).
        For data: always 1.0 (no generator weight normalization needed).
        Call this immediately after the input file is read (and lumi mask applied for data).
        """
        is_data = self.config.get("data", {}).get("is_data", False)
        if is_data:
            return 1.0
        try:
            _gw = np.asarray(ak.to_numpy(events.genWeight), dtype=float)
            _sign = np.sign(_gw)
        except Exception:
            return float(len(events))
        # Top pT reweighting is shape-only: dividing by the sum of sign * weight_toppt (instead of sign) keeps the
        # inclusive ttbar yield equal to xsec * lumi, so the reweighting does not change the normalisation.
        try:
            _tpt = self.get_top_pt_weights(events)
            if _tpt is not None:
                _sign = _sign * np.asarray(ak.to_numpy(_tpt["central"]), dtype=float)
        except Exception:
            pass
        return float(np.sum(_sign))

    def get_weighted_total_events_per_genmodel(self, events: ak.Array) -> Dict[str, float]:
        """
        Per-mass-point version of get_weighted_total_events for multi-point signal samples.

        Returns {"GenModel_<point>": sum of sign(genWeight) over the events whose GenModel_<point>
        flag is set}, counted over all input events before any selection. Empty for data and for
        samples without GenModel_* branches. The keys are the full GenModel branch names; they
        are stored as "weighted_total_events_<key>" in the event-selection output so each mass
        point can be normalised to its own generated events (a multi-point file's
        weighted_total_events covers all points).
        """
        if self.config.get("data", {}).get("is_data", False):
            return {}
        try:
            fields = [f for f in events.fields if str(f).startswith("GenModel_")]
            if not fields:
                return {}
            try:
                sign = np.sign(np.asarray(ak.to_numpy(events.genWeight), dtype=float))
            except Exception:
                sign = np.ones(len(events), dtype=float)
            out: Dict[str, float] = {}
            for f in fields:
                flag = np.asarray(ak.to_numpy(events[f])).astype(bool)
                out[str(f)] = float(np.sum(sign[flag]))
            return out
        except Exception as exc:
            logging.warning("Per-GenModel weighted_total_events not computed: %s", exc)
            return {}

    def get_pdf_scale_weights(self, events: ak.Array) -> Dict[str, np.ndarray]:
        """
        PDF (envelope) and QCD scale (7-point) weights from LHEPdfWeight / LHEScaleWeight.

        PDF: NNPDF envelope — max/min over replicas 1-100 (index 0 = nominal already = 1.0).
        Scale: 7-point — indices [0,1,2,3,4,6,8], skip 5 (muR=2,muF=0.5) and 7 (muR=0.5,muF=2).
        Returns ratio weights (multiplicative factor on full_event_weight), ones if branches absent.
        """
        n = len(events)
        ones = np.ones(n, dtype=np.float32)

        # --- PDF envelope ---
        pdf_up = ones.copy()
        pdf_down = ones.copy()
        if "LHEPdfWeight" in events.fields:
            try:
                pdf_w = ak.to_numpy(events["LHEPdfWeight"])  # shape (n, 103)
                # replicas are indices 1-100; index 0 = nominal (=1.0 already normalized)
                replicas = pdf_w[:, 1:101]
                pdf_up   = np.max(replicas, axis=1).astype(np.float32)
                pdf_down = np.min(replicas, axis=1).astype(np.float32)
            except Exception as e:
                logging.debug("PDF weight failed: %s", e)

        # --- QCD scale 7-point envelope ---
        # Variations: (muR,muF) = (1,1)(1,2)(1,0.5)(2,1)(2,2)(skip:2,0.5)(0.5,1)(skip:0.5,2)(0.5,0.5)
        # Indices:       0      1      2      3      4       5              6         7              8
        # Skip 5 (muR=2,muF=0.5) and 7 (muR=0.5,muF=2). Exclude 0 (nominal=1.0) from envelope.
        scale_up = ones.copy()
        scale_down = ones.copy()
        if "LHEScaleWeight" in events.fields:
            try:
                sc_w = ak.to_numpy(events["LHEScaleWeight"])  # shape (n, 9)
                _idx = [1, 2, 3, 4, 6, 8]  # 6 non-central variations; skip 0 (nominal), 5, 7
                _idx = [i for i in _idx if i < sc_w.shape[1]]
                sc_sel = sc_w[:, _idx]
                scale_up   = np.max(sc_sel, axis=1).astype(np.float32)
                scale_down = np.min(sc_sel, axis=1).astype(np.float32)
            except Exception as e:
                logging.debug("Scale weight failed: %s", e)

        return {
            "pdf_up": pdf_up,
            "pdf_down": pdf_down,
            "scale_up": scale_up,
            "scale_down": scale_down,
        }

    def compute_event_weights(
        self,
        events: ak.Array,
        objects: Dict[str, Any],
    ) -> Dict[str, ak.Array]:
        """
        Compute total event weight and per-systematic up/down variations.

        full_event_weight = genweight * weight_pileup * weight_btag * weight_muon
                            * weight_electron * weight_electronHLT * weight_metHLT * weight_ewk
                            (weight_ewk = EWK NLO factor, only W+jets / Z+jets / DY samples, see get_ewk_weights)
                            * weight_toppt (top pT reweighting, ttbar only, see get_top_pt_weights)

        For each component X:
            weight_XUP   = (full_event_weight / weight_X_central) * weight_X_up
            weight_XDOWN = (full_event_weight / weight_X_central) * weight_X_down

        Returns dict with keys: full_event_weight, weight_pileupUP/DOWN,
        weight_btagUP/DOWN (combined), weight_btag_trueUP/DOWN (true b-jets
        only), weight_btag_mistagUP/DOWN (c+light jets only), weight_muonUP/
        DOWN, weight_electronUP/DOWN, weight_electronHLTUP/DOWN,
        weight_metHLTUP/DOWN.

        JEC is NOT an event weight (see the module-level note above
        get_corrected_jet_pt_mass): it rescales jet pt/mass directly
        (objects.py's build_jet_collection/select_jets), so there's no
        weight_JEC component here. The JES systematic (11-source reduced
        scheme) is a kinematic variation — shifted Recoil_JEC<Source>Up/Down
        branches, not a weight — see objects.py/variables.py.
        """
        n_events = len(events)
        ones = ak.Array(np.ones(n_events, dtype=float))

        # genWeight sign (+1/-1)
        try:
            _gw = np.asarray(ak.to_numpy(events.genWeight), dtype=float)
            genweight = ak.Array(np.sign(_gw).astype(float))
        except Exception:
            genweight = ones

        def _prod_or_ones(obj_key, sf_func, var_func, **kwargs):
            """Return (central, up, down) per-event product SFs, or ones if no objects."""
            obj = objects.get(obj_key)
            if obj is None or len(ak.ravel(obj.pt)) == 0:
                return ones, ones, ones
            var = var_func(obj, **kwargs)
            return (
                self._per_event_product(sf_func(obj, **kwargs)),
                self._per_event_product(var["up"]),
                self._per_event_product(var["down"]),
            )

        # Pileup (per-event scalar from correctionlib)
        w_pu = self.get_pileup_weight(events, "central")
        w_pu_up = self.get_pileup_weight(events, "up")
        w_pu_down = self.get_pileup_weight(events, "down")

        # B-tag: full BTV fixed-WP reweighting over ALL selected jets (SF on
        # tagged jets, (1-SF*eff)/(1-eff) on untagged jets — see
        # _evaluate_btag_sf) when an efficiency map is configured
        # (config.btagging.efficiency_map). Split into two independent
        # components, matching the Run2 reference's weightB/weightFakeB
        # split (ExoPieAnalyzer/bbMETAnalyzer.py): "true" = true b-jets
        # only, "mistag" = c+light jets only — each gets its own product and
        # its own up/down systematic, then the two are multiplied together
        # for the total b-tag weight. Restricting to bjets only (the
        # previous fallback, before the efficiency map existed) would drop
        # the untagged-jet term the formula needs and is no longer correct
        # now that the map is available.
        w_btag_true, w_btag_true_up, w_btag_true_down = _prod_or_ones(
            "jets", self.get_btag_sf, self.get_btag_sf_nominal_up_down,
            component="true",
        )
        w_btag_mistag, w_btag_mistag_up, w_btag_mistag_down = _prod_or_ones(
            "jets", self.get_btag_sf, self.get_btag_sf_nominal_up_down,
            component="mistag",
        )
        w_btag = w_btag_true * w_btag_mistag
        w_btag_up = w_btag_true_up * w_btag_mistag_up
        w_btag_down = w_btag_true_down * w_btag_mistag_down

        # Muon and electron ID: tight leptons x the Z-candidate sub-leading lepton, which gets the loose SF only
        # (lepton_sf.<flavor>.z_sublead_<flavor>s; a tight sub-leading lepton's tight SF is divided out, see
        # lepton_id_event_weights).
        w_muon, w_muon_up, w_muon_down = self.lepton_id_event_weights(objects, "muon", n_events)
        w_electron, w_electron_up, w_electron_down = self.lepton_id_event_weights(objects, "electron", n_events)

        # Electron HLT. Same trigger-OR issue as MET HLT: an event can have a
        # tight electron but have fired only via the MET leg (trigger_cut is
        # MET|EGamma at preselection), so this per-electron HLT-efficiency SF
        # must not apply unless the event actually fired the EGamma trigger.
        w_ele_hlt, w_ele_hlt_up, w_ele_hlt_down = _prod_or_ones(
            "tight_electrons", self.get_electronHLT_sf, self.get_electronHLT_sf_nominal_up_down,
            collection="tight_electrons",
        )
        ele_trig_paths = self.config.get("triggers", {}).get("EGamma", [])
        fired_ele_trigger = np.asarray(ak.to_numpy(pass_triggers(events, ele_trig_paths)), dtype=bool)
        w_ele_hlt = ak.where(fired_ele_trigger, w_ele_hlt, ones)
        w_ele_hlt_up = ak.where(fired_ele_trigger, w_ele_hlt_up, ones)
        w_ele_hlt_down = ak.where(fired_ele_trigger, w_ele_hlt_down, ones)

        # MET HLT (per-event, on hadronic recoil). Only valid for events that
        # actually fired the MET trigger — electron-only-triggered events
        # (e.g. Wenu/Zee/Topenu CRs) must not get a MET-trigger-efficiency
        # correction folded in, so gate per-event on the real trigger bit.
        recoil = objects.get("recoil")
        if recoil is not None and len(ak.ravel(recoil)) > 0:
            met_hlt_var = self.get_metHLT_sf_nominal_up_down(recoil)
            met_trig_paths = self.config.get("triggers", {}).get("MET", [])
            fired_met_trigger = np.asarray(ak.to_numpy(pass_triggers(events, met_trig_paths)), dtype=bool)
            # Only events that can enter a MET-trigger region: those all veto electrons (SR, mu CRs), while every
            # EGamma-trigger region has a tight electron. Gating on the trigger bit alone applied the MET-HLT SF to
            # e CR events that also fired the MET trigger (~50 % of W(enu), -0.5 to -2 % yield; before 11.12.2026).
            _te = objects.get("tight_electrons")
            if _te is not None:
                fired_met_trigger &= np.asarray(ak.to_numpy(ak.num(_te, axis=1)), dtype=int) == 0
            w_met_hlt = ak.where(fired_met_trigger, met_hlt_var["central"], ones)
            w_met_hlt_up = ak.where(fired_met_trigger, met_hlt_var["up"], ones)
            w_met_hlt_down = ak.where(fired_met_trigger, met_hlt_var["down"], ones)
        else:
            w_met_hlt = w_met_hlt_up = w_met_hlt_down = ones

        # EWK NLO correction of W+jets / Z+jets / DY (generator-level boson pT); ones for every other sample and for data
        _ewk = self.get_ewk_weights(events)
        if _ewk is None:
            w_ewk = w_ewk_up = w_ewk_down = ones
        else:
            w_ewk, w_ewk_up, w_ewk_down = (ak.Array(_ewk[k]) for k in ("central", "up", "down"))

        # Top pT reweighting of ttbar (AN Sec. 5.7); ones for every other sample and for data
        _tpt = self.get_top_pt_weights(events)
        if _tpt is None:
            w_toppt = w_toppt_up = w_toppt_down = ones
        else:
            w_toppt, w_toppt_up, w_toppt_down = (ak.Array(_tpt[k]) for k in ("central", "up", "down"))

        sf_weight = w_pu * w_btag * w_muon * w_electron * w_ele_hlt * w_met_hlt * w_ewk * w_toppt
        full_event_weight = genweight * sf_weight

        def _vary(total, central, variation):
            """Replace central component with variation: (total / central) * variation."""
            safe = ak.where(central != 0.0, central, ak.ones_like(central))
            return (total / safe) * variation

        # PDF and QCD scale weights (multiplicative on full_event_weight)
        pdf_scale = self.get_pdf_scale_weights(events)
        _fw = ak.to_numpy(full_event_weight).astype(np.float32)

        return {
            # Individual central components (product with genweight == full_event_weight)
            "weight_gen": genweight,
            "weight_pu": w_pu,
            "weight_btag": w_btag,
            "weight_muon": w_muon,
            "weight_electron": w_electron,
            "weight_ele_hlt": w_ele_hlt,
            "weight_met_hlt": w_met_hlt,
            "weight_ewk": w_ewk,
            "weight_toppt": w_toppt,
            "full_event_weight": full_event_weight,
            # full_event_weight with the pileup SF removed (all other SFs kept).
            # For the "no PU reweight" Pileup_nTrueInt cross-check plot.
            "weight_noPileup": _vary(full_event_weight, w_pu, ones),
            "weight_pileupUP": _vary(full_event_weight, w_pu, w_pu_up),
            "weight_pileupDOWN": _vary(full_event_weight, w_pu, w_pu_down),
            "weight_btagUP": _vary(full_event_weight, w_btag, w_btag_up),
            "weight_btagDOWN": _vary(full_event_weight, w_btag, w_btag_down),
            # Independent b-tag components (Run2 weightB/weightFakeB split):
            # heavy = true b-jets only, mistag = c+light jets only. Each
            # varies only its own factor, holding the other at central.
            "weight_btag_trueUP": _vary(full_event_weight, w_btag_true, w_btag_true_up),
            "weight_btag_trueDOWN": _vary(full_event_weight, w_btag_true, w_btag_true_down),
            "weight_btag_mistagUP": _vary(full_event_weight, w_btag_mistag, w_btag_mistag_up),
            "weight_btag_mistagDOWN": _vary(full_event_weight, w_btag_mistag, w_btag_mistag_down),
            "weight_muonUP": _vary(full_event_weight, w_muon, w_muon_up),
            "weight_muonDOWN": _vary(full_event_weight, w_muon, w_muon_down),
            "weight_electronUP": _vary(full_event_weight, w_electron, w_electron_up),
            "weight_electronDOWN": _vary(full_event_weight, w_electron, w_electron_down),
            "weight_electronHLTUP": _vary(full_event_weight, w_ele_hlt, w_ele_hlt_up),
            "weight_electronHLTDOWN": _vary(full_event_weight, w_ele_hlt, w_ele_hlt_down),
            "weight_ewkUP": _vary(full_event_weight, w_ewk, w_ewk_up),
            "weight_ewkDOWN": _vary(full_event_weight, w_ewk, w_ewk_down),
            "weight_topptUP": _vary(full_event_weight, w_toppt, w_toppt_up),
            "weight_topptDOWN": _vary(full_event_weight, w_toppt, w_toppt_down),
            "weight_metHLTUP": _vary(full_event_weight, w_met_hlt, w_met_hlt_up),
            "weight_metHLTDOWN": _vary(full_event_weight, w_met_hlt, w_met_hlt_down),
            "weight_pdfUP":   (_fw * pdf_scale["pdf_up"]).astype(np.float32),
            "weight_pdfDOWN": (_fw * pdf_scale["pdf_down"]).astype(np.float32),
            "weight_scaleUP":   (_fw * pdf_scale["scale_up"]).astype(np.float32),
            "weight_scaleDOWN": (_fw * pdf_scale["scale_down"]).astype(np.float32),
        }

    def get_systematic_variations(self) -> list:
        """
        Get list of available systematic variations.

        Returns:
            List of systematic variation names
        """
        return ["central", "up", "down"]

    def is_available(self, correction_type: str) -> bool:
        """
        Check if a correction type is available.

        Args:
            correction_type: Type of correction to check

        Returns:
            True if correction is available
        """
        return correction_type in self.corrections
