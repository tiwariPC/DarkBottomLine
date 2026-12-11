"""
Event selection functions for DarkBottomLine framework.
"""

import logging
import awkward as ak
import numpy as np
from typing import Dict, Any, List, Tuple


def met_quality(met_pt, calo_met_pt, recoil):
    """MET quality = |MET - caloMET| / Recoil (Run 2: < 0.5). The one definition (regions.py imports it)."""
    q = ak.where(recoil > 0, np.abs(met_pt - calo_met_pt) / recoil, 0.0)
    return ak.fill_none(q, 0.0, axis=0)


def _safe_float(val, default=0.0) -> float:
    return default if val is None else float(val)


def _safe_int(val, default=0) -> int:
    return default if val is None else int(val)



def _build_event_cut_masks(
    events: ak.Array,
    objects: Dict[str, Any],
    config: Dict[str, Any],
    logger: Any = None,
) -> Tuple[Dict[str, ak.Array], Dict[str, float]]:
    """Build per-cut masks in the canonical selection order (trigger first)."""
    selection = config["event_selection"]

    # --- Trigger (OR of MET + EGamma; SingleMuon is efficiency-study only) ---
    # Fastsim signal (BBDM-2HDMa) has no HLT branches — bypass the trigger
    # requirement rather than dropping every signal event.
    if config.get("data", {}).get("is_signal", False):
        trigger_cut = ak.ones_like(events["event"], dtype=bool)
    else:
        combined_trigger_mask = ak.zeros_like(events["event"], dtype=bool)
        for group in ("MET", "EGamma"):
            trigger_paths = config["triggers"].get(group, [])
            if trigger_paths:
                combined_trigger_mask = combined_trigger_mask | pass_triggers(events, trigger_paths)
        trigger_cut = combined_trigger_mask

    # --- Noise filters ---
    filter_cut = pass_met_filters(events, config["noise_filters"])

    # Count objects per event
    n_muons = ak.num(objects["muons"], axis=1)
    n_electrons = ak.num(objects["electrons"], axis=1)
    n_taus = ak.num(objects["taus"], axis=1)
    n_photons = ak.num(objects["photons"], axis=1)
    n_jets = ak.num(objects["jets"], axis=1)
    n_bjets = ak.num(objects["bjets"], axis=1)  # counted for diagnostics only

    # Multiplicity masks
    muon_cut = (n_muons >= selection["min_muons"]) & (n_muons <= selection["max_muons"])
    electron_cut = (n_electrons >= selection["min_electrons"]) & (n_electrons <= selection["max_electrons"])
    tau_cut = n_taus <= selection["max_taus"]
    photon_cut = n_photons <= selection["max_photons"]
    jet_cut = (n_jets >= selection["min_jets"]) & (n_jets <= selection["max_jets"])
    # Recoil — precomputed in build_objects for all events
    recoil = objects["recoil"]
    recoil_min = selection["recoil_min"]
    # MC: an event passes if the nominal OR any JES/JER-shifted recoil is above recoil_min, so the shifted-recoil
    # templates can gain events from just below the threshold (not only lose them). The nominal decision is kept in
    # objects["pass_recoil_nominal"] (written as a branch); the regions require it for everything nominal
    # (Region: nominal_recoil). Data: nominal only.
    pass_recoil_nominal = recoil > recoil_min
    recoil_cut = pass_recoil_nominal
    if not config.get("data", {}).get("is_data", False):
        for _k, _v in objects.items():
            if _k.startswith("recoil_JE") and _v is not None:
                recoil_cut = recoil_cut | (_v > recoil_min)
    objects["pass_recoil_nominal"] = pass_recoil_nominal

    # Leading jet pt mask
    jet1_pt_min = selection.get("jet1_pt_min")
    if jet1_pt_min is not None:
        jets = objects.get("jets", ak.Array([]))
        if len(ak.flatten(jets)) > 0:
            leading_jet_pt = ak.fill_none(ak.max(jets.pt, axis=1), 0.0)
            jet1_pt_cut = leading_jet_pt > jet1_pt_min
        else:
            jet1_pt_cut = ak.zeros_like(events["event"], dtype=bool)
    else:
        jet1_pt_cut = ak.ones_like(events["event"], dtype=bool)

    # DeltaPhi mask
    delta_phi_min = selection.get("delta_phi_min")
    if delta_phi_min is not None:
        jets = objects.get("jets", ak.Array([]))
        # Prefer the Type-1 MET recomputed in build_objects (same MET as recoil).
        met_phi = objects.get("met_phi")
        if met_phi is None:
            met_phi = next((events[v] for v in ("PuppiMET_phi", "PFMET_phi", "MET_phi") if v in events.fields), None)
        if met_phi is None:
            raise KeyError("No MET phi branch found (tried PuppiMET_phi, PFMET_phi, MET_phi)")
        if len(ak.flatten(jets)) > 0:
            dphi = np.abs(jets.phi - met_phi)
            dphi = np.where(dphi > np.pi, 2 * np.pi - dphi, dphi)
            min_dphi = ak.fill_none(ak.min(dphi, axis=1), 0.0)
            delta_phi_cut = min_dphi > delta_phi_min
        else:
            delta_phi_cut = ak.zeros_like(events["event"], dtype=bool)
    else:
        delta_phi_cut = ak.ones_like(events["event"], dtype=bool)

    # MET quality |MET - caloMET| / Recoil < met_quality_max (Run 2: 0.5), with the same Type-1 MET as the recoil
    met_quality_max = selection.get("met_quality_max")
    if met_quality_max is not None:
        if "CaloMET_pt" not in events.fields:
            raise KeyError("event_selection.met_quality_max needs CaloMET_pt in the events")
        met_quality_cut = met_quality(objects["met_pt"], events["CaloMET_pt"], recoil) < met_quality_max
    else:
        met_quality_cut = ak.ones_like(events["event"], dtype=bool)

    # Jet veto map (JME Run 3: reject events with a minimally selected jet in a vetoed region, data and MC), from
    # build_objects (CorrectionManager.get_jet_veto_mask). A map configured but no decision in the objects is an error.
    jet_veto = objects.get("jet_veto")
    if jet_veto is not None:
        jet_veto_cut = ~ak.values_astype(jet_veto, bool)
    elif config.get("corrections", {}).get("jetvetomaps"):
        raise KeyError("corrections.jetvetomaps is configured but build_objects gave no jet_veto decision "
                       "(objects built without a CorrectionManager?)")
    else:
        jet_veto_cut = ak.ones_like(events["event"], dtype=bool)

    # Canonical order — trigger & filters first, then object cuts
    masks = {
        "OR Trigger":       trigger_cut,
        "Noise filters":    filter_cut,
        "Jet veto map":     jet_veto_cut,
        "Recoil":           recoil_cut,
        "N_{#mu}":          muon_cut,
        "N_{e}":            electron_cut,
        "#tau Veto":        tau_cut,
        "#gamma Veto":      photon_cut,
        "N_{j}":            jet_cut,
        "p_{T}^{Jet1}":     jet1_pt_cut,
        "#Delta#phi":       delta_phi_cut,
        "MET quality":      met_quality_cut,
    }

    diagnostics = {
        "recoil_min": recoil_min,
        "jet1_pt_min": jet1_pt_min,
        "delta_phi_min": delta_phi_min,
        "met_quality_max": met_quality_max,
        "n_muons_min": selection["min_muons"],
        "n_muons_max": selection["max_muons"],
        "n_electrons_min": selection["min_electrons"],
        "n_electrons_max": selection["max_electrons"],
        "n_taus_max": selection["max_taus"],
        "n_photons_max": selection.get("max_photons", 0),
        "n_jets_min": selection["min_jets"],
        "n_jets_max": selection["max_jets"],
        "recoil_min_obs": _safe_float(ak.min(recoil)),
        "recoil_max_obs": _safe_float(ak.max(recoil)),
        "recoil_mean_obs": _safe_float(ak.mean(recoil)),
        "n_muons_obs_min": _safe_int(ak.min(n_muons)),
        "n_muons_obs_max": _safe_int(ak.max(n_muons)),
        "n_electrons_obs_min": _safe_int(ak.min(n_electrons)),
        "n_electrons_obs_max": _safe_int(ak.max(n_electrons)),
        "n_taus_obs_min": _safe_int(ak.min(n_taus)),
        "n_taus_obs_max": _safe_int(ak.max(n_taus)),
        "n_jets_obs_min": _safe_int(ak.min(n_jets)),
        "n_jets_obs_max": _safe_int(ak.max(n_jets)),
    }

    if logger:
        logger.info("  Object counts per event:")
        logger.info(
            f"    n_muons: min={diagnostics['n_muons_obs_min']}, max={diagnostics['n_muons_obs_max']}, mean={_safe_float(ak.mean(n_muons)):.2f}"
        )
        logger.info(
            f"    n_electrons: min={diagnostics['n_electrons_obs_min']}, max={diagnostics['n_electrons_obs_max']}, mean={_safe_float(ak.mean(n_electrons)):.2f}"
        )
        logger.info(
            f"    n_taus: min={diagnostics['n_taus_obs_min']}, max={diagnostics['n_taus_obs_max']}, mean={_safe_float(ak.mean(n_taus)):.2f}"
        )
        logger.info(
            f"    n_jets: min={diagnostics['n_jets_obs_min']}, max={diagnostics['n_jets_obs_max']}, mean={_safe_float(ak.mean(n_jets)):.2f}"
        )
        logger.info(
            f"    n_bjets: mean={_safe_float(ak.mean(n_bjets)):.2f}"
        )
        logger.info("  Multiplicity cuts (standalone):")
        logger.info(
            f"    muon_cut ({selection['min_muons']} <= n <= {selection['max_muons']}): {ak.sum(muon_cut)} pass"
        )
        logger.info(
            f"    electron_cut ({selection['min_electrons']} <= n <= {selection['max_electrons']}): {ak.sum(electron_cut)} pass"
        )
        logger.info(f"    tau_cut (n <= {selection['max_taus']}): {ak.sum(tau_cut)} pass")
        logger.info(
            f"    jet_cut ({selection['min_jets']} <= n <= {selection['max_jets']}): {ak.sum(jet_cut)} pass"
        )

        logger.info(f"  Recoil cut (threshold > {recoil_min} GeV):")
        logger.info(
            f"    Recoil: min={diagnostics['recoil_min_obs']:.1f}, max={diagnostics['recoil_max_obs']:.1f}, mean={diagnostics['recoil_mean_obs']:.1f}"
        )
        logger.info(f"    recoil_cut (Recoil > {recoil_min}): {ak.sum(recoil_cut)} pass")
        if jet1_pt_min is not None:
            logger.info(f"  Leading jet pT cut (> {jet1_pt_min} GeV): {ak.sum(jet1_pt_cut)} pass")
        else:
            logger.info("  Leading jet pT cut: DISABLED")
        if delta_phi_min is not None:
            logger.info(f"  DeltaPhi cut (min > {delta_phi_min}): {ak.sum(delta_phi_cut)} pass")
        else:
            logger.info("  DeltaPhi cut: DISABLED")
        if met_quality_max is not None:
            logger.info(f"  MET quality cut (< {met_quality_max}): {ak.sum(met_quality_cut)} pass")
        else:
            logger.info("  MET quality cut: DISABLED")

    return masks, diagnostics


def pass_triggers(events: ak.Array, trigger_paths: List[str]) -> ak.Array:
    """
    Check if events pass any of the specified trigger paths.

    Args:
        events: Awkward Array of events
        trigger_paths: List of trigger path names to check

    Returns:
        Boolean mask for events passing triggers
    """
    if not trigger_paths:
        return ak.ones_like(events["event"], dtype=bool)

    # Initialize with False
    trigger_mask = ak.zeros_like(events["event"], dtype=bool)

    # Check each trigger path
    for trigger in trigger_paths:
        if trigger in events.fields:
            trigger_branch = events[trigger]
            trigger_mask = trigger_mask | trigger_branch

    return trigger_mask


def pass_met_filters(events: ak.Array, filter_names: List[str]) -> ak.Array:
    """
    Check if events pass all specified MET filters.

    Args:
        events: Awkward Array of events
        filter_names: List of MET filter names to check

    Returns:
        Boolean mask for events passing all filters
    """
    if not filter_names:
        return ak.ones_like(events["event"], dtype=bool)

    # Initialize with True
    filter_mask = ak.ones_like(events["event"], dtype=bool)

    # Check each filter
    for filter_name in filter_names:
        if filter_name in events.fields:
            filter_branch = events[filter_name]
            filter_mask = filter_mask & filter_branch

    return filter_mask


def select_events(
    events: ak.Array,
    objects: Dict[str, Any],
    config: Dict[str, Any]
) -> ak.Array:
    """
    Apply event-level selection cuts.

    Args:
        events: Awkward Array of events
        objects: Dictionary containing selected objects
        config: Configuration dictionary with event selection cuts

    Returns:
        Boolean mask for events passing selection
    """
    import logging
    logger = logging.getLogger(__name__)
    
    cut_masks, _ = _build_event_cut_masks(events, objects, config, logger=logger)

    # === FINAL MASK ===
    cumulative_mask = ak.ones_like(events["event"], dtype=bool)
    for cut_mask in cut_masks.values():
        cumulative_mask = cumulative_mask & cut_mask
    logger.info(f"  FINAL cumulative mask: {ak.sum(cumulative_mask)} events pass ALL cuts")

    # Debug which cuts are failing (sequential cumulative counts)
    cumulative_counts = {}
    running_mask = ak.ones_like(events["event"], dtype=bool)
    for name, cut_mask in cut_masks.items():
        running_mask = running_mask & cut_mask
        cumulative_counts[name] = ak.sum(running_mask)
    logger.info(f"  Cumulative pass counts:")
    for name, value in cumulative_counts.items():
        logger.info(f"    After {name}: {value}")

    event_mask = cumulative_mask

    return event_mask


def _cutflow_step_masks(all_masks: Dict[str, Any], objects: Dict[str, Any]):
    """Masks for the cutflow: the Recoil step counts the nominal recoil (MC files also keep events passing only a
    JES/JER-shifted recoil; they are not part of any nominal count)."""
    nominal = objects.get("pass_recoil_nominal")
    if nominal is None or "Recoil" not in all_masks:
        return all_masks
    return {k: (nominal if k == "Recoil" else v) for k, v in all_masks.items()}


def get_cutflow(
    events: ak.Array,
    objects: Dict[str, Any],
    config: Dict[str, Any]
) -> Dict[str, int]:
    """
    Calculate cutflow for event selection.

    Args:
        events: Awkward Array of events
        objects: Dictionary containing selected objects
        config: Configuration dictionary

    Returns:
        Dictionary with cut names and event counts
    """
    cutflow: Dict[str, int] = {}
    cutflow["Total"] = int(len(events))

    all_masks, _ = _build_event_cut_masks(events, objects, config)
    final_mask = ak.ones_like(events["event"], dtype=bool)
    for step_name, step_mask in _cutflow_step_masks(all_masks, objects).items():
        final_mask = final_mask & step_mask
        cutflow[step_name] = int(ak.sum(final_mask))
    return cutflow


def apply_selection(
    events: ak.Array,
    objects: Dict[str, Any],
    config: Dict[str, Any]
) -> Tuple[ak.Array, Dict[str, Any], Dict[str, int]]:
    """
    Apply complete event selection including triggers, filters, and cuts.

    Returns:
        Tuple of (selected_events, selected_objects, cutflow)
    """
    logging.info("Applying full selection (trigger → filters → object cuts)...")
    all_masks, _ = _build_event_cut_masks(events, objects, config)

    cutflow: Dict[str, int] = {"Total": int(len(events))}
    nominal_mask = ak.ones_like(events["event"], dtype=bool)
    for step_name, step_mask in _cutflow_step_masks(all_masks, objects).items():
        nominal_mask = nominal_mask & step_mask
        n = int(ak.sum(nominal_mask))
        cutflow[step_name] = n
        logging.info("    After %s: %d", step_name, n)
    final_mask = ak.ones_like(events["event"], dtype=bool)
    for step_mask in all_masks.values():
        final_mask = final_mask & step_mask
    n_extra = int(ak.sum(final_mask)) - int(ak.sum(nominal_mask))
    logging.info("    Events passing all selections: %d", int(ak.sum(nominal_mask)))
    if n_extra:
        logging.info("    + %d events kept only for the JES/JER shifted-recoil templates "
                     "(nominal recoil below the cut, pass_recoil_nominal = 0)", n_extra)

    selected_events = events[final_mask]
    selected_objects = {}
    for key, obj in objects.items():
        if isinstance(obj, ak.Array):
            selected_objects[key] = obj[final_mask]
        else:
            selected_objects[key] = obj

    return selected_events, selected_objects, cutflow
