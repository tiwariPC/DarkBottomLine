"""
Command-line interface for DarkBottomLine framework.
"""

import argparse
import logging
import re
import sys
import yaml
import numpy as np
import uproot
from pathlib import Path
from typing import Dict, Any, Optional, List, Tuple

try:
    from darkbottomline._version import __version__ as _fw_version
except Exception:
    _fw_version = None

def _default_version() -> str:
    """YYYYMMDD_<sha7> — today's date + commit SHA from framework version."""
    from datetime import datetime
    today = datetime.now().strftime("%Y%m%d")
    if _fw_version and "+" in _fw_version:
        sha = _fw_version.split("+", 1)[1]
        return f"{today}_{sha}"
    return today

from .processor import DarkBottomLineProcessor
from .analyzer import DarkBottomLineAnalyzer
from .dnn_trainer import DNNTrainer
from .dnn_inference import DNNInference, _parse_masspoint_label, _mass_branch_name, _resolve_mass_scan
from .plotting import PlotManager
from .regions import RegionManager
from .combine_tools import CombineDatacardWriter, CombineRunner
from .combine_inputs import (
    EMU_PAIRS,
    load_signal_grid,
    merge_emu_histograms,
    merged_region_dir_for_role,
    normalize_pdf_histograms,
    passthrough_region_histogram,
    region_dir_from_role,
    resolve_active_eras,
    resolve_era,
    resolve_version_dir,
)
from utils.chunk_optimizer import (
    optimize_chunk_size_for_files,
    parse_chunk_size_arg,
)

# Try to import Coffea for chunk-size support
try:
    from coffea import processor
    from coffea.processor import Runner, FuturesExecutor
    from coffea.nanoevents import BaseSchema
    try:
        from dask.distributed import Client
        from coffea.processor import DaskExecutor
        DASK_AVAILABLE = True
    except ImportError:
        DASK_AVAILABLE = False
    COFFEA_AVAILABLE = True
except ImportError:
    COFFEA_AVAILABLE = False
    DASK_AVAILABLE = False


def setup_logging(level: str = "INFO"):
    """Setup logging configuration."""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )


def load_config(config_path: str) -> Dict[str, Any]:
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)


def _get_input_files(input_list: List[str]) -> List[str]:
    """
    Expand input list from a .txt file if provided.
    """
    if len(input_list) == 1 and input_list[0].endswith(".txt"):
        logging.info(f"Reading input files from {input_list[0]}")
        with open(input_list[0], 'r') as f:
            return [line.strip() for line in f if line.strip() and not line.strip().startswith("#")]
    return input_list


def _is_signal_sample(input_list: List[str]) -> bool:
    """
    Detect fastsim signal samples (BBDM-2HDMa) by filename, so trigger
    requirements can be bypassed (fastsim has no HLT branches).
    Matches the "2hdma" substring convention used by dnn/phys_weight.py
    and configs/plotting.yaml's Signal_2HDMa pattern.
    """
    return any(("2hdma" in entry.lower() or "tchanneldm" in entry.lower()) for entry in input_list)


_UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")


def _sample_name_from_input(input_list: List[str], explicit: Optional[str] = None) -> Optional[str]:
    """Sample (dataset) name of an event-selection input, used to gate sample-specific corrections (EWK NLO of W/Z/DY, top pT of tt-bar).

    Priority: the explicit --sample-name (a samplelist .txt name is accepted too); else, for a CMS grid path
    (.../<dataset>/NANOAODSIM/...), the dataset directory; else the stem of the entry (a samplelist .txt or a ROOT file named
    <dataset>-<uuid>.root, with the trailing -<uuid> removed). A stem that is only a UUID carries no sample information:
    None is returned (the grid file name is just <uuid>.root, which is what made the corrections silently not apply).

    Returns None (and warns) when the entries clearly belong to different samples, so a mixed input never gets a
    sample-specific correction by accident: the entries are compared by the part of the name before the first "_".
    """
    if explicit:
        return re.sub(r"\.txt$", "", str(explicit).strip())
    names = []
    for entry in input_list or []:
        parts = Path(str(entry)).parts
        tier = next((k for k, part in enumerate(parts) if part in ("NANOAODSIM", "NANOAOD") and k > 0), None)
        if tier is not None:
            names.append(parts[tier - 1])
            continue
        stem = Path(str(entry)).stem
        stem = re.sub(r"-" + _UUID_RE.pattern + r"$", "", stem)
        names.append(None if _UUID_RE.fullmatch(stem) else stem)
    names = [n for n in names if n]
    if not names:
        return None
    if len({n.split("_")[0] for n in names}) > 1:
        logging.warning("Input mixes several samples (%s ...): no sample-specific correction will be applied", names[:3])
        return None
    return names[0]


def run_analysis(args):
    """Run basic analysis."""
    logging.info("Running basic analysis...")

    # Load configuration
    config = load_config(args.config)
    if args.data:
        config.setdefault("data", {})["is_data"] = True
    config.setdefault("data", {})["is_signal"] = _is_signal_sample(args.input)
    config["data"]["sample_name"] = _sample_name_from_input(args.input, getattr(args, "sample_name", None))
    if getattr(args, "one_mc_for_all", False):
        config.setdefault("data", {})["one_mc_for_all"] = True

    # Initialize processor
    processor = DarkBottomLineProcessor(config)

    # Load events from ROOT file
    try:
        import uproot
        import awkward as ak

        input_files = _get_input_files(args.input)
        logging.info(f"Loading events from {str(input_files)} files")

        if args.max_events is not None and args.max_events < 0:
            args.max_events = None

        events = uproot.concatenate([f"{path}:Events" for path in input_files])

        # Limit events if specified
        if args.max_events and args.max_events > 0 and len(events) > args.max_events:
            events = events[:args.max_events]
            logging.info(f"Limited to {args.max_events} events")

        logging.info(f"Loaded {len(events)} events")

        # Process events (optionally save event-level selection)
        results = processor.process(events, event_selection_output=args.event_selection_output)

        # Save results
        import pickle
        import os

        # Create output directory if it doesn't exist
        outdir = os.path.dirname(args.output)
        if outdir:
            os.makedirs(outdir, exist_ok=True)

        with open(args.output, 'wb') as f:
            pickle.dump(results, f)

        logging.info(f"Results saved to {args.output}")

    except Exception as e:
        logging.error(f"Error processing events: {e}")
        raise

    logging.info("Basic analysis completed!")


def _merge_pickle_outputs(files: List[str], output_path: str):
    """Merge multiple pickle files containing coffea accumulators."""
    if not files:
        logging.warning("No files to merge.")
        return

    logging.info(f"Merging {len(files)} files into {output_path}")

    try:
        import pickle

        # Load the first file to initialize the merged accumulator
        with open(files[0], 'rb') as f:
            merged_accumulator = pickle.load(f)

        # Loop over the rest of the files and add them to the merged accumulator
        for file_path in files[1:]:
            with open(file_path, 'rb') as f:
                accumulator = pickle.load(f)
            # The loaded objects are coffea accumulators, so they support the `add` operation.
            if isinstance(merged_accumulator, dict) and isinstance(accumulator, dict):
                # Custom merging for dictionaries of histograms
                for key, value in accumulator.items():
                    if key in merged_accumulator and hasattr(merged_accumulator[key], 'add'):
                        merged_accumulator[key].add(value)
                    else:
                        merged_accumulator[key] = value
            elif hasattr(merged_accumulator, 'add'):
                 merged_accumulator.add(accumulator)
            else:
                raise TypeError(f"Unsupported accumulator type for merging: {type(merged_accumulator)}")


        # Save the merged accumulator
        with open(output_path, 'wb') as f:
            pickle.dump(merged_accumulator, f)

        logging.info(f"Successfully merged results to {output_path}")

    except Exception as e:
        logging.error(f"Error merging files: {e}")
        raise
    finally:
        # Clean up temporary files
        import os
        for file_path in files:
            try:
                os.remove(file_path)
                logging.debug(f"Removed temporary file: {file_path}")
            except OSError as e:
                logging.error(f"Error removing temporary file {file_path}: {e}")


def _add_dnn_scores_to_events(events, model_path: str, config_path: Optional[str],
                              score_branch: str = "ml_score",
                              objects: dict = None, config: dict = None):
    """Score all events with trained DNN; return ak.Array with ml_score field added.

    When *objects* and *config* are provided, uses the standard variable
    pipeline (compute_event_variables) so that the DNN sees the same
    feature values as the region-analysis and plotting code.
    """
    import awkward as ak
    from dnn.common import sanitize_feature_frame
    import pandas as _pd

    inference = DNNInference(model_path, config_path=config_path)
    features = inference.features
    n = len(events)

    if objects is not None and config is not None:
        df = _build_dnn_feature_matrix_from_events(events, objects, config, features)
    else:
        # Legacy: direct field lookup
        X_parts = {}
        for feat in features:
            if feat in events.fields:
                X_parts[feat] = np.asarray(ak.to_numpy(events[feat]), dtype="f8")
            else:
                X_parts[feat] = np.full(n, -9999.0, dtype="f8")
        df = _pd.DataFrame(X_parts)
        df = sanitize_feature_frame(df)

    X = df.to_numpy(dtype="f8")
    # None -> DNNInference defaults to its checkpoint's benchmark masspoint
    # for parametric models; ignored for non-parametric models.
    scores = inference.predict(X, None).ravel().astype("float32")

    # Append ml_score to events ak.Array
    events_with_score = ak.with_field(events, ak.Array(scores), score_branch)
    logging.info("DNN scoring complete: n=%d score_branch=%s", n, score_branch)
    return events_with_score


def _build_dnn_feature_matrix_from_events(
    events: "ak.Array",
    objects: dict,
    config: dict,
    features: list,
) -> "pd.DataFrame":
    """Build DNN feature matrix using compute_event_variables.

    Uses the same variable computation pipeline as the EVENTSELECTION output
    (variables.py), ensuring DNN training/inference sees exactly the same
    features as the plotting and region-analysis code. Feature names must
    match compute_event_variables() output keys exactly (configs/dnn.yaml
    features: is the source of truth) — no aliasing.
    """
    import pandas as _pd
    from .variables import compute_event_variables
    from dnn.common import sanitize_feature_frame

    n = len(events)

    # Compute all flat scalar variables via the standard pipeline
    all_vars = compute_event_variables(events, objects, config)

    X_dict: dict = {}
    for feat in features:
        arr = all_vars.get(feat)
        if arr is not None:
            X_dict[feat] = np.asarray(arr, dtype="f8").ravel()
        else:
            X_dict[feat] = np.full(n, -9999.0, dtype="f8")

    df = _pd.DataFrame(X_dict)
    df = sanitize_feature_frame(df)
    return df


def _train_dnn_on_events(events, train_dnn_config: str, dnn_outdir: str, args,
                         objects: dict = None, config: dict = None,
                         y_train: np.ndarray = None,
                         dnn_plotdir: str = None) -> Tuple[np.ndarray, str]:
    """Train DNN on selected events (in-memory); return (scores, model_path).

    Scores array aligns 1:1 with events — same length, float32.
    Model artifacts (dnn_model.pt, scaler.json, features.json, train_metrics.json)
    written to dnn_outdir (default: data/dnn).
    Training plots written to dnn_plotdir (default: outputs/dnn).

    When *y_train* is provided, the internal per-file label-building and
    data-exclusion logic is skipped entirely — the caller guarantees that
    *events* contains only MC events with correct labels.
    """
    import awkward as ak
    import pandas as pd
    from dnn.common import sanitize_feature_frame
    from dnn.make_trees import _is_data, _is_signal_heuristic, _is_test_sample

    n = len(events)
    sig_patterns = tuple(getattr(args, "signal_pattern", None) or ())
    sig_prefix = getattr(args, "signal_prefix", None)
    label_csv_path = getattr(args, "label_csv", None)

    # Build label array.  When *y_train* is provided externally (integrated
    # path with correct per-file→per-event alignment), skip the internal
    # per-file label-building and data-exclusion logic entirely.
    if y_train is not None:
        y = np.asarray(y_train, dtype="i4")
        keep = np.ones(len(y), dtype=bool)  # caller already excluded data
        n_data_skipped = 0
        if np.unique(y).size < 2:
            logging.warning("Only one class present — skipping DNN training, scores set to 0.5")
            return np.full(n, 0.5, dtype="float32"), ""
    else:
        input_files = _get_input_files(args.input)
        import os as _os

        # Phase 1: collect per-file info (entry counts, labels, data flags)
        file_entries: list = []
        if label_csv_path:
            import csv as _csv
            label_map = {}
            with open(label_csv_path, "r", newline="") as fp:
                for row in _csv.DictReader(fp):
                    label_map[str(row["path"]).strip()] = int(row["label"])
            for fpath in input_files:
                key = fpath if fpath in label_map else _os.path.basename(fpath)
                lbl = label_map.get(key, 0)
                is_data = _is_data(fpath)
                if is_data or _is_test_sample(fpath):
                    lbl = -1  # sentinel: will be excluded
                with uproot.open(fpath) as f:
                    cnt = int(f["Events"].num_entries)
                file_entries.append((cnt, lbl, is_data))
        else:
            for fpath in input_files:
                is_data = _is_data(fpath)
                if is_data or _is_test_sample(fpath):
                    sig = -1  # sentinel: will be excluded
                else:
                    sig = 1 if _is_signal_heuristic(fpath, sig_patterns, sig_prefix) else 0
                with uproot.open(fpath) as f:
                    cnt = int(f["Events"].num_entries)
                file_entries.append((cnt, sig, is_data))

        # Phase 2: build per-event y and a keep-mask (True = keep for training)
        y_parts = []
        keep_parts = []
        n_data_skipped = 0
        for cnt, sig, is_data in file_entries:
            # sig < 0 marks data files and test/placeholder samples alike: they
            # are written out with a dummy label but dropped by the keep-mask.
            if sig < 0:
                y_parts.append(np.full(cnt, -1, dtype="i4"))
                keep_parts.append(np.zeros(cnt, dtype=bool))
                if is_data:
                    n_data_skipped += cnt
            else:
                y_parts.append(np.full(cnt, sig, dtype="i4"))
                keep_parts.append(np.ones(cnt, dtype=bool))
        y_full = np.concatenate(y_parts)[:n]
        keep = np.concatenate(keep_parts)[:n]

        if n_data_skipped > 0:
            logging.info("Excluded %d data events from DNN training (files: %s)",
                         n_data_skipped,
                         [f for f in input_files if _is_data(f)])

        # Filter to non-data events only
        y = y_full[keep]
        if np.unique(y).size < 2:
            logging.warning("Only one class present after excluding data — skipping DNN training, scores set to 0.5")
            return np.full(n, 0.5, dtype="float32"), ""

    # Build full feature matrix from all events (data + MC)
    n_keep = int(keep.sum())
    _dnn_yaml = load_config(train_dnn_config)
    feat_list = _dnn_yaml.get("features")
    if not feat_list:
        raise ValueError(
            f"'{train_dnn_config}' has no features: list — required for DNN training."
        )

    if objects is not None and config is not None:
        # Use standard variable-computation pipeline (compute_event_variables)
        X_full_df = _build_dnn_feature_matrix_from_events(
            events, objects, config, feat_list
        )
        X_dict_full = {c: X_full_df[c].to_numpy(dtype="f8") for c in X_full_df.columns}
    else:
        # Fallback: direct field lookup
        X_dict_full = {}
        for feat in feat_list:
            if feat in events.fields:
                X_dict_full[feat] = np.asarray(ak.to_numpy(events[feat]), dtype="f8")
            else:
                X_dict_full[feat] = np.full(n, -9999.0, dtype="f8")

    # Training subset: non-data events only
    X_dict_train = {feat: arr[keep] for feat, arr in X_dict_full.items()}
    X_df = pd.DataFrame(X_dict_train)
    X_df = sanitize_feature_frame(X_df)

    # Weights, filtered to non-data events
    if "full_event_weight" in events.fields:
        w_full = np.asarray(ak.to_numpy(events["full_event_weight"]), dtype="f8")
        w_full = np.where(np.isfinite(w_full), w_full, 0.0)
        w = w_full[keep]
    else:
        w = np.ones(n_keep, dtype="f8")

    _plot_dir = dnn_plotdir if dnn_plotdir is not None else "outputs/dnn"
    trainer = DNNTrainer(train_dnn_config)
    metrics = trainer.train_from_arrays(
        X=X_df, y=y, w=w,
        feature_sources={},
        outdir=dnn_outdir,
        plot_dir=_plot_dir,
    )
    model_path = str(Path(dnn_outdir) / "dnn_model.pt")
    logging.info("DNN trained — AUC(val)=%.4f  model=%s", metrics.get("auc_val", float("nan")), model_path)

    # Score ALL events (including data) with the just-trained model
    # X_full is the feature matrix for every event; data events are scored but not trained on
    X_full = pd.DataFrame(X_dict_full)
    X_full = sanitize_feature_frame(X_full)
    # This inline (per-analyze) training path has no GenModel mass source to
    # train on, so it always trains/scores non-parametrically regardless of
    # dnn.yaml's parametric_input — mirrors train_from_arrays(mass=None) above.
    scores = trainer.predict(X_full.to_numpy(dtype="f8"), None).ravel().astype("float32")
    return scores, model_path


def _plot_dnn_score_only(scores: np.ndarray, plot_dir: str) -> None:
    """Write a simple DNN score distribution plot when --dnn-only is set."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    Path(plot_dir).mkdir(parents=True, exist_ok=True)
    s = np.clip(scores, 0.0, 1.0)
    plt.figure(figsize=(7, 5))
    plt.hist(s, bins=50, range=(0, 1), color="#3f90da", edgecolor="black", linewidth=0.6)
    plt.xlabel("DNN score (ml_score)")
    plt.ylabel("Events")
    plt.title("DNN score distribution (all passing events)")
    plt.grid(alpha=0.25)
    plt.tight_layout()
    out = Path(plot_dir) / "dnn_score_distribution.png"
    plt.savefig(out, dpi=300)
    plt.close()
    logging.info("DNN score plot saved to %s", out)


# Events per chunk when reading an EVENTSELECTION.root Events tree for region
# analysis. The chunk sets the working-set floor; the rest of the peak is the selected
# events kept per region (all fields), which is why jobs on region-heavy samples
# (DY, W+jets) need more memory than their input size suggests.
EVENTSEL_STEP_SIZE = 100_000


def _read_weighted_total_events(f) -> float:
    """weighted_total_events TH1 of an EVENTSELECTION.root, 0.0 if absent/unreadable."""
    for key in ("weighted_total_events", "weighted_total_events;1"):
        if key in f:
            try:
                return float(f[key].values()[0])
            except Exception:
                pass
    return 0.0


GENMODEL_WTE_PREFIX = "weighted_total_events_"


def _read_weighted_total_events_per_genmodel(f) -> Dict[str, float]:
    """{"GenModel_<point>": generated weighted events} from the weighted_total_events_GenModel_*
    TH1s of a multi-point signal EVENTSELECTION.root; empty if the file has none."""
    out: Dict[str, float] = {}
    try:
        keys = list(f.keys())
    except Exception:
        return out
    for key in keys:
        name = str(key).split(";")[0]
        if name.startswith(GENMODEL_WTE_PREFIX + "GenModel_"):
            try:
                out[name[len(GENMODEL_WTE_PREFIX):]] = float(f[key].values()[0])
            except Exception:
                pass
    return out


def _concat_optional(parts: list):
    """Concatenate numpy/awkward parts; None if there are none or any part is None."""
    import awkward as ak
    if not parts or any(p is None for p in parts):
        return None
    if any(isinstance(p, ak.Array) for p in parts):
        return ak.concatenate([ak.Array(p) for p in parts])
    return np.concatenate([np.asarray(p) for p in parts])


def _finalize_chunked_validation(val: Dict, region_totals: Dict[str, int],
                                 overlaps: Dict[str, int], n_total: int,
                                 region_manager) -> Dict:
    """Rebuild region_validation from whole-file totals (RegionManager.validate_regions logic)."""
    if val.get("status") != "completed":
        return val
    settings = region_manager.settings
    min_events = settings.get("min_events", 10)
    max_overlap = settings.get("max_overlap", 0.1)
    check_overlap = region_manager.validation.get("check_overlap", True)
    out = {"status": "completed", "regions": {}, "overlaps": {}, "warnings": []}
    names = list(region_totals)
    for name in names:
        n = region_totals[name]
        out["regions"][name] = {"n_events": n, "fraction": n / n_total if n_total > 0 else 0.0}
        if n < min_events:
            out["warnings"].append(f"Region {name} has only {n} events (minimum: {min_events})")
    if check_overlap:
        for i in range(len(names)):
            for j in range(i + 1, len(names)):
                t1, t2 = region_totals[names[i]], region_totals[names[j]]
                if t1 > 0 and t2 > 0:
                    key = f"{names[i]}_{names[j]}"
                    n_ov = overlaps.get(key, 0)
                    frac = float(n_ov) / min(t1, t2)
                    out["overlaps"][key] = {"n_overlap": n_ov, "fraction": frac}
                    if frac > max_overlap:
                        out["warnings"].append(
                            f"High overlap between {names[i]} and {names[j]}: {frac:.2f}")
    return out


def process_eventselection_file(
    file_path: str,
    config: Dict[str, Any],
    regions_config: str,
    *,
    is_data: bool,
    xsec: Optional[float],
    dnn_inference=None,
    dnn_mass_scan=None,
    step_size: int = EVENTSEL_STEP_SIZE,
) -> Optional[Dict[str, Any]]:
    """
    Region analysis of ONE EVENTSELECTION.root, reading its Events tree in chunks.

    Returns the same per-sample result dict as one process_from_eventselection call on the
    whole tree (region_histograms concatenated, cutflows and counts summed), with
    metadata.weighted_total_events / xsec / sample set. Returns None if the file has no
    Events tree. Memory scales with step_size and with the selected events kept per region,
    not with the file size.
    """
    import copy
    import uproot

    stem = Path(str(file_path)).stem
    analyzer = DarkBottomLineAnalyzer(config, regions_config)
    rm = analyzer.region_manager

    total: Optional[Dict[str, Any]] = None
    hist_w: Dict[str, list] = {}
    hist_v: Dict[str, Dict[str, list]] = {}
    reg_parts: Dict[str, list] = {}
    val_regions: Dict[str, int] = {}
    val_overlaps: Dict[str, int] = {}
    n_total = 0
    n_chunks = 0

    with uproot.open(str(file_path)) as f:
        if "Events" not in f:
            logging.warning("No Events tree in %s — skipping", stem)
            return None
        wte = _read_weighted_total_events(f)
        wte = wte if wte > 0 else 1.0
        wte_gm = _read_weighted_total_events_per_genmodel(f)
        tree = f["Events"]
        if tree.num_entries == 0:
            chunks = iter([tree.arrays(library="np")])
        else:
            chunks = tree.iterate(library="np", step_size=step_size)

        for chunk in chunks:
            # analyzer.accumulator is reused across calls: everything except
            # region_histograms (a fresh dict each call) is read out right here.
            res = analyzer.process_from_eventselection(
                branches=dict(chunk),
                weighted_total_events=wte,
                is_data=is_data,
                dnn_inference=dnn_inference,
                dnn_mass_scan=dnn_mass_scan,
            )
            n_chunks += 1
            n_ev = int(res["metadata"]["n_events_processed"])
            n_total += n_ev

            for region, payload in res["region_histograms"].items():
                hist_w.setdefault(region, []).append(np.asarray(payload["weight"]))
                fields = hist_v.setdefault(region, {})
                for field, arr in payload["values"].items():
                    fields.setdefault(field, []).append(np.asarray(arr))

            for region, r in res["regions"].items():
                if r.get("n_events", 0) > 0:
                    reg_parts.setdefault(region, []).append(r)
                else:
                    reg_parts.setdefault(region, [])

            val = res.get("region_validation", {})
            if val.get("status") == "completed":
                for region, v in val["regions"].items():
                    val_regions[region] = val_regions.get(region, 0) + int(v["n_events"])
                for key, v in val["overlaps"].items():
                    val_overlaps[key] = val_overlaps.get(key, 0) + int(v["n_overlap"])

            if total is None:
                total = {k: copy.deepcopy(v) for k, v in res.items()
                         if k not in ("region_histograms", "regions", "region_validation")}
                total["region_validation"] = {"status": val.get("status")}
                total["region_cutflow_steps"] = {
                    r: {c: float(y) for c, y in s.items()}
                    for r, s in res.get("region_cutflow_steps", {}).items()}
                total["region_cutflow"] = {
                    "total_events": n_ev,
                    "regions": {r: {"n_events": int(v["n_events"])}
                                for r, v in res["region_cutflow"]["regions"].items()},
                }
                total["metadata"] = dict(res["metadata"])
                total["metadata"]["n_events_processed"] = n_ev
            else:
                for region, steps in res.get("region_cutflow_steps", {}).items():
                    dest = total["region_cutflow_steps"].setdefault(region, {})
                    for label, y in steps.items():
                        dest[label] = dest.get(label, 0.0) + float(y)
                cf = total["region_cutflow"]
                cf["total_events"] += n_ev
                for region, v in res["region_cutflow"]["regions"].items():
                    d = cf["regions"].setdefault(region, {"n_events": 0})
                    d["n_events"] += int(v["n_events"])
                total["metadata"]["n_events_processed"] += n_ev
                total["metadata"]["processing_time"] += res["metadata"].get("processing_time", 0.0)

    if total is None:
        return None

    # Region histograms: concatenate raw per-event arrays across chunks.
    region_histograms: Dict[str, Dict[str, Any]] = {}
    for region in list(hist_w):
        w_parts = [w for w in hist_w.pop(region) if len(w)]
        fields = hist_v.pop(region, {})
        values = {}
        for field in list(fields):
            parts = fields.pop(field)  # drop the list so each field's parts are freed once joined
            if parts:
                values[field] = np.concatenate(parts)
            del parts
        region_histograms[region] = {
            "values": values,
            "weight": np.concatenate(w_parts) if w_parts else np.zeros(0, dtype=np.float64),
        }
    total["region_histograms"] = region_histograms

    # Per-region payload: events summed; variables / dnn_scores concatenated.
    regions_out: Dict[str, Any] = {}
    for region, parts in reg_parts.items():
        if not parts:
            regions_out[region] = {"n_events": 0, "variables": {}, "dnn_scores": None}
            continue
        keys = list(parts[0]["variables"])
        regions_out[region] = {
            "n_events": sum(int(p["n_events"]) for p in parts),
            "variables": {k: _concat_optional([p["variables"].get(k) for p in parts]) for k in keys},
            "dnn_scores": _concat_optional([p["dnn_scores"] for p in parts]),
            "region_name": region,
        }
    total["regions"] = regions_out

    cf = total["region_cutflow"]
    for v in cf["regions"].values():
        v["fraction"] = v["n_events"] / cf["total_events"] if cf["total_events"] > 0 else 0.0
    total["region_validation"] = _finalize_chunked_validation(
        total.get("region_validation", {}), val_regions, val_overlaps, n_total, rm)

    meta = total["metadata"]
    meta["weighted_total_events"] = float(wte)  # file-level, NOT summed over chunks
    if wte_gm:
        # per mass point: a multi-point signal file's weighted_total_events covers all points
        meta["weighted_total_events_per_genmodel"] = wte_gm
    meta["xsec"] = xsec
    meta["sample"] = stem
    logging.info("%s: %d events in %d chunk(s)", stem, n_total, n_chunks)
    return total


def _write_pickle_atomic(obj: Any, path: str) -> None:
    """Pickle to <path>.tmp then rename, so a reader never sees a partial file."""
    import os
    import pickle
    tmp = path + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(obj, fh)
    os.replace(tmp, path)


def _region_output_dir(output: str) -> str:
    """--output is a directory unless it names a file (.pkl/.root/.parquet): then its parent."""
    import os
    if os.path.splitext(output)[1] in (".pkl", ".root", ".parquet"):
        return os.path.dirname(output) or "."
    return output


def _run_analyzer_from_eventselection(args):
    """
    Path 2b: load per-sample EVENTSELECTION.root files, run region analysis, save PKL output.

    Reads all ROOT files matching process_groups patterns from --input (folder or list of files),
    runs region cuts via RegionManager (chunked, see process_eventselection_file) and writes one
    PKL per sample to <output>/per_sample/<stem>.pkl. The cross-sample merged.pkl is only built
    with --write-merged: it is not used by plotting (which replays per_sample/) and holds the
    events of every sample in memory.
    """
    import json
    import os
    import uproot
    import pickle

    config = load_config(args.config)
    if args.data:
        config.setdefault("data", {})["is_data"] = True
    is_data = config.get("data", {}).get("is_data", False)

    failed: List[str] = []
    cross_sections: Dict[str, float] = {}
    if getattr(args, "xsection_json", None):
        with open(args.xsection_json) as f:
            _raw_xsec = json.load(f)
        # Flatten the nested {group: [{full_dataset, xsection, ...}]} JSON to a
        # {full_dataset: xsec} dict so per-file lookup below works regardless of
        # year (canonicalized via _find_xsec).
        from darkbottomline.plotting import PlotManager
        cross_sections = PlotManager._normalize_cross_sections(_raw_xsec)

    apply_dnn_flag = getattr(args, "apply_dnn", False)
    dnn_model  = getattr(args, "dnn_model",  None)
    dnn_config = getattr(args, "dnn_config", None)

    # Build the DNN model once (checkpoint + scaler load) instead of per-file —
    # process_from_eventselection is called once per input file below.
    # --apply-dnn is the real on/off toggle (matches the region-from-events
    # plotting path's apply_dnn parameter) — a --dnn-model path alone no
    # longer silently triggers scoring, since that made the flag look like
    # a toggle without behaving like one.
    dnn_inference = None
    dnn_mass_scan = None
    if apply_dnn_flag and dnn_model:
        from darkbottomline.dnn_inference import DNNInference
        dnn_inference = DNNInference(dnn_model, config_path=dnn_config)
        dnn_mass_scan = _resolve_mass_scan(getattr(args, "dnn_mass_scan", None), dnn_inference)
    elif dnn_model and not apply_dnn_flag:
        logging.warning(
            "--dnn-model given without --apply-dnn — DNN scoring skipped. "
            "Pass --apply-dnn to enable it."
        )

    raw_inputs = _get_input_files(args.input)
    # Expand any directories to their ROOT files
    input_files = []
    for p in raw_inputs:
        if os.path.isdir(p):
            input_files.extend(sorted(str(f) for f in Path(p).iterdir()
                                      if f.suffix in (".root", ".pkl")))
        else:
            input_files.append(p)

    out_dir = _region_output_dir(args.output) if args.output else None
    pkl_dir = None
    if out_dir:
        pkl_dir = os.path.join(out_dir, "per_sample")
        os.makedirs(pkl_dir, exist_ok=True)

    write_merged = getattr(args, "write_merged", False)
    merged_result: Optional[Dict] = None
    n_processed = 0

    from darkbottomline.plotting import _find_xsec
    from dnn.make_trees import _is_data as _fname_is_data, _is_signal_heuristic
    n_bkg_scored = n_sig_scored = n_data_scored = 0
    for file_path in input_files:
        stem = Path(file_path).stem
        # Canonicalized lookup so 2022/23 (_2J) and 2024 (Bin-2J-) stems, and the
        # SMHiggs renames, all resolve to the right xsec.
        xsec = _find_xsec(stem, cross_sections)
        if xsec is None:
            xsec = _find_xsec(stem.replace("_EVENTSELECTION", ""), cross_sections)
        try:
            result = process_eventselection_file(
                file_path, config, args.regions_config,
                is_data=is_data, xsec=xsec,
                dnn_inference=dnn_inference, dnn_mass_scan=dnn_mass_scan,
            )
        except Exception as exc:
            logging.error("Region analysis failed for %s: %s", stem, exc, exc_info=True)
            failed.append(stem)
            continue
        if result is None:
            continue
        n_processed += 1

        if dnn_inference is not None:
            if is_data or _fname_is_data(file_path):
                n_data_scored += 1
            elif _is_signal_heuristic(file_path, (), None):
                n_sig_scored += 1
            else:
                n_bkg_scored += 1

        if pkl_dir:
            # DNN-scored PKLs carry _DNNAPPLIED so they are never mistaken for unscored ones;
            # plotting.py cuts names at "_EVENTSELECTION", so xsec/pattern matching is unaffected.
            pkl_name = stem + ("_DNNAPPLIED" if dnn_inference is not None else "") + ".pkl"
            _write_pickle_atomic(result, os.path.join(pkl_dir, pkl_name))
        if write_merged:
            merged_result = result if merged_result is None else _merge_region_results(merged_result, result)
        logging.debug("Processed %s (wte=%.1f)", stem, result["metadata"]["weighted_total_events"])

    if dnn_inference is not None:
        logging.info(
            "DNN scores added to events (ml_score) for %d background file(s), "
            "%d signal file(s), %d data file(s)",
            n_bkg_scored, n_sig_scored, n_data_scored,
        )

    strict = getattr(args, "per_sample_only", False)  # batch jobs: failures must reach the exit code
    if n_processed == 0:
        logging.error("No files processed — nothing to save.")
        if strict:
            sys.exit(1)
        return

    if out_dir:
        logging.info("Per-sample PKLs written to %s", pkl_dir)
    if write_merged and out_dir:
        merged_out = os.path.join(out_dir, "merged.pkl")
        analyzer = DarkBottomLineAnalyzer(config, args.regions_config)
        analyzer.accumulator = merged_result
        _root_logger = logging.getLogger()
        _prev_level = _root_logger.level
        _root_logger.setLevel(logging.WARNING)
        try:
            analyzer.save_results(merged_out, output_format=args.output_format)
        finally:
            _root_logger.setLevel(_prev_level)
        logging.info("Per-sample PKLs merged into %s", merged_out)
    if failed:
        logging.error("Region analysis failed for %d file(s): %s", len(failed), ", ".join(failed))
        if strict:
            sys.exit(1)


def _merge_region_results(a: Dict, b: Dict) -> Dict:
    """Shallow-merge two region-analysis result dicts (add histogram counts)."""
    import copy
    merged = copy.deepcopy(a)
    # region_histograms: raw per-event {"values": {field: array}, "weight":
    # array} — no binning here, so merging means concatenating the raw
    # arrays across files, not summing bin contents.
    for region, payload in b.get("region_histograms", {}).items():
        b_values = payload.get("values", {}) if isinstance(payload, dict) else {}
        b_weight = payload.get("weight") if isinstance(payload, dict) else None
        dest = merged.setdefault("region_histograms", {}).setdefault(
            region, {"values": {}, "weight": np.zeros(0)}
        )
        if b_weight is not None:
            try:
                dest["weight"] = np.concatenate([dest["weight"], np.asarray(b_weight)])
            except Exception:
                pass
        for field, arr in b_values.items():
            try:
                arr = np.asarray(arr)
                if field not in dest["values"]:
                    dest["values"][field] = arr
                else:
                    dest["values"][field] = np.concatenate([dest["values"][field], arr])
            except Exception:
                pass
    for region, steps in b.get("region_cutflow_steps", {}).items():
        dest = merged.setdefault("region_cutflow_steps", {}).setdefault(region, {})
        for cut_label, val in steps.items():
            dest[cut_label] = dest.get(cut_label, 0.0) + float(val)
    for region, res in b.get("regions", {}).items():
        merged.setdefault("regions", {})[region] = res
    wte_a = merged.get("metadata", {}).get("weighted_total_events", 0.0)
    wte_b = b.get("metadata", {}).get("weighted_total_events", 0.0)
    merged.setdefault("metadata", {})["weighted_total_events"] = wte_a + wte_b
    gm_a = merged["metadata"].get("weighted_total_events_per_genmodel") or {}
    gm_b = b.get("metadata", {}).get("weighted_total_events_per_genmodel") or {}
    if gm_a or gm_b:
        merged["metadata"]["weighted_total_events_per_genmodel"] = {
            k: gm_a.get(k, 0.0) + gm_b.get(k, 0.0) for k in set(gm_a) | set(gm_b)}
    return merged


def _trigger_plots(args):
    """Call make_event_plots for --make-region-plots and/or --make-event-selection-plots."""
    make_region_plots_flag    = getattr(args, "make_region_plots", False)
    make_evsel_flag    = getattr(args, "make_event_selection_plots", False)
    if not make_region_plots_flag and not make_evsel_flag:
        return
    # If --region-results, create temp folder with pattern-named PKL copies
    import os as _os2
    region_pkl = getattr(args, "region_results", None)
    if region_pkl:
        if _os2.path.isdir(str(region_pkl)):
            # Directory of per-sample PKLs — use as input_folder
            # Save original ROOT dir for cutflow lookups
            args.root_input_folder = getattr(args, "input_folder", None) or (
                args.input[0] if isinstance(getattr(args, "input", None), list) and args.input
                else getattr(args, "input", None)
            )
            args.input_folder = str(region_pkl)
        elif _os2.path.isfile(str(region_pkl)):
            # Single merged PKL — replicate per pattern for matching
            import tempfile, shutil, yaml as _yaml
            td = tempfile.mkdtemp(prefix='rplot_')
            _cfg = {}
            if getattr(args, 'plot_config', None):
                with open(args.plot_config) as _f:
                    _cfg = _yaml.safe_load(_f)
            _pats = set()
            for _g in ['process_groups','signal_groups','data_groups']:
                for _v in _cfg.get(_g,{}).values():
                    if isinstance(_v,dict) and 'patterns' in _v:
                        _pats.update(_v['patterns'])
            if not _pats:
                _pats = {'merged'}
            for _p in _pats:
                shutil.copy(str(region_pkl), f'{td}/{_p}.pkl')
            args.input_folder = td
    # make_event_plots needs input_folder
    if not getattr(args, "input_folder", None):
        import os
        # region-analysis/event-selection-plots: --input is the folder
        raw = getattr(args, "input", None)
        if raw:
            candidate = raw[0] if isinstance(raw, list) else raw
            if os.path.isdir(candidate):
                args.input_folder = candidate
        # full mode: derive from --event-selection-output
        if not getattr(args, "input_folder", None):
            evsel_out = getattr(args, "event_selection_output", None)
            if evsel_out:
                args.input_folder = os.path.dirname(evsel_out)
        if not getattr(args, "input_folder", None):
            logging.warning("--make-region-plots requested but no input_folder derivable from --input or --event-selection-output")
            return
    args.data_folder   = None
    args.process_groups = getattr(args, "process_groups", None)
    # map plot-specific args that may differ in name
    if not getattr(args, "variables", None):
        args.variables = getattr(args, "plot_variables", None)
    if not getattr(args, "regions", None):
        args.regions   = getattr(args, "plot_regions", None)
    if make_region_plots_flag:
        if getattr(args, "region_results", None):
            logging.info("Producing region plots from merged PKL File (ROOT→PKL→plot)")
            args.mode = "region"
        else:
            logging.info("Producing region plots (ROOT→plot, no PKL replay)...")
            args.mode = "region-from-events"
        make_event_plots(args)
    if make_evsel_flag:
        logging.info("Producing event-selection plots...")
        args.mode = "event-selection"
        make_event_plots(args)


def run_analyzer(args):
    """Run analysis pipeline."""
    # Translate --mode into internal flags
    mode = getattr(args, "mode", "full")
    # backward compat: old --event-selection-only true still works
    _old_esel = getattr(args, "event_selection_only", "false")
    if isinstance(_old_esel, str) and _old_esel.lower() == "true":
        mode = "event-selection"
    # old --from-eventselection still works
    if getattr(args, "from_eventselection", False):
        mode = "region-analysis"

    args.event_selection_only = "true" if mode == "event-selection" else "false"
    args.from_eventselection   = (mode == "region-analysis")

    make_evsel_plots = getattr(args, "make_event_selection_plots", False)

    mode_labels = {
        "event-selection": (
            "Producing event-selection plots (EVENTSELECTION.root → stacked plots)..."
            if make_evsel_plots else
            "Running event selection (NanoAOD → EVENTSELECTION.root)..."
        ),
        "region-analysis": "Running region analysis (EVENTSELECTION.root → region plots (ROOT→PKL→plot))...",
        "full":            "Running full pipeline (NanoAOD → event-selection + regions)...",
    }
    logging.info(mode_labels.get(mode, "Running analysis..."))

    # event-selection + --make-event-selection-plots → plot only, no NanoAOD processing
    if mode == "event-selection" and make_evsel_plots:
        args.input_folder   = args.input[0]
        args.data_folder    = None
        args.process_groups = getattr(args, "process_groups", None)
        args.variables      = getattr(args, "plot_variables", None)
        args.regions        = getattr(args, "plot_regions", None)
        args.mode           = "event-selection"
        make_event_plots(args)
        return

    # region-analysis mode: delegate to _run_analyzer_from_eventselection then plot.
    if mode == "region-analysis":
        if getattr(args, "per_sample_only", False):
            if not args.output:
                logging.error("--per-sample-only requires --output <dir>")
                sys.exit(1)
            _run_analyzer_from_eventselection(args)
        elif getattr(args, "region_results", None):
            _trigger_plots(args)
        else:
            _run_analyzer_from_eventselection(args)
            if not getattr(args, "skip_plots", False):
                # Chain plotting through the per-sample PKLs that were just
                # written, rather than re-reading EVENTSELECTION.root directly
                # — PKL replay is the mandatory path (region_cutflow_steps and
                # other PKL-only fields must be exercised, not silently
                # bypassed). Point at the per_sample/ DIRECTORY, not
                # merged.pkl: _trigger_plots's single-file branch replicates
                # one merged.pkl once per process-group pattern (cli.py's
                # "Single merged PKL" branch below), so a group with N
                # patterns would sum N copies of the FULL merged dataset
                # instead of N real per-sample files — silently inflating
                # every yield. The directory branch uses the real per-sample
                # PKLs directly, one file per pattern match, correctly scaled.
                import os as _os3
                if args.output:
                    _out_dir3 = _region_output_dir(args.output)
                    _per_sample_dir = _os3.path.join(_out_dir3, 'per_sample')
                    if _os3.path.isdir(_per_sample_dir):
                        args.region_results = _per_sample_dir
                    else:
                        logging.warning(
                            "per_sample/ dir not found at %s after region analysis — "
                            "falling back to plotting directly from EVENTSELECTION.root",
                            _per_sample_dir,
                        )
                _trigger_plots(args)
        return

    # Unified pipeline flags
    dnn_model = getattr(args, "dnn_model", None)
    dnn_config = getattr(args, "dnn_config", None)
    train_dnn_config = getattr(args, "train_dnn", None)
    dnn_outdir = getattr(args, "dnn_outdir", "data/dnn")
    dnn_plotdir = getattr(args, "dnn_plotdir", "outputs/dnn")
    dnn_only = getattr(args, "dnn_only", False)

    # DNN training requires full event set → fall back to iterative
    if train_dnn_config and args.executor in ("futures", "dask"):
        logging.warning(
            "DNN training requested but Coffea %s executor cannot train. "
            "Falling back to iterative executor.",
            args.executor,
        )
        args.executor = "iterative"
    # DNN scoring works per-chunk in Coffea path — no fallback needed

    event_selection_only = (mode == "event-selection")

    # Validate arguments
    if event_selection_only:
        if not args.event_selection_output:
            logging.error("--event-selection-output required with --mode event-selection")
            sys.exit(1)
        logging.info("Event selection only mode: will stop after event selection (no region analysis)")
    elif not dnn_only:
        # regions-config always required for full mode
        if not args.regions_config:
            logging.error("--regions-config required for --mode full")
            sys.exit(1)
        # --output required only when saving PKL (not needed if only making plots)
        make_plots_any = getattr(args, "make_region_plots", False) or getattr(args, "make_event_selection_plots", False)
        if not args.output and not make_plots_any:
            logging.error("--output or --make-region-plots/--make-event-selection-plots required for --mode full")
            sys.exit(1)

    config = load_config(args.config)
    if args.data:
        config.setdefault("data", {})["is_data"] = True
    config.setdefault("data", {})["is_signal"] = _is_signal_sample(args.input)
    config["data"]["sample_name"] = _sample_name_from_input(args.input, getattr(args, "sample_name", None))
    if getattr(args, "one_mc_for_all", False):
        config.setdefault("data", {})["one_mc_for_all"] = True

    try:
        import uproot
        import awkward as ak
        import os

        is_txt_input = len(args.input) == 1 and args.input[0].endswith(".txt")
        input_files = _get_input_files(args.input)

        input_total_events = None
        try:
            input_total_events = 0
            for file_path in input_files:
                tree = uproot.open(f"{file_path}:Events")
                input_total_events += int(tree.num_entries)
            logging.info(f"Computed input_total_events={input_total_events} from input files")
        except Exception as e:
            logging.warning(f"Could not compute input_total_events from input files: {e}")
            input_total_events = None

        # -1 (or any negative) means "no limit" — treat as None throughout
        if args.max_events is not None and args.max_events < 0:
            args.max_events = None

        # Total events before selection to be saved into event-selection-output metadata.
        # Rule: use --max-events when specified; otherwise use total events from input files.
        # --max-events larger than the input: the input's own event count (the events actually read).
        total_events = args.max_events if args.max_events is not None else None
        if total_events is not None and input_total_events is not None:
            total_events = min(total_events, input_total_events)
        if total_events is None and args.event_selection_output:
            try:
                total_events = 0
                for file_path in input_files:
                    tree = uproot.open(f"{file_path}:Events")
                    total_events += int(tree.num_entries)
                logging.info(f"Computed total_events={total_events} from input files")
            except Exception as e:
                logging.warning(f"Could not compute total_events from input files: {e}")
                total_events = None

        # Parse chunk size argument (can be "auto" or int)
        chunk_size = None
        if hasattr(args, 'chunk_size') and args.chunk_size is not None:
            if isinstance(args.chunk_size, str):
                chunk_size = parse_chunk_size_arg(args.chunk_size)
            else:
                chunk_size = args.chunk_size

        # Auto-optimize chunk size if requested
        if chunk_size is None and args.executor in ["futures", "dask"]:
            logging.info("Auto-optimizing chunk size based on input files...")
            try:
                # Estimate available memory (default: 8GB per worker, conservative)
                # This is a rough estimate - users can override with explicit chunk-size
                available_memory_mb = 8000  # 8GB default
                chunk_size = optimize_chunk_size_for_files(
                    input_files=input_files,
                    available_memory_mb=available_memory_mb,
                    num_workers=args.workers,
                    executor=args.executor,
                )
                logging.info(f"Auto-optimized chunk size: {chunk_size:,} events")
            except Exception as e:
                logging.warning(f"Failed to auto-optimize chunk size: {e}")
                # Fallback to defaults
                chunk_size = 50000 if args.executor == "futures" else 200000
                logging.info(f"Using default chunk size: {chunk_size:,} events")

        # Check if we should use Coffea run_uproot_job with chunk-size
        use_coffea_chunking = (
            COFFEA_AVAILABLE and
            args.executor in ["futures", "dask"] and
            chunk_size is not None
        )

        if use_coffea_chunking:
            # Use Coffea run_uproot_job for chunked processing
            # Import the Coffea processor wrapper (only available if Coffea is installed)
            try:
                from .analyzer import DarkBottomLineAnalyzerCoffeaProcessor
            except ImportError:
                logging.error("DarkBottomLineAnalyzerCoffeaProcessor not available. Coffea may not be installed.")
                raise

            logging.info(f"Using Coffea {args.executor} executor with chunk-size={chunk_size}")

            fileset = {"dataset": {"treename": "Events", "files": input_files}}
            chunksize = chunk_size
            maxchunks = None
            if args.max_events is not None and chunksize > 0:
                maxchunks = max(1, (args.max_events + chunksize - 1) // chunksize)
                logging.info(
                    f"Applying event limit: max-events={args.max_events}, chunk-size={chunksize}, maxchunks={maxchunks}"
                )

            # For event_selection_only mode, use a dummy regions_config
            regions_config_for_coffea = args.regions_config if not event_selection_only else None

            # Auto-detect output format from event_selection_output extension if not explicitly set
            output_format_to_use = args.output_format
            if args.event_selection_output and output_format_to_use == "pkl":
                # Check if explicit format is needed or can be auto-detected
                if args.event_selection_output.endswith('.root'):
                    output_format_to_use = 'root'
                elif args.event_selection_output.endswith('.parquet'):
                    output_format_to_use = 'parquet'

            coffea_analyzer = DarkBottomLineAnalyzerCoffeaProcessor(
                config, regions_config_for_coffea, event_selection_output=args.event_selection_output,
                event_selection_only=event_selection_only, output_format=output_format_to_use,
                max_events=args.max_events, total_events=total_events,
                input_total_events=input_total_events,
                dnn_model=dnn_model, dnn_config=dnn_config,
            )

            if args.executor == "futures":
                runner = Runner(
                    executor=FuturesExecutor(workers=args.workers),
                    chunksize=chunksize,
                    maxchunks=maxchunks,
                    schema=BaseSchema,
                )
                result = runner(fileset, coffea_analyzer)
            elif args.executor == "dask" and DASK_AVAILABLE:
                client = None
                try:
                    client = Client(n_workers=args.workers, timeout=120)
                    try:
                        client.wait_for_workers(args.workers, timeout=60)
                        logging.info(f"Dask client ready with {len(client.scheduler_info()['workers'])} workers")
                    except Exception as e:
                        logging.warning(f"Timeout waiting for workers, continuing anyway: {e}")

                    dask_chunksize = chunksize if chunksize != 50000 else 200000
                    runner = Runner(
                        executor=DaskExecutor(client=client),
                        chunksize=dask_chunksize,
                        maxchunks=maxchunks,
                        schema=BaseSchema,
                    )
                    result = runner(fileset, coffea_analyzer)
                except Exception as e:
                    logging.error(f"Dask execution error: {e}")
                    raise
                finally:
                    if client is not None:
                        try:
                            client.close()
                        except Exception as e:
                            logging.warning(f"Error closing Dask client: {e}")
            else:
                raise ValueError(f"Executor {args.executor} not available or not supported")

            # Runner calls postprocess automatically; call again only as safety net
            if hasattr(coffea_analyzer, 'postprocess'):
                logging.info("Calling postprocess to finalize event_selection_output if needed...")
                result = coffea_analyzer.postprocess(result)

            # Save results (only if not in event_selection_only mode and --output given)
            if not event_selection_only:
                if args.output:
                    analyzer = DarkBottomLineAnalyzer(config, args.regions_config)
                    analyzer.accumulator = result
                    outdir = os.path.dirname(args.output)
                    if outdir:
                        os.makedirs(outdir, exist_ok=True)
                    analyzer.save_results(args.output, output_format=args.output_format)
            else:
                logging.info("Event selection only mode: skipping region analysis and main output save")

        else:
            # Original processing without chunking
            analyzer = DarkBottomLineAnalyzer(config, args.regions_config) if not event_selection_only else None

            if is_txt_input and len(input_files) > 1 and not event_selection_only:
                logging.info("Processing multiple files from .txt file iteratively.")
                temp_files = []
                output_dir = os.path.dirname(args.output)
                os.makedirs(output_dir, exist_ok=True)

                for i, file_path in enumerate(input_files):
                    logging.info(f"Processing file {i+1}/{len(input_files)}: {file_path}")
                    temp_output_path = os.path.join(output_dir, f"temp_{i}.pkl")
                    temp_files.append(temp_output_path)

                    events = uproot.open(f"{file_path}:Events")

                    if args.max_events and args.max_events > 0:
                        events = events.arrays(entry_stop=args.max_events)
                    else:
                        events = events.arrays()

                    events = ak.Array(events)

                    logging.info(f"Loaded {len(events)} events")

                    results = analyzer.process(events, event_selection_output=None) # No event selection output for partial files

                    analyzer.accumulator = results
                    analyzer.save_results(temp_output_path, output_format=args.output_format)

                _merge_pickle_outputs(temp_files, args.output)

            else:
                logging.info(f"Loading events from {len(input_files)} files")
                events = uproot.concatenate([f"{path}:Events" for path in input_files])

                if args.max_events and args.max_events > 0 and len(events) > args.max_events:
                    events = events[:args.max_events]
                    logging.info(f"Limited to {args.max_events} events")

                logging.info(f"Loaded {len(events)} events")

                # Auto-detect output format from event_selection_output extension if not explicitly set
                output_format_to_use = args.output_format
                if args.event_selection_output and output_format_to_use == "pkl":
                    # Check if explicit format is needed or can be auto-detected
                    if args.event_selection_output.endswith('.root'):
                        output_format_to_use = 'root'
                    elif args.event_selection_output.endswith('.parquet'):
                        output_format_to_use = 'parquet'

                if event_selection_only:
                    # Event selection only mode
                    logging.info("Event selection only mode: performing event selection...")
                    analyzer = DarkBottomLineAnalyzer(config, None)
                    results = analyzer.process(events, event_selection_output=args.event_selection_output,
                                              event_selection_only=True, output_format=output_format_to_use,
                                              total_events=total_events, input_total_events=input_total_events)
                    logging.info(f"Event selection completed, saved to {args.event_selection_output}")

                elif train_dnn_config:
                    # ── Apply preselection + compute MC weights BEFORE DNN training ──
                    # Physics rationale: DNN must train on the same phase space
                    # (post-preselection) and with correct event weights
                    # (generator × pileup × btag SF × …).
                    from .objects import build_objects
                    from .selections import _build_event_cut_masks
                    from dnn.make_trees import _is_data, _is_signal_heuristic, _is_test_sample
                    import awkward as _ak

                    n_total = len(events)

                    # Step 0: Build per-file labels + keep-mask for ORIGINAL events
                    # (before preselection) so the alignment is correct.  We then
                    # apply the preselection mask to get per-event labels for the
                    # events that actually enter DNN training.
                    sig_patterns = tuple(getattr(args, "signal_pattern", None) or ())
                    sig_prefix = getattr(args, "signal_prefix", None)
                    y_parts_full = []
                    keep_parts_full = []
                    n_data_total = 0
                    for fpath in input_files:
                        is_data = _is_data(fpath)
                        is_test = _is_test_sample(fpath)
                        with uproot.open(fpath) as f:
                            cnt = int(f["Events"].num_entries)
                        # Data files and test/placeholder samples both get a
                        # dummy label and are dropped by the keep-mask below.
                        if is_data or is_test:
                            y_parts_full.append(np.full(cnt, -1, dtype="i4"))
                            keep_parts_full.append(np.zeros(cnt, dtype=bool))
                            if is_data:
                                n_data_total += cnt
                        else:
                            sig = 1 if _is_signal_heuristic(fpath, sig_patterns, sig_prefix) else 0
                            y_parts_full.append(np.full(cnt, sig, dtype="i4"))
                            keep_parts_full.append(np.ones(cnt, dtype=bool))
                    y_full_orig = np.concatenate(y_parts_full)[:n_total]
                    keep_full_orig = np.concatenate(keep_parts_full)[:n_total]
                    if n_data_total > 0:
                        logging.info(
                            "Identified %d data events (%d total) — will be excluded from DNN training",
                            n_data_total, n_total,
                        )

                    # Step 1: Build physics objects & compute preselection mask
                    objects_all = build_objects(events, config)
                    cut_masks, _ = _build_event_cut_masks(events, objects_all, config)
                    presel_mask = _ak.ones_like(events["event"], dtype=bool)
                    for m in cut_masks.values():
                        presel_mask = presel_mask & _ak.fill_none(m, False, axis=0)
                    # nominal recoil only (MC preselection also keeps shifted-recoil-only events)
                    if objects_all.get("pass_recoil_nominal") is not None:
                        presel_mask = presel_mask & objects_all["pass_recoil_nominal"]

                    # Apply preselection to events, objects, and labels
                    selected_events = events[presel_mask]
                    selected_objects = {k: v[presel_mask] for k, v in objects_all.items()}
                    presel_mask_np = np.asarray(_ak.to_numpy(presel_mask), dtype=bool)
                    y_presel = y_full_orig[presel_mask_np]
                    keep_presel = keep_full_orig[presel_mask_np]
                    n_sel = len(selected_events)
                    logging.info(
                        "Preselection for DNN training: %d / %d events pass (%.1f%%)",
                        n_sel, n_total, 100.0 * n_sel / max(n_total, 1),
                    )

                    if n_sel == 0:
                        logging.error("No events pass preselection — cannot train DNN")
                        sys.exit(1)

                    # Step 2: Filter to MC-only events + compute weights
                    mc_mask = keep_presel  # True = non-data
                    n_mc = int(mc_mask.sum())
                    if n_mc == 0:
                        logging.error("No MC events after preselection — cannot train DNN")
                        sys.exit(1)
                    logging.info("MC events for DNN training: %d / %d preselected", n_mc, n_sel)

                    selected_events_mc = selected_events[mc_mask]
                    selected_objects_mc = {k: v[mc_mask] for k, v in selected_objects.items()}
                    y_train = y_presel[mc_mask]

                    proc_temp = DarkBottomLineProcessor(config)
                    if not config.get("data", {}).get("is_data", False):
                        try:
                            weight_results = proc_temp.correction_manager.compute_event_weights(
                                selected_events_mc, selected_objects_mc
                            )
                            full_weight = _ak.fill_none(
                                weight_results["full_event_weight"], 1.0, axis=0
                            )
                        except Exception as _w_exc:
                            logging.warning(
                                "Weight computation failed, using unit weights: %s", _w_exc
                            )
                            full_weight = _ak.ones_like(
                                selected_events_mc[selected_events_mc.fields[0]]
                            )
                    else:
                        full_weight = _ak.ones_like(
                            selected_events_mc[selected_events_mc.fields[0]]
                        )
                    selected_events_mc = _ak.with_field(
                        selected_events_mc, full_weight, "full_event_weight"
                    )
                    logging.info("MC weights attached to %d training events", n_mc)

                    # Step 3: Train DNN on MC-only preselected + weighted events
                    logging.info("DNN training on %d MC preselected events...", n_mc)
                    _scores_train, model_path = _train_dnn_on_events(
                        selected_events_mc, train_dnn_config, dnn_outdir, args,
                        objects=selected_objects_mc, config=config,
                        y_train=y_train,
                        dnn_plotdir=getattr(args, "dnn_plotdir", "outputs/dnn"),
                    )

                    # Step 4: Score ALL original events using the saved model
                    # (training was on preselected; scoring covers the full dataset
                    #  so ml_score is available for every event entering region analysis)
                    trainer_scoring = DNNTrainer(train_dnn_config)
                    trainer_scoring.load_model(model_path)

                    # Use standard variable pipeline for consistent feature values
                    _dnn_yaml = load_config(train_dnn_config)
                    feat_list = _dnn_yaml.get("features")
                    if not feat_list:
                        raise ValueError(
                            f"'{train_dnn_config}' has no features: list — required for DNN scoring."
                        )
                    X_full_df = _build_dnn_feature_matrix_from_events(
                        events, objects_all, config, feat_list
                    )
                    scores = (
                        trainer_scoring
                        .predict(
                            X_full_df.to_numpy(dtype="f8"),
                            np.zeros(n_total, dtype="f8"),
                        )
                        .ravel()
                        .astype("float32")
                    )
                    events = _ak.with_field(events, _ak.Array(scores), "ml_score")
                    logging.info(
                        "ml_score injected for all %d events "
                        "(model trained on %d preselected events)",
                        n_total, n_sel,
                    )

                    if dnn_only:
                        _plot_dnn_score_only(scores, dnn_plotdir)
                        logging.info(
                            "--dnn-only set: stopping after DNN scoring. "
                            "Training plots in %s", dnn_plotdir
                        )
                    else:
                        results = analyzer.process(
                            events,
                            event_selection_output=args.event_selection_output,
                            event_selection_only=False,
                            output_format=output_format_to_use,
                            total_events=total_events,
                        )
                        if args.output:
                            outdir = os.path.dirname(args.output)
                            if outdir:
                                os.makedirs(outdir, exist_ok=True)
                            analyzer.accumulator = results
                            analyzer.save_results(
                                args.output, output_format=args.output_format
                            )

                elif dnn_model:
                    # Score with existing model → inject ml_score in-memory → optionally region analysis
                    logging.info("Scoring events with DNN model: %s", dnn_model)
                    # Build objects for proper feature-name resolution (MET→MET_pt etc.)
                    from .objects import build_objects as _build_obj
                    _obj_for_dnn = _build_obj(events, config)
                    events = _add_dnn_scores_to_events(
                        events, dnn_model, dnn_config,
                        objects=_obj_for_dnn, config=config,
                    )
                    scores = np.asarray(ak.to_numpy(events["ml_score"]), dtype="f4")

                    if dnn_only:
                        _plot_dnn_score_only(scores, dnn_plotdir)
                        logging.info("--dnn-only set: stopping after DNN scoring. Plots in %s", dnn_plotdir)
                    else:
                        results = analyzer.process(events, event_selection_output=args.event_selection_output,
                                                  event_selection_only=False, output_format=output_format_to_use,
                                                  total_events=total_events)
                        if args.output:
                            outdir = os.path.dirname(args.output)
                            if outdir:
                                os.makedirs(outdir, exist_ok=True)
                            analyzer.accumulator = results
                            analyzer.save_results(args.output, output_format=args.output_format)

                else:
                    results = analyzer.process(events, event_selection_output=args.event_selection_output,
                                              event_selection_only=False, output_format=output_format_to_use,
                                              total_events=total_events, input_total_events=input_total_events)
                    if args.output:
                        outdir = os.path.dirname(args.output)
                        if outdir:
                            os.makedirs(outdir, exist_ok=True)
                        analyzer.accumulator = results
                        analyzer.save_results(args.output, output_format=args.output_format)

    except Exception as e:
        logging.error("Error in multi-region analysis: %s", e, exc_info=True)
        raise

    logging.info("Multi-region analysis completed!")
    _trigger_plots(args)


def make_trees(args):
    """Convert per-sample event-selection ROOT files → ppbbchichi-trees.root."""
    from dnn.make_trees import convert_files

    input_files = _get_input_files(args.input)
    summary = convert_files(
        input_files=input_files,
        output_path=args.output,
        signal_patterns=(args.signal_pattern or None),
        signal_prefix=args.signal_prefix,
        label_csv=args.label_csv,
        weight_branch=args.weight_branch,
        region_name=args.region,
        max_events_per_file=args.max_events,
        verbose=True,
    )
    n_sig = sum(1 for v in summary.values() if v["signal"])
    n_bkg = sum(1 for v in summary.values() if not v["signal"] and not v["isdata"])
    n_data = sum(1 for v in summary.values() if v["isdata"])
    logging.info(
        "make-trees done: %d samples (%d signal, %d background, %d data) → %s",
        len(summary), n_sig, n_bkg, n_data, args.output,
    )




def _load_one_eventsel_file(task: tuple):
    """Load + label + weight one Events ROOT file into a feature frame.

    Module-level (picklable) so it can run as a multiprocessing worker — each
    input file is read and processed completely independently of every other
    file, so this is dispatched across CPU cores instead of the serial
    per-file loop in ``_load_training_data_from_eventsel``.

    Returns either ("ok", fpath, sample, df, y_arr, signed_weight, mass_arr,
    src, n, weight_stats), ("skip", fpath, reason), or ("data", fpath) for a
    data file to skip silently.
    """
    import os
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"

    import uproot
    from dnn.make_trees import _sample_name, _is_data, _is_signal_heuristic, _is_test_sample
    from dnn.data import read_branch_as_array, read_tree_branches_as_arrays
    from dnn.feature_engineering import build_feature_frame_from_tree
    from dnn.common import sanitize_feature_frame
    from .plotting import _find_xsec

    (fpath, feat_list, sig_patterns, signal_prefix, label_map, weight_branch,
     max_events_per_file, signal_cross_sections, background_cross_sections,
     lumi, parametric_input, mass_grid_list, seed, file_index,
     event_fraction, signal_mass_filter) = task

    sample = _sample_name(fpath)

    # Test/placeholder samples carry the same GenModel_* branches as the
    # production signal, so they are refused before any labelling decision.
    if _is_test_sample(fpath):
        return ("skip", fpath, "test/placeholder sample (never used for training)")

    if label_map:
        key = fpath if fpath in label_map else os.path.basename(fpath)
        if key not in label_map:
            return ("error", fpath, f"'{fpath}' not in label-csv")
        sig_flag = bool(label_map[key] == 1)
        data_flag = False
    else:
        data_flag = _is_data(fpath)
        sig_flag = False if data_flag else _is_signal_heuristic(fpath, sig_patterns, signal_prefix)

    if data_flag:
        return ("data", fpath)

    # Independent RNG per file (seeded deterministically from the run seed
    # and the file's position in the input list) so parametric mass sampling
    # stays reproducible across runs without serializing across files.
    _rng = np.random.default_rng((seed, file_index)) if parametric_input else None
    _mass_grid_arr = np.asarray(mass_grid_list, dtype="f8") if parametric_input else None

    try:
        with uproot.open(fpath) as in_f:
            if "Events" not in in_f:
                return ("skip", fpath, "No Events tree")
            tree = in_f["Events"]
            # Randomly keep *event_fraction* of each ROOT file's events for
            # training (signal and background only; data files are skipped
            # above). Deterministic per (run seed, file index); the CLI
            # --max-events-per-sample cap is intentionally not applied here.
            # event_fraction >= 1 reads the whole file (no sampling).
            n_total = int(tree.num_entries)
            if event_fraction >= 1.0:
                keep = None
            else:
                sampling_rng = np.random.default_rng((seed, file_index, 0))
                keep = sampling_rng.random(n_total) < event_fraction
            # Events kept only because a JES/JER-shifted recoil passes the recoil cut (pass_recoil_nominal == 0)
            # are not part of the nominal selection: never trained on.
            if "pass_recoil_nominal" in tree.keys():
                _nom = read_branch_as_array(tree, "pass_recoil_nominal", max_events=None) == 1
                if not _nom.all():
                    keep = _nom if keep is None else (keep & _nom)

            df, src, _ = build_feature_frame_from_tree(
                tree, feat_list,
                max_events=None,
                entry_mask=keep,
            )
            # float32 immediately: the feature frame is the dominant memory
            # item, and building it in float64 doubles every later copy (the
            # concat, the train/val/test splits and the scaled matrices).
            df = sanitize_feature_frame(df).astype("float32", copy=False)
            n = len(df)

            avail = set(tree.keys())
            if weight_branch in avail:
                w_arr = read_branch_as_array(
                    tree, weight_branch, max_events=None, entry_mask=keep
                ).astype("f8")
                w_arr = np.where(np.isfinite(w_arr), w_arr, 0.0)
            else:
                w_arr = np.ones(n, dtype="f8")

            n = min(n, len(w_arr))

            wte = 0.0
            if signal_cross_sections or background_cross_sections:
                for key in ("weighted_total_events", "weighted_total_events;1"):
                    if key in in_f:
                        try:
                            wte = float(in_f[key].values()[0])
                            break
                        except Exception:
                            pass
            wte_gm = _read_weighted_total_events_per_genmodel(in_f)

            if sig_flag and signal_cross_sections:
                gm_cols = sorted(k for k in avail if str(k).startswith("GenModel_"))
                if gm_cols:
                    if wte > 0:
                        gm_arr = read_tree_branches_as_arrays(
                            tree, gm_cols, max_events=None, entry_mask=keep
                        )
                        mp_scale = np.ones(n, dtype="f8")
                        for gmc in gm_cols:
                            mask = gm_arr[gmc][:n].astype(bool)
                            mp_label = gmc[len("GenModel_"):]
                            mp_xsec = _find_xsec(mp_label, signal_cross_sections)
                            if mp_xsec is not None:
                                # each mass point to its own generated events (a multi-point file's
                                # weighted_total_events covers all points, so there is no fallback)
                                if not mask.any():
                                    continue   # flag present for the grid, no events in this file
                                if gmc not in wte_gm:
                                    raise ValueError(
                                        f"{Path(fpath).name}: no weighted_total_events_{gmc}; add the "
                                        "per-point counters with scripts/tools/add_genmodel_counts.py")
                                mp_wte = wte_gm[gmc]
                                if mp_wte > 0:   # 0 = no generated events, the flag selects nothing
                                    mp_scale[mask] = (lumi * mp_xsec * 1000.0) / mp_wte
                        w_arr = w_arr[:n] * mp_scale
                    else:
                        logging.warning(
                            "GenModel branches found in %s but no weighted_total_events — "
                            "skipping per-masspoint weighting", Path(fpath).name,
                        )
            elif (not sig_flag) and background_cross_sections:
                bkg_xsec = _find_xsec(sample, background_cross_sections)
                if bkg_xsec is not None and wte > 0:
                    bkg_scale = (lumi * bkg_xsec * 1000.0) / wte
                    w_arr = w_arr[:n] * bkg_scale
                else:
                    logging.warning(
                        "No xsec match or weighted_total_events for background file %s "
                        "(sample=%s) — using raw weight_branch only", Path(fpath).name, sample,
                    )

            w_arr = np.where(np.isfinite(w_arr[:n]), w_arr[:n], 0.0)
            weight_stats = {
                "negative_events": int(np.count_nonzero(w_arr < 0.0)),
                "sum_signed": float(np.sum(w_arr, dtype="f8")),
            }

            mass_arr = None
            if parametric_input:
                if sig_flag:
                    gm_cols_mass = sorted(k for k in avail if str(k).startswith("GenModel_"))
                    mass_arr = np.full((n, 2), np.nan, dtype="f8")
                    if gm_cols_mass:
                        gm_arr_mass = read_tree_branches_as_arrays(
                            tree, gm_cols_mass, max_events=None, entry_mask=keep
                        )
                        for gmc in gm_cols_mass:
                            label = gmc[len("GenModel_"):]
                            if (signal_mass_filter is not None
                                    and label.lower() not in signal_mass_filter):
                                # Held out of the training grid: leave the mass
                                # unset so the event is dropped below.
                                continue
                            parsed = _parse_masspoint_label(label)
                            if parsed is None:
                                continue
                            mask = gm_arr_mass[gmc][:n].astype(bool)
                            mass_arr[mask] = parsed
                    labeled = np.isfinite(mass_arr).all(axis=1)
                    n_unlabeled = int((~labeled).sum())
                    if signal_mass_filter is not None:
                        # Mass points held out of the grid are removed from the
                        # signal entirely: they must not leak in as background,
                        # and must not be handed a random mass.
                        if n_unlabeled:
                            n_kept = int(labeled.sum())
                            logging.warning(
                                "Excluded %d of %d signal events in %s "
                                "(mass points outside the training grid)",
                                n_unlabeled, n, Path(fpath).name,
                            )
                            if n_kept == 0:
                                return ("skip", fpath,
                                        "no signal events left after excluding mass points")
                            df = df.iloc[np.flatnonzero(labeled)].reset_index(drop=True)
                            w_arr = w_arr[labeled]
                            mass_arr = mass_arr[labeled]
                            n = n_kept
                            weight_stats = {
                                "negative_events": int(np.count_nonzero(w_arr < 0.0)),
                                "sum_signed": float(np.sum(w_arr, dtype="f8")),
                            }
                    elif n_unlabeled:
                        idx = _rng.integers(0, len(_mass_grid_arr), size=n_unlabeled)
                        mass_arr[~labeled] = _mass_grid_arr[idx]
                        logging.warning(
                            "%d/%d signal events in %s had no matching GenModel masspoint — "
                            "assigned a random grid mass instead", n_unlabeled, n, Path(fpath).name,
                        )
                else:
                    idx = _rng.integers(0, len(_mass_grid_arr), size=n)
                    mass_arr = _mass_grid_arr[idx]
    except Exception as _exc:
        return ("error", fpath, str(_exc)[:120])

    return (
        "ok", fpath, sample, df.iloc[:n], int(sig_flag), w_arr[:n],
        mass_arr, src, n, weight_stats,
    )


def _load_training_data_from_eventsel(
    input_files: list,
    region: str,
    signal_patterns,
    signal_prefix,
    label_csv,
    weight_branch: str,
    max_events_per_file,
    event_fraction: float = 0.5,
    signal_mass_filter: Optional[set] = None,
    signal_cross_sections: Optional[Dict[str, float]] = None,
    background_cross_sections: Optional[Dict[str, float]] = None,
    lumi: float = 1.0,
    features: Optional[List[str]] = None,
    parametric_input: bool = False,
    mass_grid: Optional[List[Tuple[float, float]]] = None,
    seed: int = 7,
) -> tuple:
    """In-memory conversion of flat Events ROOT files to labelled numpy arrays.

    Returns (X_df, y, signed_weight, feature_sources, mass, sample_ids),
    bypassing the intermediate ppbbchichi-trees.root. Each input ROOT file is
    a separate sample ID for train-only local cancellation fitting.

    When *signal_cross_sections* is given, signal files with GenModel_* masspoint
    branches get their per-event weight additionally scaled by
    (lumi * masspoint_xsec * 1000 / weighted_total_events), mirroring the
    per-masspoint scaling already used for signal stacked plots
    (plotting.py _create_region_from_events_plots).

    When *background_cross_sections* is given, background files get their
    per-event weight scaled by (lumi * file_xsec * 1000 / weighted_total_events),
    so different background processes contribute in proportion to their true
    physical yield rather than their raw MC event count.

    Without either, behavior is unchanged: every event keeps the plain
    weight_branch value.

    When *parametric_input* is true, an extra (N, 2) numpy array of (MH3, MH4)
    values is returned as the 5th tuple element: signal events get their true
    masspoint (parsed from the GenModel_* branch that is set for that event),
    background events get a masspoint drawn uniformly at random (with
    replacement, seeded by *seed*) from *mass_grid*. When false, the 5th
    element is None.
    """
    import pandas as pd
    import os
    import csv as _csv

    if not features:
        raise ValueError(
            "No features provided — configs/dnn.yaml must have a features: list."
        )
    feat_list = list(features)
    sig_patterns = tuple(signal_patterns) if signal_patterns else ()

    if parametric_input and not mass_grid:
        raise ValueError(
            "parametric_input is true but no mass_grid was provided — "
            "pass --xsection-signal-json so the (MH3, MH4) grid can be derived."
        )

    label_map: dict = {}
    if label_csv:
        with open(label_csv, "r", newline="") as fp:
            reader = _csv.DictReader(fp)
            for row in reader:
                label_map[str(row["path"]).strip()] = int(row["label"])

    X_parts, y_parts, w_parts, sample_parts = [], [], [], []
    mass_parts: list = []
    feature_sources: dict = {}
    skipped_files: list = []  # (filepath, reason)

    # Each input file is read and processed completely independently — parallelize
    # across CPU cores via multiprocessing (uproot read + feature-frame build is
    # CPU/IO-bound, so a thread pool would just serialize on the GIL for the
    # numpy/pandas-heavy parts). Override with DNN_LOAD_WORKERS.
    tasks = [
        (
            fpath, feat_list, sig_patterns, signal_prefix, label_map, weight_branch,
            max_events_per_file, signal_cross_sections, background_cross_sections,
            lumi, parametric_input, mass_grid, seed, idx, event_fraction,
            signal_mass_filter,
        )
        for idx, fpath in enumerate(input_files)
    ]
    num_workers = int(os.environ.get("DNN_LOAD_WORKERS", max(1, (os.cpu_count() or 1))))
    num_workers = max(1, min(num_workers, len(tasks)))

    if num_workers > 1 and len(tasks) > 1:
        import multiprocessing as mp

        logging.info(f"Loading {len(tasks)} input file(s) with {num_workers} worker processes")
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=num_workers) as pool:
            load_results = pool.map(_load_one_eventsel_file, tasks)
    else:
        load_results = [_load_one_eventsel_file(t) for t in tasks]

    for result in load_results:
        kind = result[0]
        if kind == "data":
            logging.info("Skipping data file for DNN training: %s", result[1])
            continue
        if kind == "skip":
            _, fpath, reason = result
            logging.warning("%s in %s — skipping", reason, fpath)
            skipped_files.append((fpath, reason))
            continue
        if kind == "error":
            _, fpath, reason = result
            if "not in label-csv" in reason:
                raise KeyError(reason)
            logging.warning("Failed to read %s — skipping (%s)", fpath, reason)
            skipped_files.append((fpath, reason))
            continue
        _, fpath, sample, df, sig_flag_int, w_arr, mass_arr, src, n, weight_stats = result
        X_parts.append(df)
        y_parts.append(np.full(n, sig_flag_int, dtype="i4"))
        w_parts.append(w_arr)
        sample_parts.append(np.full(n, str(fpath), dtype=object))
        if parametric_input:
            mass_parts.append(mass_arr)
        for feat in df.columns:
            if feat not in feature_sources:
                feature_sources[feat] = src.get(feat, "unknown")

        logging.info(
            "Loaded %s: n=%d signal=%d signed_negative=%d sum_signed=%.6g",
            sample,
            n,
            sig_flag_int,
            weight_stats["negative_events"],
            weight_stats["sum_signed"],
        )

    if not X_parts:
        logging.error("No training events loaded — check input files and signal/background flags.")
        if skipped_files:
            logging.error("Skipped files summary (%d total):", len(skipped_files))
            for fpath, reason in skipped_files:
                logging.error("  SKIPPED: %s", fpath)
                logging.error("    Reason: %s", reason)
        raise ValueError("No training events loaded — check input files and signal/background flags.")

    # Report skipped files
    if skipped_files:
        logging.warning("=" * 60)
        logging.warning("SKIPPED FILES SUMMARY (%d total):", len(skipped_files))
        for fpath, reason in skipped_files:
            logging.warning("  SKIP: %s", fpath)
            logging.warning("        %s", reason)
        logging.warning("=" * 60)

    import pandas as pd
    X = pd.concat(X_parts, axis=0, ignore_index=True)
    y = np.concatenate(y_parts)
    w = np.concatenate(w_parts)
    mass = np.concatenate(mass_parts, axis=0) if parametric_input else None
    sample_ids = np.concatenate(sample_parts)
    # Everything is merged into X now; release the per-file frames so the
    # whole background does not sit in host memory twice.
    del X_parts
    return X, y, w, feature_sources, mass, sample_ids


def train_dnn(args):
    """Train DNN from event-selection ROOT files (no intermediate file needed)."""
    import os
    import json

    trainer = DNNTrainer(args.config)

    raw_inputs = _get_input_files(args.input)
    input_files = []
    for p in raw_inputs:
        if os.path.isdir(p):
            input_files.extend(sorted(str(f) for f in Path(p).iterdir() if f.suffix == ".root"))
        else:
            input_files.append(p)
    logging.info("Training DNN from %d input file(s)", len(input_files))

    # Signal cross sections for GenModel per-masspoint event weighting (optional).
    signal_cross_sections: Dict[str, float] = {}
    xsec_signal_json = getattr(args, "xsection_signal_json", None)
    if xsec_signal_json:
        with open(xsec_signal_json) as f:
            _sig_raw = json.load(f)
        for _model, _entries in _sig_raw.items():
            if isinstance(_entries, dict):
                for _k, _v in _entries.items():
                    if _k.startswith("_") or not isinstance(_v, (int, float)):
                        continue
                    signal_cross_sections[_k] = float(_v)

    # Background cross sections for per-file lumi*xsec/wte event weighting (optional).
    background_cross_sections: Dict[str, float] = {}
    xsec_json = getattr(args, "xsection_json", None)
    if xsec_json:
        from .plotting import PlotManager
        with open(xsec_json) as f:
            _bkg_raw = json.load(f)
        background_cross_sections = PlotManager._normalize_cross_sections(_bkg_raw)

    # Lumi: training is year-independent by default (lumi=1.0) unless dnn.yaml's
    # training.use_lumi is true and --config-year is given.
    lumi = 1.0
    if trainer.training_config.get("use_lumi", False) and getattr(args, "config_year", None):
        _year_cfg = load_config(args.config_year)
        lumi = float(_year_cfg.get("lumi", _year_cfg.get("luminosity", 1.0)))

    # Parametric-DNN: derive the (MH3, MH4) mass grid from the signal xsec
    # masspoint labels, needed to sample background masses and to record the
    # grid in the checkpoint.
    parametric_input = bool(trainer.model_config.get("parametric_input", False))
    mass_grid = None
    signal_mass_filter = None
    if parametric_input:
        masspoint_patterns = tuple(getattr(args, "masspoint_pattern", None) or ())
        excluded = {
            s.strip().lower()
            for s in (getattr(args, "exclude_masspoints", None) or "").split(",")
            if s.strip()
        }
        grid_labels = [
            label for label in signal_cross_sections
            if (not masspoint_patterns
                or any(re.search(p, label, re.IGNORECASE) for p in masspoint_patterns))
            and label.lower() not in excluded
        ]
        if masspoint_patterns or excluded:
            missing = sorted(excluded - {l.lower() for l in signal_cross_sections})
            if missing:
                raise ValueError(
                    f"--exclude-masspoints: not in --xsection-signal-json: {missing}"
                )
            signal_mass_filter = {l.lower() for l in grid_labels}
            logging.info(
                "Parametric mass grid restricted to %d mass point(s)%s",
                len(grid_labels),
                f", holding out {sorted(x for x in excluded)}" if excluded else "",
            )
            for label in sorted(grid_labels):
                logging.info("  grid: %s", label)
            held_out = [l for l in sorted(signal_cross_sections) if l.lower() not in signal_mass_filter]
            if held_out:
                logging.info("Mass points outside the training grid "
                             "(dropped from the signal): %s", held_out)
        else:
            grid_labels = list(signal_cross_sections)
        mass_grid = sorted({
            parsed for label in grid_labels
            if (parsed := _parse_masspoint_label(label)) is not None
        })
        if not mass_grid:
            raise ValueError(
                "model.parametric_input is true in dnn.yaml but no (MH3, MH4) "
                "masspoints could be parsed — pass --xsection-signal-json "
                "(and check --masspoint-pattern / --exclude-masspoints)."
            )

    # Load feature matrix directly from flat Events trees — no ppbbchichi-trees.root written
    X, y, w, feature_sources, mass, sample_ids = _load_training_data_from_eventsel(
        input_files=input_files,
        region=getattr(args, "region", "preselection"),
        signal_patterns=(args.signal_pattern or None),
        signal_prefix=args.signal_prefix,
        label_csv=args.label_csv,
        weight_branch=getattr(args, "weight_branch", "full_event_weight"),
        max_events_per_file=args.max_events_per_sample,
        event_fraction=getattr(args, "event_fraction", 0.5),
        signal_mass_filter=signal_mass_filter,
        signal_cross_sections=signal_cross_sections or None,
        background_cross_sections=background_cross_sections or None,
        lumi=lumi,
        features=trainer.config.get("features") or None,
        parametric_input=parametric_input,
        mass_grid=mass_grid,
        seed=int(trainer.training_config.get("seed", 7)),
    )

    # Hand ownership of the large arrays to the trainer and drop this frame's
    # references: the trainer releases them after its train/val/test split, so
    # the full feature matrix is not kept alive for the whole training.
    _hold = [X, y, w, sample_ids, mass]
    del X, y, w, sample_ids, mass
    metrics = trainer.train_from_arrays(
        X=_hold.pop(0),
        y=_hold.pop(0),
        w=_hold.pop(0),
        sample_ids=_hold.pop(0),
        mass=_hold.pop(0),
        feature_sources=feature_sources,
        outdir=args.outdir,
        plot_dir=args.plot_dir,
    )

    logging.info(
        "DNN training complete — AUC(val)=%.4f  AUC(test)=%.4f",
        metrics.get("auc_val", float("nan")),
        metrics.get("auc_test", float("nan")),
    )


def apply_dnn(args):
    """Score events in event-selection ROOT files with a trained DNN model.

    Reads each flat Events ROOT file, applies the trained model, and writes
    a new branch (default: ml_score) back to the file — or to a new output
    ROOT file when --output-dir is given.

    For a parametric model, by default every event is scored once at a single
    benchmark masspoint (the checkpoint's mass_grid[0]). --dnn-mass-scan
    requests scoring at multiple grid points instead, writing one branch per
    point named "<score_branch>_mh3_<a>_mh4_<b>".
    """
    import pandas as pd
    from dnn.feature_engineering import build_feature_frame_from_tree
    from dnn.common import sanitize_feature_frame

    inference = DNNInference(args.model, config_path=args.config)
    features = inference.features
    score_branch = args.score_branch

    mass_scan = _resolve_mass_scan(getattr(args, "dnn_mass_scan", None), inference)

    input_files = _get_input_files(args.input)
    output_dir = Path(args.output_dir) if args.output_dir else None
    if output_dir:
        output_dir.mkdir(parents=True, exist_ok=True)

    for fpath in input_files:
        with uproot.open(fpath) as in_f:
            if "Events" not in in_f:
                logging.warning("No 'Events' tree in %s, skipping", fpath)
                continue
            tree = in_f["Events"]
            df, _, _ = build_feature_frame_from_tree(tree, features)
            df = sanitize_feature_frame(df)
            n = len(df)
            X = df.to_numpy(dtype="f8")

            if mass_scan is None:
                scores = inference.predict(X, None).ravel()
                score_branches = {score_branch: scores.astype("f4")}
            else:
                score_branches = {}
                for mh3, mh4 in mass_scan:
                    masses = np.tile(np.asarray([mh3, mh4], dtype="f8"), (n, 1))
                    scores = inference.predict(X, masses).ravel()
                    score_branches[_mass_branch_name(score_branch, mh3, mh4)] = scores.astype("f4")

            # Collect all existing branches (awkward keeps jagged branches jagged;
            # library="np" would turn them into object arrays a TTree cannot hold),
            # minus the n<branch> counters that mktree regenerates.
            ev = tree.arrays()
            counters = set()
            for f in ev.fields:
                cb = getattr(tree[f], "count_branch", None)  # TTree only; RNTuple has none
                if cb is not None:
                    counters.add(cb.name)
            arrays = {f: ev[f] for f in ev.fields if f not in counters}
            # Everything else in the file (total_events, weighted_total_events,
            # selected_events, cutflow, ...) — the normalisation inputs — is
            # copied over unchanged; rewriting only Events would drop it.
            others = {k.split(";")[0]: in_f[k] for k in in_f.keys(cycle=False) if k != "Events"}

        arrays.update(score_branches)

        if output_dir:
            out_path = output_dir / Path(fpath).name
        else:
            out_path = fpath  # overwrite in-place

        from .variables import write_events_tree
        with uproot.recreate(str(out_path)) as out_f:
            for k, obj in others.items():
                out_f[k] = obj
            write_events_tree(out_f, arrays)

        logging.info("Scored %s: n=%d → %s (branches: %s)", Path(fpath).name, n, out_path, list(score_branches))


def make_plots(args):
    """Create data/MC plots."""
    logging.info("Creating plots...")

    # Load results
    import pickle
    with open(args.input, 'rb') as f:
        results = pickle.load(f)

    # Load plotting config if provided
    plot_config = None
    if args.plot_config:
        plot_config = load_config(args.plot_config)
        logging.info(f"Loaded plotting configuration from {args.plot_config}")
    else:
        # Try to load default plotting config
        default_plot_config_path = Path(__file__).parent.parent / "configs" / "plotting.yaml"
        if default_plot_config_path.exists():
            plot_config = load_config(str(default_plot_config_path))
            logging.info(f"Loaded default plotting configuration from {default_plot_config_path}")

    # Determine luminosity: prefer --config arg, fall back to metadata stored in pkl
    luminosity = None
    if getattr(args, "config", None):
        year_cfg = load_config(args.config)
        luminosity = float(year_cfg.get("lumi", 1.0))
        logging.info(f"Luminosity from --config: {luminosity} fb-1")
    if luminosity is None:
        luminosity = float(results.get("metadata", {}).get("luminosity", 1.0))
        if luminosity != 1.0:
            logging.info(f"Luminosity from pkl metadata: {luminosity} fb-1")

    # Load cross sections if provided
    cross_sections = {}
    if getattr(args, "xsection_json", None):
        import json
        with open(args.xsection_json) as _f:
            cross_sections = json.load(_f)
        logging.info(f"Loaded {len(cross_sections)} cross sections from {args.xsection_json}")

    # Initialize plot manager with config
    plot_manager = PlotManager(config=plot_config)

    # Generate version string if not provided (format: YYYYMMDD_HHMM)
    if not args.version:
        version = _default_version()
    else:
        version = args.version

    # Create output directory
    import os
    os.makedirs(args.save_dir, exist_ok=True)

    # Create plots with all formats automatically (PNG, PDF, ROOT, TXT)
    plot_files = plot_manager.create_all_plots(
        results, args.save_dir, args.show_data, args.regions, version,
        formats=None, luminosity=luminosity, cross_sections=cross_sections,
    )

    logging.info(f"Plots saved to {args.save_dir}")
    logging.info("Plot creation completed!")


def make_single_plots(args):
    """Create plots from a single event-level analysis file."""
    logging.info("Creating single plots from event-level file...")

    # Load results (which are 'events' and 'objects' in this case)
    import pickle
    import numpy as np
    import awkward as ak
    with open(args.input, 'rb') as f:
        loaded_data = pickle.load(f)

    events_list = loaded_data.get('events')
    objects_dict_list = loaded_data.get('objects')

    if events_list is None or objects_dict_list is None:
        logging.error(f"Input file {args.input} does not contain 'events' or 'objects' keys required for single plotting.")
        sys.exit(1)

    # Convert lists back to awkward arrays as HistogramManager expects them
    events = ak.Array(events_list)
    objects = {}
    for k, v in objects_dict_list.items():
        if v is not None: # Ensure the list is not None before converting
            objects[k] = ak.Array(v)
        else:
            objects[k] = ak.Array([]) # Or an empty awkward array if None

    # Initialize HistogramManager and define histograms
    # A minimal config might be needed for HistogramManager if it relies on it.
    # For now, let's assume it can be initialized without extensive config,
    # or that default parameters are sufficient.
    from .histograms import HistogramManager
    histogram_manager = HistogramManager()

    # Define histograms
    defined_histograms = histogram_manager.define_histograms()

    # Create dummy weights for filling histograms
    # Event-level files from selection might not contain weights
    dummy_weights = np.ones(len(events))

    # Fill histograms with the loaded events and objects
    # Note: DarkBottomLineProcessor.process usually handles this with full corrections/weights
    # Here, we do a minimal filling for plotting purposes.
    filled_histograms = histogram_manager.fill_histograms(
        events, objects, dummy_weights
    )

    # Construct a results dictionary that the PlotManager expects
    # For event-level plots, we create a pseudo-results dict with only the 'histograms'
    pseudo_results = {"histograms": filled_histograms}

    # Load plotting config if provided
    plot_config = None
    if args.plot_config:
        plot_config = load_config(args.plot_config)
        logging.info(f"Loaded plotting configuration from {args.plot_config}")
    else:
        # Try to load default plotting config
        default_plot_config_path = Path(__file__).parent.parent / "configs" / "plotting.yaml"
        if default_plot_config_path.exists():
            plot_config = load_config(str(default_plot_config_path))
            logging.info(f"Loaded default plotting configuration from {default_plot_config_path}")

    # Initialize plot manager with config
    plot_manager = PlotManager(config=plot_config)

    # Generate version string if not provided (format: YYYYMMDD_HHMM)
    if not args.version:
        version = _default_version()
    else:
        version = args.version

    # Create output directory
    import os
    os.makedirs(args.save_dir, exist_ok=True)

    # Call the new event-level plotting function
    plot_files = plot_manager.create_event_level_variable_plots(
        pseudo_results, args.save_dir, args.show_data, version
    )

    logging.info(f"Single plots saved to {args.save_dir}")
    logging.info("Single plot creation completed!")


def make_stacked_plots(args):
    """Create stacked Data/MC plots with ratio and uncertainty band."""
    logging.info("Creating stacked plots...")

    # Load plotting config if provided
    plot_config = None
    if args.plot_config:
        plot_config = load_config(args.plot_config)
        logging.info(f"Loaded plotting configuration from {args.plot_config}")
    else:
        # Try to load default plotting config
        default_plot_config_path = Path(__file__).parent.parent / "configs" / "plotting.yaml"
        if default_plot_config_path.exists():
            plot_config = load_config(str(default_plot_config_path))
            logging.info(f"Loaded default plotting configuration from {default_plot_config_path}")

    plot_manager = PlotManager(config=plot_config)

    # Generate version string if not provided (format: YYYYMMDD_HHMM)
    if not args.version:
        version = _default_version()
    else:
        version = args.version

    # Parse inputs
    data_file = args.data
    bkg_files = args.backgrounds or []
    signal_file = args.signal
    output = args.output
    variable = args.variable
    region = args.region
    xlabel = args.xlabel
    title_tag = args.title

    # Run with multi-format saving
    out = plot_manager.create_stacked_plot_from_files(
        data_file=data_file,
        background_files=bkg_files,
        signal_file=signal_file,
        output_path=output,
        variable=variable,
        region=region,
        xlabel=xlabel,
        title_tag=title_tag,
        version=version,
        formats=None  # All formats generated automatically
    )

    logging.info(f"Stacked plot saved to {out}")


def make_event_plots(args):
    """Create stacked event-selection or region plots (ROOT→PKL→plot)."""
    import json

    config = load_config(args.config)
    luminosity = float(config.get("lumi", config.get("luminosity", 1.0)))
    year = str(config.get("year", ""))

    plot_config = None
    if args.plot_config:
        plot_config = load_config(args.plot_config)
    else:
        default_cfg = Path(__file__).parent.parent / "configs" / "plotting.yaml"
        if default_cfg.exists():
            plot_config = load_config(str(default_cfg))

    # Data-driven QCD from `estimate-qcd`: the QCD entry of the region stacks / ROOT files comes from it
    if getattr(args, "qcd_dir", None):
        plot_config = dict(plot_config or {})
        plot_config["qcd_estimate_dir"] = args.qcd_dir
        logging.info("Using the data-driven QCD estimate from %s", args.qcd_dir)
        if getattr(args, "qcd_regions", None):
            plot_config["qcd_estimate_regions"] = [r.strip() for r in args.qcd_regions.split(",") if r.strip()]
            logging.info("Data-driven QCD only in %s; the other regions keep the QCD MC",
                         plot_config["qcd_estimate_regions"])

    plot_manager = PlotManager(config=plot_config)
    # Recoil threshold (year config event_selection.recoil_min): re-applied to shifted
    # recoil in the JES/JER systematic-variation histograms.
    plot_manager.recoil_min = float(config.get("event_selection", {}).get("recoil_min", 0.0) or 0.0)

    # Process groups: CLI JSON overrides plotting.yaml process_groups entirely
    if args.process_groups:
        with open(args.process_groups) as f:
            raw_groups = json.load(f)
        # Re-parse through PlotManager logic by injecting into a fresh config
        from .plotting import PlotManager as _PM
        _tmp = _PM(config={"process_groups": raw_groups})
        process_groups = _tmp.process_groups
        signal_groups  = _tmp.signal_groups
        data_groups    = _tmp.data_groups
    else:
        process_groups = plot_manager.process_groups
        signal_groups  = plot_manager.signal_groups
        data_groups    = plot_manager.data_groups

    if not process_groups:
        raise SystemExit(
            "No background process_groups defined. "
            "Add process_groups to plotting.yaml or pass --process-groups JSON."
        )

    cross_sections: dict = {}
    if args.xsection_json:
        with open(args.xsection_json) as f:
            _raw = json.load(f)
        # Flatten nested format {category: [{full_dataset, xsection, year}]}
        # into {full_dataset_stem: xsec_pb} for direct stem lookup.
        # Also keep flat {stem: xsec} format if already flat.
        year_str = str(config.get("year", ""))
        for _cat, _entries in _raw.items():
            if isinstance(_entries, list):
                for _e in _entries:
                    if not isinstance(_e, dict):
                        continue
                    _ds = _e.get("full_dataset") or _e.get("dataset")
                    _xsec = _e.get("xsection")
                    _yr = str(_e.get("year", ""))
                    if _ds is None or _xsec is None:
                        continue
                    # full_dataset may be a single name or a list of per-era
                    # dataset-name variants — register each variant as a key.
                    _names = _ds if isinstance(_ds, (list, tuple)) else [_ds]
                    for _name in _names:
                        if not _name:
                            continue
                        # prefer matching year; always overwrite so last match wins
                        if not year_str or _yr == year_str or _name not in cross_sections:
                            cross_sections[_name] = float(_xsec)
            elif isinstance(_entries, (int, float)):
                # already flat: {stem: xsec}
                cross_sections[_cat] = float(_entries)

    # Signal cross sections: {model: {masspoint: xsec}} — flatten all models into cross_sections
    if getattr(args, "xsection_signal_json", None):
        with open(args.xsection_signal_json) as f:
            _sig_raw = json.load(f)
        for _model, _entries in _sig_raw.items():
            if isinstance(_entries, dict):
                for _k, _v in _entries.items():
                    if _k.startswith("_"):
                        continue  # skip _comment etc.
                    if isinstance(_v, (int, float)):
                        cross_sections[_k] = float(_v)
            elif isinstance(_entries, (int, float)):
                cross_sections[_model] = float(_entries)
        logging.info("Loaded signal cross sections from %s (%d masspoints)",
                     args.xsection_signal_json,
                     sum(1 for k in cross_sections if k.startswith("MH")))

    version = args.version
    if not version:
        version = _default_version()

    out_files = plot_manager.create_stacked_plots(
        mode=args.mode,
        input_folder=args.input_folder,
        process_groups=process_groups,
        signal_groups=signal_groups,
        data_groups=data_groups,
        output_dir=args.output_dir,
        luminosity=luminosity,
        year=year,
        version=version,
        cross_sections=cross_sections if cross_sections else None,
        variables=args.variables or None,
        regions=args.regions or None,
        save_root=args.save_root,
        regions_config=getattr(args, "regions_config", None),
        weight_systematic=getattr(args, "weight_systematic", None),
        show_data=getattr(args, "show_data", False),
        signal_scale=float(getattr(args, "signal_scale", 1.0) or 1.0),
        make_syst_plots=getattr(args, "make_syst_plots", False),
        apply_dnn=getattr(args, "apply_dnn", False),
        dnn_model=getattr(args, "dnn_model", None),
        dnn_config=getattr(args, "dnn_config", None),
        dnn_mass_scan=getattr(args, "dnn_mass_scan", None),
        root_input_folder=getattr(args, "root_input_folder", None),
    )
    logging.info(f"analyze-regions: {len(out_files)} plot(s) written to {args.output_dir}")


def estimate_qcd(args):
    """Data-driven QCD estimate (DeltaPhi extrapolation) from EVENTSELECTION.root files.

    Writes qcd_<cat>_<region>_<variable>.root under --output and, with --region-root-dir, injects the
    estimate as the "QCD" histogram (and into TotalBkg) of the matching hist_*.root region files.
    """
    import json
    from darkbottomline import qcd_estimation as qe
    from darkbottomline.plotting import PlotManager

    year_cfg = load_config(args.config)
    luminosity = float(year_cfg.get("lumi", year_cfg.get("luminosity", 1.0)))
    qcd_cfg = load_config(args.qcd_config)["qcd"]
    if not qcd_cfg.get("enabled", True):
        logging.info("estimate-qcd: qcd.enabled is false, nothing to do")
        return
    plot_config = load_config(args.plot_config) if args.plot_config else load_config(
        str(Path(__file__).parent.parent / "configs" / "plotting.yaml"))
    regions_cfg = load_config(args.regions_config)["regions"]

    with open(args.xsection_json) as f:
        cross_sections = PlotManager._normalize_cross_sections(json.load(f))

    plot_manager = PlotManager(config=plot_config)
    regions = [r.strip() for r in args.regions.split(",")] if args.regions else None
    cache = Path(args.output) / "qcd_2d.npz"
    if args.refit and cache.exists():
        logging.info("estimate-qcd: refitting from cached 2D histograms %s", cache)
        results = qe.estimate_from_saved_2d(str(cache), qcd_cfg, regions)
        qe.save_2d(results, str(cache))   # rewrite the cache without the (blinded) data above the DeltaPhi cut
    else:
        results = qe.run_estimation(args.input, plot_manager, regions_cfg, qcd_cfg, cross_sections,
                                    luminosity, regions)
        Path(args.output).mkdir(parents=True, exist_ok=True)
        qe.save_2d(results, str(cache))
    if args.fit_plots:
        fit_files = qe.plot_fits(results, args.fit_plots, qcd_cfg, lumi=luminosity)
        logging.info("estimate-qcd: %d fit plot(s) written to %s", len(fit_files), args.fit_plots)
    paths = qe.write_qcd_histograms(results, args.output, qcd_cfg.get("output_key", "QCD"))
    logging.info("estimate-qcd: wrote %d file(s) to %s", len(paths), args.output)
    if args.region_root_dir:
        for region, res in results.items():
            qe.inject_into_region_file(args.region_root_dir, region, res["variable"], res["values"],
                                       res["edges"], res["variances"], qcd_cfg.get("output_key", "QCD"))


def _region_blind(combine_config: Dict[str, Any], region_role: str,
                   override: Optional[bool]) -> bool:
    """Resolve a region's blind flag: CLI --blind/--unblind override, else
    combine.yaml's per-region-role blind map (SR/CR)."""
    if override is not None:
        return override
    role = "SR" if region_role == "SR" else "CR"
    return combine_config["blind"][role]


def _resolve_region_root_dir(combine_config: Dict[str, Any], year: str,
                              cli_input: Optional[str]) -> str:
    """Resolve the histo-production input directory for one era: CLI --input
    override, else combine.yaml's input.region_root_dir_template."""
    if cli_input:
        return cli_input
    template = combine_config["input"]["region_root_dir_template"]
    return template.format(year=year, version=combine_config["input"].get("version") or "{version}")


def make_datacard(args):
    """Generate a Combine datacard for one (category, region, mass-point) bin."""
    combine_config = load_config(args.combine_config)
    year = args.year or str(combine_config["eras"][0]["year"])

    region_root_dir_raw = _resolve_region_root_dir(combine_config, year, args.input)
    version = combine_config["input"].get("version")
    if "{version}" in region_root_dir_raw:
        resolved = resolve_version_dir(region_root_dir_raw, version)
        region_root_dir = str(resolved)
    else:
        region_root_dir = region_root_dir_raw

    categories = [args.category] if args.category else combine_config["categories"]
    fit_variable_map = combine_config["fit_variable"]

    writer = CombineDatacardWriter(combine_config)

    signal_grid = load_signal_grid(
        combine_config["signal_grid"]["xsection_json"],
        combine_config["signal_grid"]["model_key"],
        getattr(args, "mass_points", None) or combine_config["signal_grid"].get("points"),
    )
    mass_points = [args.mass_point] if args.mass_point else list(signal_grid.keys())

    for category in categories:
        variable = fit_variable_map[category]
        region_roles = [args.region] if args.region else (
            [combine_config["regions"][category]["signal_region"]]
            + combine_config["regions"][category]["control_regions"]
        )

        emu_written_dirs = set()  # merged region_dirs already written this category
        for region_role in region_roles:
            blind = _region_blind(combine_config, region_role, args.blind)
            is_sr = region_role == combine_config["regions"][category]["signal_region"]

            # When combine_emu is on, an e/mu-paired CR (e.g. CR_Wmunu) must
            # read merge_emu's merged histogram directory ("Wlnu") instead of
            # its own per-channel one ("Wmunu") — otherwise the datacard is
            # built from a histogram file merge_emu never actually populates
            # under that name, or from stale per-channel data that combine_emu
            # was supposed to replace. SR is never part of an emu pair.
            region_dir_override = None
            if not is_sr and combine_config.get("combine_emu", True):
                region_dir_override = merged_region_dir_for_role(category, region_role)

            # Both halves of a merged pair (e.g. CR_Wmunu, CR_Wenu) resolve to
            # the same region_dir_override ("Wlnu") and would otherwise write
            # two identical datacards under two different region_role names —
            # write it once (under the merged name itself, e.g. "Wlnu", not
            # either half's per-channel role) and skip the second half.
            if region_dir_override is not None:
                if region_dir_override in emu_written_dirs:
                    continue
                emu_written_dirs.add(region_dir_override)

            filename_region = region_dir_override  # None for SR / unmerged CRs
            # For unmerged CRs (combine_emu off, or a role with no e/mu pair),
            # the output dir must be the stripped region_dir ("Wmunu"), not
            # the raw role ("CR_Wmunu") — must match _resolve_control_region_dirs'
            # combine_emu:false branch exactly, or merge_region globs for a
            # directory this step never wrote (reproduced: real "Missing CR
            # datacard directory 'Wmunu'" failure when these two disagreed).
            out_region_label = region_dir_override or region_dir_from_role(region_role)

            points_to_run = mass_points if is_sr else [None]
            for mass_point in points_to_run:
                out_dir = Path(args.output) / category / (mass_point or out_region_label) \
                    if is_sr else Path(args.output) / category / out_region_label
                datacard_file = writer.write_datacard(
                    region_root_dir, str(out_dir), category, region_role, variable,
                    mass_point=mass_point, blind=blind, year=year,
                    region_dir_override=region_dir_override,
                    filename_region=filename_region,
                )
                writer.write_shapes(region_root_dir, str(out_dir), category, region_role,
                                     variable, mass_point=mass_point, year=year, blind=blind,
                                     region_dir_override=region_dir_override,
                                     filename_region=filename_region)
                logging.info(f"Datacard written: {datacard_file}")

    logging.info("Datacard generation completed!")


def run_combine(args):
    """Run a Combine fit mode (AsymptoticLimits/FitDiagnostics/GoodnessOfFit/Impacts)."""
    combine_config = load_config(args.combine_config)

    if args.gof_algo:
        combine_config["fit"]["options"]["goodness_of_fit"]["algorithm"] = args.gof_algo
    if args.toys:
        combine_config["fit"]["options"]["goodness_of_fit"]["toys"] = args.toys

    runner = CombineRunner(combine_config)
    output_dir = args.output or str(Path(args.datacard).parent)
    blind = args.blind if args.blind is not None else combine_config["blind"]["SR"]

    if args.mode == "GoodnessOfFit":
        sr_datacard = args.sr_datacard or (
            args.datacard if args.datacard.endswith(".txt") else None)
        if sr_datacard is None:
            raise ValueError(
                "GoodnessOfFit needs a .txt datacard to derive SR bin names for "
                "channel-masking — pass --sr-datacard when --datacard is a workspace (.root)."
            )
        results_file = runner.run_goodness_of_fit(args.datacard, output_dir, sr_datacard, blind=blind)
    else:
        mode_dispatch = {
            "AsymptoticLimits": runner.run_asymptotic_limits,
            "FitDiagnostics": runner.run_fit_diagnostics,
            "Impacts": runner.run_impacts,
        }
        results_file = mode_dispatch[args.mode](args.datacard, output_dir, blind=blind)
    logging.info(f"Combine {args.mode} completed: {results_file}")


def collect_gof(args):
    """Merge GoodnessOfFit's Observed + Toys outputs into one gof.json via
    combineTool.py -M CollectGoodnessOfFit (Run2's makeGOF_allAlgos.sh) —
    standalone entrypoint for users who already have both .root files and
    just want the collected json make-gof consumes."""
    combine_config = load_config(args.combine_config)
    runner = CombineRunner(combine_config)
    output_json = runner.run_collect_goodness_of_fit(args.input, args.output,
                                                       mass_point=args.mass_point or "")
    logging.info(f"GoodnessOfFit collected: {output_json}")


def make_impact(args):
    """Create impact plots from combineTool.py -M Impacts JSON output, via
    the official plotImpacts.py (matches Run2's real impacts.sh tooling)."""
    combine_config = load_config(args.combine_config)
    runner = CombineRunner(combine_config)
    category = args.category or combine_config["merge"].get("merged_category_label", "C")
    plot_file = runner.run_plot_impacts(args.input, args.output,
                                         mass_point=args.mass_point or "",
                                         category=category,
                                         blind=args.blind if args.blind is not None else True)
    logging.info(f"Impact plot creation completed: {plot_file}")


def make_prefit_postfit(args):
    """Pre-fit / post-fit summary plots of one FitDiagnostics file (the same plots as run-all's prefit-postfit stage)."""
    config = load_config(args.combine_config)
    runner = CombineRunner(config)
    stem = Path(args.input).stem.replace("fitDiagnostics_", "")
    made = runner.plot_prefit_postfit_file(args.input, args.fit_dir, args.output, args.tag or stem,
                                           year=args.year or str(config["eras"][0]["year"]),
                                           mass_point=args.mass_point or "", unblind_sr=args.unblind_sr)
    for path in made:
        logging.info(f"wrote {path}")


def make_pulls(args):
    """Create pull plots for one of Run2's 4 pulls modes
    (CRonly/asimov_t0/sb_t0/sb_t1) from a workspace, via
    diffNuisances.py + PlotPulls.C (matches Run2's real pulls_oneRP.sh
    tooling) — NOT a single plot read directly from fitDiagnostics.root."""
    combine_config = load_config(args.combine_config)
    runner = CombineRunner(combine_config)
    year = args.year or str(combine_config["eras"][0]["year"])
    category = args.category or combine_config["merge"].get("merged_category_label", "C")
    plot_file = runner.run_pulls(args.input, args.output, args.sr_datacard,
                                  mode=args.mode, year=year,
                                  mass_point=args.mass_point or "",
                                  category=category)
    logging.info(f"Pull plot creation completed: {plot_file}")


def make_gof(args):
    """Create goodness-of-fit plots from a collected gof.json (see
    CombineRunner.run_collect_goodness_of_fit) — matplotlib plot matching
    Run2's reference style (filled toys histogram, red observed line, legend)."""
    combine_config = load_config(args.combine_config)
    runner = CombineRunner(combine_config)
    algo = args.gof_algo or combine_config["fit"]["options"]["goodness_of_fit"].get(
        "algorithm", "saturated")
    plot_file = runner.run_plot_gof(args.input, args.output, algo=algo,
                                     title_right=args.title_right or "",
                                     mass_point=args.mass_point or "")
    logging.info(f"GOF plot creation completed: {plot_file}")


def _expand_syst_suffixes(combine_config: Dict[str, Any], suffixes: List[str]) -> List[str]:
    """Expand "{year}" in shape-systematic suffixes (e.g. JECAbsolute_{year}) to the suffix of every configured era, so the
    channel-merge and PDF-normalisation steps carry each year's own variant files through."""
    years = [str(e["year"]) for e in combine_config.get("eras", [])]
    out: List[str] = []
    for sfx in suffixes:
        for cand in ([sfx.replace("{year}", y) for y in years] if "{year}" in sfx else [sfx]):
            if cand not in out:
                out.append(cand)
    return out


def merge_emu(args):
    """Merge muon-channel and electron-channel CR histograms (Agent 2:
    channel-merge). No-op passthrough if combine.yaml's combine_emu: false."""
    combine_config = load_config(args.combine_config)
    categories = [args.category] if args.category else combine_config["categories"]
    fit_variable_map = combine_config["fit_variable"]
    syst_suffixes = [
        syst["syst_suffix"] for syst in combine_config["datacard"]["systematics"].values()
        if syst.get("type") == "shape" and "syst_suffix" in syst
    ]
    syst_suffixes = _expand_syst_suffixes(combine_config, syst_suffixes)

    for category in categories:
        variable = fit_variable_map[category]
        if not combine_config.get("combine_emu", True):
            for region_role in (
                [combine_config["regions"][category]["signal_region"]]
                + combine_config["regions"][category]["control_regions"]
            ):
                region_dir = region_dir_from_role(region_role)
                passthrough_region_histogram(args.input, args.output, category,
                                              region_dir, variable,
                                              syst_suffixes=syst_suffixes)
            continue

        signal_region = combine_config["regions"][category]["signal_region"]
        passthrough_region_histogram(args.input, args.output, category,
                                      region_dir_from_role(signal_region), variable,
                                      syst_suffixes=syst_suffixes)

        merged_roles = set()
        control_regions = combine_config["regions"][category]["control_regions"]
        for mu_role, e_role, merged_dir in EMU_PAIRS.get(category, []):
            if mu_role not in control_regions and e_role not in control_regions:
                continue            # pair not used by this config (e.g. the optional b-tagged Z CRs)
            merge_emu_histograms(args.input, args.output, category, variable,
                                  mu_role, e_role, merged_dir,
                                  syst_suffixes=syst_suffixes)
            merged_roles.add(mu_role)
            merged_roles.add(e_role)

        for region_role in control_regions:
            if region_role not in merged_roles:
                passthrough_region_histogram(args.input, args.output, category,
                                              region_dir_from_role(region_role), variable,
                                              syst_suffixes=syst_suffixes)

    logging.info("Channel merge completed!")


def normalize_pdf(args):
    """Rescale PDF weight Up/Down shape variants to preserve central integral
    (Agent 2: pdf-normalize). No-op passthrough if combine.yaml's pdf_normalize: false."""
    combine_config = load_config(args.combine_config)
    categories = [args.category] if args.category else combine_config["categories"]
    fit_variable_map = combine_config["fit_variable"]
    shape_systs = {
        name: syst for name, syst in combine_config["datacard"]["systematics"].items()
        if syst.get("type") == "shape" and "syst_suffix" in syst
    }
    syst_suffixes = [syst["syst_suffix"] for syst in shape_systs.values()]
    syst_suffixes = _expand_syst_suffixes(combine_config, syst_suffixes)
    # Matched by suffix, not by the yaml key (the key is "pdf_envelope"; looking up "pdf" found
    # nothing, so the pdf variants were never rescaled to preserve the central integral).
    # Shape-only systematics (Up/Down rescaled to the nominal integral): the PDF envelope and the QCD
    # scale variation are meant as pure shape effects; every other weight systematic keeps its
    # rate effect as well. Configurable: combine.yaml `shape_only_suffixes`.
    pdf_syst_suffix = [s for s in combine_config.get("shape_only_suffixes", ["weight_pdf", "weight_scale"])
                       if s in syst_suffixes]

    for category in categories:
        variable = fit_variable_map[category]
        signal_region_dir = region_dir_from_role(combine_config["regions"][category]["signal_region"])
        region_dirs = [signal_region_dir] + _resolve_control_region_dirs(combine_config, category)
        for region_dir in region_dirs:
            if combine_config.get("pdf_normalize", True):
                normalize_pdf_histograms(args.input, args.output, category, region_dir, variable,
                                          syst_suffixes=syst_suffixes, pdf_syst_suffix=pdf_syst_suffix)
            else:
                passthrough_region_histogram(args.input, args.output, category, region_dir, variable,
                                              syst_suffixes=syst_suffixes)

    logging.info("PDF normalization completed!")


def _resolve_control_region_dirs(combine_config: Dict[str, Any], category: str) -> List[str]:
    """Resolve the CR output-dir names make-datacard actually wrote for this
    category — Wlnu/Zll (deduplicated per merged pair) when combine_emu: true,
    or the raw per-channel CR_* roles when it's off. Must match make_datacard's
    own region_dir_override/emu_written_dirs logic exactly, or merge_region
    globs for a directory that was never written."""
    control_regions = combine_config["regions"][category]["control_regions"]
    if not combine_config.get("combine_emu", True):
        return [region_dir_from_role(r) for r in control_regions]

    dirs: List[str] = []
    seen_merged = set()
    for region_role in control_regions:
        merged_dir = merged_region_dir_for_role(category, region_role)
        if merged_dir is not None:
            if merged_dir not in seen_merged:
                dirs.append(merged_dir)
                seen_merged.add(merged_dir)
        else:
            dirs.append(region_role)
    return dirs


def merge_region(args):
    """Merge one category's SR (per mass point) + its CR datacards into one
    region-combined card via combineCards.py — required so CR rateParams
    actually constrain the fit and so GoF/pulls channel-masking (mask_SR_1b)
    has CR bins to mask against."""
    combine_config = load_config(args.combine_config)
    writer = CombineDatacardWriter(combine_config)
    categories = [args.category] if args.category else combine_config["categories"]

    signal_grid = load_signal_grid(
        combine_config["signal_grid"]["xsection_json"],
        combine_config["signal_grid"]["model_key"],
        getattr(args, "mass_points", None) or combine_config["signal_grid"].get("points"),
    )
    mass_points = [args.mass_point] if args.mass_point else list(signal_grid.keys())

    for category in categories:
        control_region_dirs = _resolve_control_region_dirs(combine_config, category)
        for mass_point in mass_points:
            merged = writer.merge_region(args.input, args.output, category, mass_point,
                                          control_region_dirs)
            logging.info(f"Region-merged datacard: {merged}")

    logging.info("Region merge completed!")


def merge_categories(args):
    """Merge a mass point's per-category datacards (1b + 2b) via combineCards.py."""
    combine_config = load_config(args.combine_config)
    writer = CombineDatacardWriter(combine_config)

    signal_grid = load_signal_grid(
        combine_config["signal_grid"]["xsection_json"],
        combine_config["signal_grid"]["model_key"],
        getattr(args, "mass_points", None) or combine_config["signal_grid"].get("points"),
    )
    mass_points = [args.mass_point] if args.mass_point else list(signal_grid.keys())

    for mass_point in mass_points:
        merged = writer.merge_categories(args.input, args.output, mass_point)
        logging.info(f"Category-merged datacard: {merged}")

    logging.info("Category merge completed!")


def merge_eras(args):
    """Merge active eras' category-merged datacards into one full-Run3 card
    via combineCards.py."""
    combine_config = load_config(args.combine_config)
    writer = CombineDatacardWriter(combine_config)

    active_years = [str(era["year"]) for era in resolve_active_eras(combine_config)]
    if not active_years:
        raise ValueError("No active eras found in combine.yaml's eras list")

    signal_grid = load_signal_grid(
        combine_config["signal_grid"]["xsection_json"],
        combine_config["signal_grid"]["model_key"],
        getattr(args, "mass_points", None) or combine_config["signal_grid"].get("points"),
    )
    mass_points = [args.mass_point] if args.mass_point else list(signal_grid.keys())

    for mass_point in mass_points:
        merged = writer.merge_eras(args.input, args.output, mass_point, active_years)
        logging.info(f"Era-merged datacard: {merged}")

    logging.info("Era merge completed!")


def run_all(args):
    """Orchestrate the full Combine pipeline for one era or the full active-era
    set, reading combine.yaml exactly once and propagating its values
    (blind, combine_emu, pdf_normalize, signal_grid, ...) into every stage."""
    combine_config = load_config(args.combine_config)
    stages = set(args.stages) if args.stages and "all" not in args.stages else {
        "merge-emu", "normalize-pdf", "datacard", "merge-region", "merge-categories",
        "merge-eras", "gof", "impacts", "pulls", "prefit-postfit", "limit",
    }

    if args.era == "full":
        if args.input:
            raise ValueError("--input override is only valid for a single-era run "
                              "(--era <year>), not --era full — each active era needs "
                              "its own histo-production directory.")
        era_list = resolve_active_eras(combine_config)
        if not era_list:
            raise ValueError("No active eras found in combine.yaml's eras list")
    else:
        era_list = [resolve_era(combine_config, args.era)]

    base_dir = Path(combine_config["output"]["base_dir"])
    signal_grid = load_signal_grid(
        combine_config["signal_grid"]["xsection_json"],
        combine_config["signal_grid"]["model_key"],
        args.mass_points or combine_config["signal_grid"].get("points"),
    )
    mass_points = list(signal_grid.keys())
    # Every sub-handler below (make_datacard, merge_region, merge_categories,
    # merge_eras) independently re-reads combine_config["signal_grid"]["points"]
    # via a fresh load_config(args.combine_config) call as its own mass-point
    # restriction — mutating the in-memory combine_config dict here has no
    # effect on them. Without an explicit mass_points passthrough, run-all's
    # --mass-points was silently ignored by all of them (confirmed: a run
    # restricted to 2 mass points still ran merge-categories across the full
    # 29-point grid) — each accepts a new mass_points= Namespace field below.

    for era in era_list:
        year = str(era["year"])
        region_root_dir_raw = _resolve_region_root_dir(combine_config, year, args.input)
        if "{version}" in region_root_dir_raw:
            resolved = resolve_version_dir(
                region_root_dir_raw,
                combine_config["input"].get("version"),
            )
            region_root_dir = str(resolved)
        else:
            region_root_dir = region_root_dir_raw

        stage1_dir = str(base_dir / "merged_regions" / year)
        stage2_dir = str(base_dir / "normalized" / year)

        current_input = region_root_dir
        if "merge-emu" in stages:
            merge_emu_args = argparse.Namespace(
                combine_config=args.combine_config, input=current_input,
                output=stage1_dir, category=None,
            )
            merge_emu(merge_emu_args)
            current_input = stage1_dir

        if "normalize-pdf" in stages:
            normalize_pdf_args = argparse.Namespace(
                combine_config=args.combine_config, input=current_input,
                output=stage2_dir, category=None,
            )
            normalize_pdf(normalize_pdf_args)
            current_input = stage2_dir

        era_out_dir = str(base_dir / year)
        if "datacard" in stages:
            datacard_args = argparse.Namespace(
                combine_config=args.combine_config, input=current_input,
                output=era_out_dir, category=None, region=None, year=year,
                mass_point=None, mass_points=mass_points, blind=None,
            )
            make_datacard(datacard_args)

        # SR + CR bins must live in one combined-region card BEFORE
        # category-merge (1b+2b), matching Run2's real datacard structure —
        # otherwise CR rateParams never constrain the fit and GoF/pulls
        # channel-masking has no CR bins to mask against. merge-categories
        # below reads region_merged_dir, not era_out_dir directly, so this
        # stage is not optional/skippable independent of merge-categories —
        # if "merge-categories" runs, it needs this stage's output to exist.
        region_merged_dir = str(base_dir / year / "region_merged")
        if "merge-region" in stages:
            for category in combine_config["categories"]:
                control_region_dirs = _resolve_control_region_dirs(combine_config, category)
                merge_region_args = argparse.Namespace(
                    combine_config=args.combine_config, input=era_out_dir,
                    output=region_merged_dir, category=category, mass_point=None,
                    mass_points=mass_points,
                )
                merge_region(merge_region_args)

        category_merged_dir = str(base_dir / year / "C")
        if "merge-categories" in stages:
            merge_cat_args = argparse.Namespace(
                combine_config=args.combine_config, input=region_merged_dir,
                output=category_merged_dir, mass_point=None, mass_points=mass_points,
            )
            merge_categories(merge_cat_args)

    current_card_dir = str(base_dir / str(era_list[-1]["year"]) / "C") if len(era_list) == 1 \
        else str(base_dir / "run3" / "C")
    # "run3" isn't a real combine.yaml era — _resolve_lumi_text returns "" for
    # it gracefully (no lumi label on multi-era pulls plots) rather than
    # crashing; single-era runs get the real year's lumi from year_config.
    era_label = "run3" if args.era == "full" else str(era_list[0]["year"])

    if len(era_list) > 1 and "merge-eras" in stages:
        merge_eras_args = argparse.Namespace(
            combine_config=args.combine_config, input=str(base_dir),
            output=str(base_dir / "run3" / "C"), mass_point=None,
            mass_points=mass_points,
        )
        merge_eras(merge_eras_args)

    if any(s in stages for s in ("gof", "impacts", "pulls", "prefit-postfit", "limit")):
        writer = CombineDatacardWriter(combine_config)
        failed_limit_points: List[str] = []
        for mass_point in mass_points:
            card_dir = Path(current_card_dir) / mass_point
            if not card_dir.is_dir():
                logging.warning(f"Skipping fit stages for {mass_point}: no directory at {card_dir}")
                continue
            try:
                # datacard_file is a filename TEMPLATE (varies by year/category/
                # region/mass_point) — glob for the actual resolved name rather
                # than reconstructing the unformatted template string.
                datacard_file = writer._find_one_datacard(card_dir)
            except FileNotFoundError:
                logging.warning(f"Skipping fit stages for {mass_point}: no datacard in {card_dir}")
                continue

            workspace_file = writer.create_workspace(str(datacard_file), str(card_dir))
            blind = combine_config["blind"]["SR"]
            merged_category_label = combine_config["merge"].get("merged_category_label", "C")

            runner = CombineRunner(combine_config)
            if "gof" in stages:
                observed_file = runner.run_goodness_of_fit(
                    workspace_file, str(card_dir), str(datacard_file), blind=blind)
                gof_json = runner.run_collect_goodness_of_fit(observed_file, str(card_dir),
                                                                mass_point=mass_point)
                gof_algo = combine_config["fit"]["options"]["goodness_of_fit"].get("algorithm", "saturated")
                # label of the eras actually in this fit (not the first configured era): "2025", or "2024+25+26" for a combination
                _yrs = [str(e["year"]) for e in era_list]
                era_year = _yrs[0] if len(_yrs) == 1 else "+".join([_yrs[0]] + [y[-2:] for y in _yrs[1:]])
                runner.run_plot_gof(gof_json, str(card_dir), algo=gof_algo,
                                     title_right=f"S+B hypothesis(1b+2b {era_year})",
                                     mass_point=mass_point)
            if "impacts" in stages:
                impacts_json = runner.run_impacts(workspace_file, str(card_dir), blind=blind,
                                                   mass_point=mass_point)
                runner.run_plot_impacts(impacts_json, str(card_dir), mass_point=mass_point,
                                         category=merged_category_label, blind=blind)
            if "pulls" in stages:
                # All 4 of Run2's pulls modes, matching pulls_oneRP.sh — not
                # just the plain blind FitDiagnostics fit run_fit_diagnostics
                # gives (that mode alone is still available separately via
                # run-combine --mode FitDiagnostics for other callers).
                pulls_modes = getattr(args, "pulls_modes", None) or ["CRonly", "asimov_t0", "sb_inj"]
                for pulls_mode in pulls_modes:   # sb_t0/sb_t1 are commented out in combine.yaml
                    runner.run_pulls(workspace_file, str(card_dir), str(datacard_file),
                                      mode=pulls_mode, year=era_label, mass_point=mass_point,
                                      category=merged_category_label)
            if "prefit-postfit" in stages:
                # Needs the FitDiagnostics files of the pulls stage (same card_dir), run it first or together.
                runner.run_prefit_postfit(str(card_dir), year=era_label, mass_point=mass_point,
                                          plots_dir=getattr(args, "prefit_postfit_output", None))
            if "limit" in stages:
                # One mass point without a valid limit must not abort the other points: record it and carry
                # on; collect_limits skips points without a result.
                try:
                    runner.run_asymptotic_limits(workspace_file, str(card_dir), blind=blind)
                except RuntimeError as exc:
                    logging.error(f"No limit for {mass_point}: {exc}")
                    failed_limit_points.append(mass_point)

        if failed_limit_points:
            logging.error(
                f"{len(failed_limit_points)} mass point(s) without a valid limit (left out of the summary): "
                + ", ".join(failed_limit_points))
        if "limit" in stages:
            # Aggregate every mass point's AsymptoticLimits result into one
            # combined summary table (Run2's limits_bbDM_C_2018.txt/.root
            # convention) — not per-mass-point raw combine output alone.
            limits_name = f"limits_bbDM_{era_label}"
            limits_txt = runner.collect_limits(
                current_card_dir, mass_points, str(base_dir / "limits"), limits_name,
            )
            lumi = None
            if len(era_list) == 1:
                try:
                    with open(era_list[0]["year_config"]) as f:
                        lumi = yaml.safe_load(f).get("lumi")
                except FileNotFoundError:
                    pass
            runner.plot_limits(
                limits_txt, combine_config["signal_grid"]["xsection_json"],
                combine_config["signal_grid"]["model_key"],
                str(base_dir / "limits"), limits_name, lumi=lumi,
            )

    logging.info("run-all pipeline completed!")


def collect_limits(args):
    """Aggregate every mass point's AsymptoticLimits result into one combined
    summary table + ROOT graphs (Run2's limits_bbDM_C_2018.txt/.root
    convention). Standalone entrypoint for users who don't want to rerun the
    whole run-all pipeline just to regenerate the summary."""
    combine_config = load_config(args.combine_config)
    runner = CombineRunner(combine_config)

    signal_grid = load_signal_grid(
        combine_config["signal_grid"]["xsection_json"],
        combine_config["signal_grid"]["model_key"],
        args.mass_points or combine_config["signal_grid"].get("points"),
    )
    mass_points = list(signal_grid.keys())

    txt_file = runner.collect_limits(args.input, mass_points, args.output, args.name)
    logging.info(f"Limits summary: {txt_file}")


def make_limit_plot(args):
    """Render Brazil-band exclusion plot(s) from a collect_limits() .txt
    summary — one PDF per distinct MH3 slice found in the file, x-axis MH4
    ("m_a"), converting r-limits to absolute cross section via
    xsection_signal.json (matches the reference CMS-style plot; not a
    hardcoded per-point theory xsec array like Run2's original notebook)."""
    combine_config = load_config(args.combine_config)
    runner = CombineRunner(combine_config)

    lumi = args.lumi
    if lumi is None:
        year = args.year or str(combine_config["eras"][0]["year"])
        for era in combine_config["eras"]:
            if str(era["year"]) == str(year):
                try:
                    with open(era["year_config"]) as f:
                        year_cfg = yaml.safe_load(f)
                    lumi = year_cfg.get("lumi")
                except FileNotFoundError:
                    pass
                break

    plot_files = runner.plot_limits(
        args.input,
        combine_config["signal_grid"]["xsection_json"],
        combine_config["signal_grid"]["model_key"],
        args.output, args.name, lumi=lumi,
    )
    for plot_file in plot_files:
        logging.info(f"Limit plot: {plot_file}")


def main():
    """Main CLI function."""
    parser = argparse.ArgumentParser(
        description="DarkBottomLine Framework - Advanced Analysis Tools",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run basic analysis
  darkbottomline run --config configs/2023.yaml --input data.root --output results.coffea

  # Run multi-region analysis
  darkbottomline analyze --config configs/2023.yaml --regions-config configs/regions.yaml --input data.root --output results.coffea

  # Train DNN
  darkbottomline train-dnn --config configs/dnn.yaml --signal signals.root --background bkg.root --output model.pt

  # Create plots
  darkbottomline make-plots --year 2023 --region SR --show-data False --save-dir outputs/plots/

  # Generate datacard
  darkbottomline make-datacard --combine-config configs/combine.yaml --output outputs/combine/2024/ --year 2024

  # Run Combine fits
  darkbottomline run-combine --combine-config configs/combine.yaml --mode FitDiagnostics --datacard outputs/combine/2024/1b/SR/workspace.root

  # Create diagnostic plots
  darkbottomline make-impact --input outputs/combine/2024/1b/SR/impacts.json --output outputs/combine_plots/

  # Run the full Combine pipeline for one era
  darkbottomline run-all --combine-config configs/combine.yaml --era 2024
        """
    )

    # Global arguments
    parser.add_argument("--log-level", choices=["DEBUG", "INFO", "WARNING", "ERROR"],
                       default="INFO", help="Logging level")

    # Subcommands
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # Run command
    run_parser = subparsers.add_parser("run", help="Run basic analysis")
    run_parser.add_argument("--config", required=True, help="Configuration file")
    run_parser.add_argument("--input", nargs="+", required=True, help="Input file(s), can be a single .txt file listing paths")
    run_parser.add_argument("--output", required=True, help="Output file")
    run_parser.add_argument("--event-selection-output", help="Path to save events that pass event-level selection (optional)")
    run_parser.add_argument("--executor", choices=["iterative", "futures", "dask"],
                           default="iterative", help="Execution backend")
    run_parser.add_argument("--workers", type=int, default=4, help="Number of workers")
    run_parser.add_argument("--max-events", type=int, help="Maximum events to process")
    run_parser.add_argument("--data", action="store_true",
                           help="Input is collision data: apply golden JSON lumi mask and skip MC-only weights")
    run_parser.add_argument("--sample-name", default=None,
                           help="Dataset name of the input (e.g. WtoLNu-2Jets_Bin-PTLNu-100_TuneCP5_...): gates the sample-specific corrections "
                                "(EWK NLO of W/Z/DY, top pT of tt-bar). Default: derived from --input (grid path dataset directory, or the file stem "
                                "of <dataset>-<uuid>.root). Needed when the input is a bare <uuid>.root.")
    run_parser.add_argument("--one-mc-for-all", action="store_true", default=False,
                           help="Deterministic disjoint hash-based split of shared MC across year "
                                "channels (fixes correlated autoMCStats when the same MC sample is "
                                "reprocessed per year). This run keeps only its lumi-fraction slice "
                                "of events (config's 'year' selects which bucket) and rescales "
                                "weights by 1/f_y. No-op for --data. Requires a top-level "
                                "'one_mc_for_all: {years, lumi_by_year}' block in --config. Off by "
                                "default: omitting this flag reproduces today's full-statistics "
                                "per-year behavior exactly.")
    run_parser.set_defaults(func=run_analysis)

    # Analyze command
    analyze_parser = subparsers.add_parser(
        "analyze",
        help="Run analysis pipeline (event-selection, region analysis, or both)",
    )
    analyze_parser.add_argument("--config", required=True, help="Base configuration file")
    analyze_parser.add_argument("--regions-config", required=False,
                               help="Regions config YAML (required for full/region-analysis modes)")
    analyze_parser.add_argument("--input", nargs="+", required=True,
                               help="Input file(s): NanoAOD ROOT, EVENTSELECTION.root, folder, or .txt list")
    analyze_parser.add_argument(
        "--mode", default="full",
        choices=["full", "event-selection", "region-analysis"],
        help=(
            "Pipeline mode: "
            "'full' = NanoAOD → event-selection + region analysis (default); "
            "'event-selection' = NanoAOD → EVENTSELECTION.root (add --make-event-selection-plots to plot instead); "
            "'region-analysis' = EVENTSELECTION.root → region cuts + plots"
        ),
    )
    analyze_parser.add_argument("--output", required=False,
                               help="Output PKL file (full/region-analysis modes)")
    analyze_parser.add_argument("--event-selection-output",
                               help="Path to save EVENTSELECTION.root (full and event-selection modes)")
    analyze_parser.add_argument("--per-sample-only", action="store_true", default=False,
                               help="region-analysis: write <output>/per_sample/<stem>.pkl for each input file "
                                    "(--output is a directory) and stop: no merged.pkl, no plots. Exits non-zero "
                                    "if any file failed. This is what condorJobs/region-analysis runs per sample.")
    analyze_parser.add_argument("--write-merged", action="store_true", default=False,
                               help="region-analysis: also build <output>/merged.pkl (all samples, in memory; "
                                    "not used by plotting)")
    analyze_parser.add_argument("--output-format", default="pkl",
                               choices=["pkl", "root", "parquet"],
                               help="Output file format (default: pkl)")
    analyze_parser.add_argument("--executor", choices=["iterative", "futures", "dask"],
                               default="iterative", help="Execution backend")
    analyze_parser.add_argument("--workers", type=int, default=4, help="Number of workers")
    analyze_parser.add_argument("--chunk-size", type=str, default=None,
                               help="Events per chunk for futures/dask (default: auto)")
    analyze_parser.add_argument("--max-events", type=int,
                               help="Maximum events to process across all chunks")
    analyze_parser.add_argument("--data", action="store_true",
                               help="Collision data: apply golden JSON lumi mask, skip MC weights")
    analyze_parser.add_argument("--sample-name", default=None,
                               help="Dataset name of the input (e.g. WtoLNu-2Jets_Bin-PTLNu-100_TuneCP5_...): gates the sample-specific corrections "
                                    "(EWK NLO of W/Z/DY, top pT of tt-bar). Default: derived from --input (grid path dataset directory, or the file stem "
                                    "of <dataset>-<uuid>.root). Needed when the input is a bare <uuid>.root.")
    analyze_parser.add_argument("--one-mc-for-all", action="store_true", default=False,
                               help="Deterministic disjoint hash-based split of shared MC across year "
                                    "channels (fixes correlated autoMCStats when the same MC sample is "
                                    "reprocessed per year). This run keeps only its lumi-fraction slice "
                                    "of events (config's 'year' selects which bucket) and rescales "
                                    "weights by 1/f_y. No-op for --data. Requires a top-level "
                                    "'one_mc_for_all: {years, lumi_by_year}' block in --config. Off by "
                                    "default: omitting this flag reproduces today's full-statistics "
                                    "per-year behavior exactly.")
    analyze_parser.add_argument("--xsection-json", default=None, metavar="JSON",
                               help="JSON mapping filename stem → cross-section in pb (region-analysis mode)")
    analyze_parser.add_argument("--xsection-signal-json", default=None, metavar="JSON",
                               help="JSON with signal cross sections: {model: {masspoint: xsec_pb}} e.g. data/cross-section/xsection_signal.json")
    analyze_parser.add_argument("--signal-scale", type=float, default=1.0, metavar="N",
                               help="Multiply all signal histograms by N for shape visibility (shown as ×N in legend, default: 1)")
    analyze_parser.add_argument("--make-syst-plots", action="store_true", default=False,
                               help="Produce systematic comparison plots (central+up+down per uncertainty) in outputs/plots/{version}/systematics/")
    # Plotting flags
    analyze_parser.add_argument("--make-region-plots", action="store_true", default=False,
                               help="Produce stacked region plots (ROOT→PKL→plot) (pdf/png/txt/root) — region-analysis and full modes")
    analyze_parser.add_argument("--skip-plots", action="store_true", default=False,
                               help="Skip plot generation")
    analyze_parser.add_argument("--make-event-selection-plots", action="store_true", default=False,
                               help="Produce stacked event-selection plots (before region cuts)")
    analyze_parser.add_argument("--plot-config", default=None,
                               help="Plotting YAML (default: configs/plotting.yaml)")
    analyze_parser.add_argument("--qcd-dir", default=None,
                               help="Folder with qcd_*.root from `estimate-qcd`: use the data-driven QCD in the region plots/ROOT files")
    analyze_parser.add_argument("--qcd-regions", default=None,
                               help="With --qcd-dir: comma-separated region keys that take the estimate (e.g. 1b:SR,2b:SR); "
                                    "the other regions keep the QCD MC (default: every region takes it)")
    analyze_parser.add_argument("--output-dir", default="outputs",
                               help="Output directory for plots (default: outputs)")
    analyze_parser.add_argument("--show-data", action="store_true", default=False,
                               help="Unblind SR: show real data in SR plots (default: bkg-sum as pseudo-data)")
    analyze_parser.add_argument("--save-root", action="store_true",
                               help="Also save ROOT TH1 files for plots")
    analyze_parser.add_argument("--plot-variables", nargs="+", default=None, metavar="VAR",
                               help="Variables to plot (default: all)")
    analyze_parser.add_argument("--region-results", default=None, metavar="PKL",
                               help="Use pre-computed PKL")
    analyze_parser.add_argument("--plot-regions", nargs="+", default=None, metavar="REGION",
                               help="Regions to plot (default: all)")
    analyze_parser.add_argument("--version", default=None,
                               help="Version tag for plot output subdirectory (default: timestamp)")
    analyze_parser.add_argument("--weight-systematic", default=None, metavar="BRANCH",
                               help="Weight branch override for plots (e.g. weight_pileupUP)")
    # DNN integration flags
    analyze_parser.add_argument(
        "--apply-dnn", action="store_true",
        help="Score events with --dnn-model/--dnn-config and add ml_score as "
             "a field on every event. Required (together with --dnn-model) to "
             "enable scoring in both --mode region-analysis (scores events "
             "before region cuts, ml_score then flows into region_histograms) "
             "and the stacked-plot (--make-region-plots) path — passing "
             "--dnn-model alone no longer scores anything.",
    )
    analyze_parser.add_argument(
        "--dnn-model", default=None,
        help="Path to trained DNN checkpoint (.pt). Scores events before region analysis.",
    )
    analyze_parser.add_argument(
        "--dnn-config", default=None,
        help="DNN config YAML (e.g. configs/dnn.yaml).",
    )
    analyze_parser.add_argument(
        "--dnn-mass-scan", default=None,
        help="Parametric models only. Omit (default) to score once at the "
             "checkpoint's benchmark masspoint (mass_grid[0]). Pass 'all' to "
             "score at every grid point (produces one ml_score_mh3_<a>_mh4_<b> "
             "branch and one full set of region plots per masspoint), or a "
             "comma list of MH3_<a>_MH4_<b>_Mchi_<c> labels to scan a subset. "
             "Ignored for non-parametric models.",
    )
    analyze_parser.add_argument(
        "--train-dnn", default=None,
        help="DNN config YAML path: train DNN on event-selection output before region analysis.",
    )
    analyze_parser.add_argument(
        "--dnn-outdir", default="data/dnn",
        help="Output directory for DNN model artifacts: dnn_model.pt, scaler.json, etc. (default: data/dnn)",
    )
    analyze_parser.add_argument(
        "--dnn-plotdir", default="outputs/dnn",
        help="Output directory for DNN training plots (default: outputs/dnn)",
    )
    analyze_parser.add_argument(
        "--dnn-only", action="store_true",
        help="Stop after DNN scoring — produce score plot, skip region analysis.",
    )
    analyze_parser.add_argument(
        "--signal-pattern", action="append", default=None, dest="signal_pattern",
        help="Regex to identify signal files for DNN training (repeatable)",
    )
    analyze_parser.add_argument("--signal-prefix", default=None,
                               help="Filename prefix marking signal samples for DNN training")
    analyze_parser.add_argument("--label-csv", default=None,
                               help="CSV with columns path,label for DNN training label assignment")
    analyze_parser.set_defaults(func=run_analyzer)

    # Make trees command
    # Converts per-sample flat Events ROOT files → ppbbchichi-trees.root (sample/region structure)
    # Run this between `analyze --event-selection-only` and `train-dnn`
    make_trees_parser = subparsers.add_parser(
        "make-trees",
        help="Convert event-selection ROOT outputs to ppbbchichi-trees.root for DNN training",
    )
    make_trees_parser.add_argument(
        "--input", nargs="+", required=True,
        help="Event-selection ROOT files (one per sample), or a .txt file listing paths",
    )
    make_trees_parser.add_argument(
        "--output", required=True,
        help="Output ppbbchichi-trees.root path",
    )
    make_trees_parser.add_argument(
        "--region", default="preselection",
        help="Region name used as TTree name inside each sample dir (default: preselection)",
    )
    make_trees_parser.add_argument(
        "--signal-pattern", action="append", default=None, dest="signal_pattern",
        help="Regex to identify signal files (repeatable). Default: keyword heuristic",
    )
    make_trees_parser.add_argument(
        "--signal-prefix", default=None,
        help="Filename prefix that marks signal, e.g. 'bbDM'",
    )
    make_trees_parser.add_argument(
        "--label-csv", default=None,
        help="CSV with columns path,label (1=signal, 0=background) — overrides pattern/prefix",
    )
    make_trees_parser.add_argument(
        "--weight-branch", default="full_event_weight",
        help="Branch name to use as event weight (default: full_event_weight)",
    )
    make_trees_parser.add_argument(
        "--max-events", type=int, default=None,
        help="Max events per input file (default: all)",
    )
    make_trees_parser.set_defaults(func=make_trees)

    # Train DNN command
    # Input: flat per-sample ROOT files from `analyze --event-selection-only`
    # (no intermediate ppbbchichi-trees.root needed)
    train_dnn_parser = subparsers.add_parser(
        "train-dnn",
        help="Train DNN classifier from event-selection ROOT output files",
    )
    train_dnn_parser.add_argument("--dnn-config", dest="config", required=True,
                                   help="DNN configuration YAML (configs/dnn.yaml)")
    train_dnn_parser.add_argument(
        "--input", nargs="+", required=True,
        help="Event-selection ROOT files (one per sample), a folder of them, or a .txt file listing paths",
    )
    train_dnn_parser.add_argument("--region", default="preselection", help="Region label (default: preselection)")
    train_dnn_parser.add_argument("--outdir", default="data/dnn", help="Output directory for model + metrics (default: data/dnn)")
    train_dnn_parser.add_argument("--plot-dir", default="outputs/dnn", help="Output directory for plots (default: outputs/dnn)")
    train_dnn_parser.add_argument(
        "--signal-pattern", action="append", default=None, dest="signal_pattern",
        help="Regex to identify signal files (repeatable). Default: keyword heuristic",
    )
    train_dnn_parser.add_argument(
        "--signal-prefix", default=None,
        help="Filename prefix that marks signal, e.g. 'bbDM'",
    )
    train_dnn_parser.add_argument(
        "--label-csv", default=None,
        help="CSV with columns path,label (1=signal, 0=background) — overrides pattern/prefix",
    )
    train_dnn_parser.add_argument(
        "--weight-branch", default="full_event_weight",
        help="Branch name to use as event weight (default: full_event_weight)",
    )
    train_dnn_parser.add_argument(
        "--max-events-per-sample", type=int, default=200000,
        help="Cap events loaded per sample (default: 200000)",
    )
    train_dnn_parser.add_argument(
        "--event-fraction", type=float, default=0.5,
        help="Randomly keep this fraction of each input file's events "
             "(default: 0.5, deterministic per seed). Use 1.0 to train on "
             "the full data set.",
    )
    train_dnn_parser.add_argument(
        "--masspoint-pattern", action="append", default=None,
        dest="masspoint_pattern",
        help="Parametric models: regex(es) selecting which signal mass points "
             "enter the training grid, e.g. 'MH3_1500_'. Repeatable.",
    )
    train_dnn_parser.add_argument(
        "--exclude-masspoints", default=None,
        help="Parametric models: comma-separated mass point labels to hold out "
             "of training, e.g. 'MH3_1500_MH4_100_Mchi_1,...'. Those events are "
             "dropped from the signal (not turned into background), so the "
             "points stay usable for an interpolation test.",
    )
    train_dnn_parser.add_argument(
        "--xsection-signal-json", default=None,
        help="Signal cross-section JSON (data/cross-section/xsection_signal.json) for "
             "GenModel per-masspoint event weighting. Omit to keep uniform per-file weight.",
    )
    train_dnn_parser.add_argument(
        "--xsection-json", default=None,
        help="Background cross-section JSON (data/cross-section/xsection_background_run3.json) "
             "for per-file lumi*xsec/weighted_total_events event weighting. "
             "Omit to keep raw weight_branch only.",
    )
    train_dnn_parser.add_argument(
        "--config-year", default=None,
        help="Optional year config (e.g. configs/2024.yaml) to source lumi from. "
             "Only used when dnn.yaml training.use_lumi is true; otherwise lumi=1.0.",
    )
    train_dnn_parser.set_defaults(func=train_dnn)

    # Apply DNN command — score events with a trained model, write ml_score branch
    apply_dnn_parser = subparsers.add_parser(
        "apply-dnn",
        help="Apply trained DNN to event-selection ROOT files and write per-event score",
    )
    apply_dnn_parser.add_argument(
        "--input", nargs="+", required=True,
        help="Event-selection ROOT files (one per sample), or a .txt file listing paths",
    )
    apply_dnn_parser.add_argument(
        "--model", required=True,
        help="Path to trained model checkpoint (.pt file from train-dnn)",
    )
    apply_dnn_parser.add_argument(
        "--config", default=None,
        help="DNN config YAML (optional — used to resolve feature list if not in checkpoint)",
    )
    apply_dnn_parser.add_argument(
        "--output-dir", default=None,
        help="Write scored files here (default: overwrite input files in-place)",
    )
    apply_dnn_parser.add_argument(
        "--score-branch", default="ml_score",
        help="Name of the new score branch (default: ml_score)",
    )
    apply_dnn_parser.add_argument(
        "--dnn-mass-scan", default=None,
        help="Parametric models only. Omit (default) to score once at the "
             "checkpoint's benchmark masspoint (mass_grid[0]). Pass 'all' to "
             "score at every grid point, or a comma list of MH3_<a>_MH4_<b>_Mchi_<c> "
             "labels to score at specific points. Ignored for non-parametric models.",
    )
    apply_dnn_parser.set_defaults(func=apply_dnn)

    # Make plots command
    plots_parser = subparsers.add_parser("make-plots", help="Create data/MC plots")
    plots_parser.add_argument("--input", required=True, help="Input results file")
    plots_parser.add_argument("--save-dir", required=True, help="Output directory")
    plots_parser.add_argument("--year", help="Data-taking year")
    plots_parser.add_argument("--region", help="Specific region to plot")
    plots_parser.add_argument("--show-data", action="store_true", help="Show data points")
    plots_parser.add_argument("--regions", nargs="+", help="List of regions to plot")
    plots_parser.add_argument("--version", help="Version string (default: auto-generate timestamp)")
    plots_parser.add_argument("--plot-config", help="Path to plotting configuration YAML file (default: configs/plotting.yaml)")
    plots_parser.add_argument("--config", help="Year config YAML (e.g. configs/2024.yaml) — provides luminosity for histogram normalisation")
    plots_parser.add_argument("--xsection-json", help="JSON file mapping process names to cross sections in pb — applies lumi×xsec/wte normalisation to region histograms")
    # All formats (PNG, PDF, ROOT, TXT) are generated automatically in batch mode
    plots_parser.set_defaults(func=make_plots)

    # Make single plots command (for event-level analysis files)
    single_plots_parser = subparsers.add_parser("make-single-plots", help="Create plots from a single analysis file (pre-region)")
    single_plots_parser.add_argument("--input", required=True, help="Input event-level results file (e.g., from 'run' command)")
    single_plots_parser.add_argument("--save-dir", required=True, help="Output directory")
    single_plots_parser.add_argument("--show-data", action="store_true", help="Show data points")
    single_plots_parser.add_argument("--version", help="Version string (default: auto-generate timestamp)")
    single_plots_parser.add_argument("--plot-config", help="Path to plotting configuration YAML file (default: configs/plotting.yaml)")
    single_plots_parser.set_defaults(func=make_single_plots)

    # Make stacked plots command
    stacked_parser = subparsers.add_parser("make-stacked-plots", help="Create stacked Data/MC plots with ratio")
    stacked_parser.add_argument("--data", help="Data results pickle path")
    stacked_parser.add_argument("--backgrounds", nargs="+", help="Background results pickle paths")
    stacked_parser.add_argument("--signal", help="Signal results pickle path")
    stacked_parser.add_argument("--output", required=True, help="Output plot file (e.g. outputs/plots/stacked_met.pdf)")
    stacked_parser.add_argument("--variable", default="met", help="Variable key to plot (default: met)")
    stacked_parser.add_argument("--region", default=None, help="Analysis region to plot (e.g., '1b:SR'). If not provided, attempts to plot from top-level histograms (for pre-region analysis results).")
    stacked_parser.add_argument("--xlabel", default="MET [GeV]", help="X-axis label")
    stacked_parser.add_argument("--title", default="CMS Preliminary  (13.6 TeV, 2023)", help="Title tag with CMS text")
    stacked_parser.add_argument("--version", help="Version string (default: auto-generate timestamp)")
    stacked_parser.add_argument("--plot-config", help="Path to plotting configuration YAML file (default: configs/plotting.yaml)")
    # All formats (PNG, PDF, ROOT, TXT) are generated automatically in batch mode
    stacked_parser.set_defaults(func=make_stacked_plots)

    # Make datacard command
    datacard_parser = subparsers.add_parser("make-datacard", help="Generate Combine datacard")
    datacard_parser.add_argument("--combine-config", required=True, help="Path to combine.yaml")
    datacard_parser.add_argument("--input", help="Region-plots root dir (overrides combine.yaml input.region_root_dir_template)")
    datacard_parser.add_argument("--output", required=True, help="Output directory")
    datacard_parser.add_argument("--category", choices=["1b", "2b"], help="Restrict to one category")
    datacard_parser.add_argument("--region", help="Restrict to one region role (e.g. SR, CR_Wmunu)")
    datacard_parser.add_argument("--year", help="Data-taking year (selects combine.yaml eras[] entry)")
    datacard_parser.add_argument("--mass-point", help="Signal mass-point label (required for SR bins)")
    datacard_parser.add_argument("--blind", dest="blind", action="store_true", default=None, help="Force blind (Asimov observation)")
    datacard_parser.add_argument("--unblind", dest="blind", action="store_false", help="Force unblind (real data observation)")
    datacard_parser.set_defaults(func=make_datacard)

    # Data-driven QCD estimate
    qcd_parser = subparsers.add_parser("estimate-qcd", help="Data-driven QCD estimate (DeltaPhi extrapolation)")
    qcd_parser.add_argument("--input", required=True, help="Folder with *_EVENTSELECTION.root files")
    qcd_parser.add_argument("--config", required=True, help="Year config YAML (luminosity)")
    qcd_parser.add_argument("--qcd-config", default="configs/qcd.yaml", help="QCD estimate config")
    qcd_parser.add_argument("--regions-config", default="configs/regions.yaml", help="regions.yaml")
    qcd_parser.add_argument("--plot-config", help="plotting.yaml (default: configs/plotting.yaml)")
    qcd_parser.add_argument("--xsection-json", required=True, help="Cross-section JSON")
    qcd_parser.add_argument("--regions", help="Comma-separated region keys (default: all in qcd.yaml)")
    qcd_parser.add_argument("--output", required=True, help="Output directory for qcd_*.root")
    qcd_parser.add_argument("--fit-plots", default=None, help="Directory for the per-region/per-bin fit diagnostic plots")
    qcd_parser.add_argument("--refit", action="store_true", help="Redo the fits from <output>/qcd_2d.npz instead of re-reading the inputs")
    qcd_parser.add_argument("--region-root-dir", help="Region-plots root dir: inject the estimate as 'QCD' into its hist_*.root")
    qcd_parser.set_defaults(func=estimate_qcd)

    # Run Combine command
    combine_parser = subparsers.add_parser("run-combine", help="Run Combine fits")
    combine_parser.add_argument("--combine-config", required=True, help="Path to combine.yaml")
    combine_parser.add_argument("--mode", required=True,
                               choices=["AsymptoticLimits", "FitDiagnostics", "GoodnessOfFit", "Impacts"],
                               help="Combine mode")
    combine_parser.add_argument("--datacard", required=True, help="Datacard or workspace file")
    combine_parser.add_argument("--sr-datacard", help="SR bin names source (.txt datacard) for "
                                 "GoodnessOfFit's channel-masking, if --datacard is a workspace "
                                 "(.root) rather than the .txt datacard itself")
    combine_parser.add_argument("--output", help="Output directory")
    combine_parser.add_argument("--fit-region", help="Fit region")
    combine_parser.add_argument("--include-signal", action="store_true", help="Include signal in fit")
    combine_parser.add_argument("--toys", type=int, help="Number of toys for GOF (overrides combine.yaml)")
    combine_parser.add_argument("--gof-algo", choices=["saturated", "KS", "AD"], help="GOF algorithm (overrides combine.yaml)")
    combine_parser.add_argument("--blind", dest="blind", action="store_true", default=None, help="Force blind (-t -1 Asimov)")
    combine_parser.add_argument("--unblind", dest="blind", action="store_false", help="Force unblind (real data)")
    combine_parser.set_defaults(func=run_combine)

    # Make impact command (official plotImpacts.py wrapper)
    impact_parser = subparsers.add_parser("make-impact", help="Create impact plots (plotImpacts.py)")
    impact_parser.add_argument("--combine-config", required=True, help="Path to combine.yaml")
    impact_parser.add_argument("--input", required=True, help="Input impacts.json file")
    impact_parser.add_argument("--output", required=True, help="Output directory")
    impact_parser.add_argument("--mass-point", help="Mass point label — embedded in the output filename only")
    impact_parser.add_argument("--category", default=None, help="Category label for the output filename (default: combine.yaml's merge.merged_category_label, \"C\")")
    impact_parser.add_argument("--blind", dest="blind", action="store_true", default=None, help="Blind mode -> \"asimov_t0\" in filename (default)")
    impact_parser.add_argument("--unblind", dest="blind", action="store_false", help="Unblind mode -> \"data_t0\" in filename")
    impact_parser.set_defaults(func=make_impact)

    # Pre-fit / post-fit summary plots of one FitDiagnostics file
    pp_parser = subparsers.add_parser("make-prefit-postfit", help="Pre-fit / post-fit summary plots from a FitDiagnostics file")
    pp_parser.add_argument("--combine-config", required=True, help="Path to combine.yaml")
    pp_parser.add_argument("--input", required=True, help="FitDiagnostics .root file (with --saveShapes --saveWithUncertainties)")
    pp_parser.add_argument("--fit-dir", required=True, choices=["b", "s"], help="Post-fit shapes folder: b = shapes_fit_b, s = shapes_fit_s")
    pp_parser.add_argument("--output", required=True, help="Output directory")
    pp_parser.add_argument("--tag", default=None, help="Output file name prefix (default: the input file's name)")
    pp_parser.add_argument("--year", help="Data-taking year for the lumi label (default: combine.yaml's first era)")
    pp_parser.add_argument("--mass-point", help="Mass point, for the signal label (MH3_<mA>_MH4_<ma>_Mchi_1)")
    pp_parser.add_argument("--unblind-sr", action="store_true", help="Draw the SR data and ratio instead of the background sum")
    pp_parser.set_defaults(func=make_prefit_postfit)

    # Make pulls command (diffNuisances.py + PlotPulls.C wrapper)
    pulls_parser = subparsers.add_parser("make-pulls", help="Create pull plots (diffNuisances.py + PlotPulls.C)")
    pulls_parser.add_argument("--combine-config", required=True, help="Path to combine.yaml")
    pulls_parser.add_argument("--input", required=True, help="Input workspace (.root) file")
    pulls_parser.add_argument("--sr-datacard", required=True,
                               help="SR bin names source (.txt datacard) for CRonly mode's channel-masking")
    pulls_parser.add_argument("--output", required=True, help="Output directory")
    pulls_parser.add_argument("--mode", required=True, choices=["CRonly", "asimov_t0", "sb_t0", "sb_t1", "sb_inj"],
                               help="Pulls mode (Run2's pulls_oneRP.sh)")
    pulls_parser.add_argument("--year", help="Data-taking year, for the lumi label (default: combine.yaml's first era)")
    pulls_parser.add_argument("--mass-point", help="Mass point label — embedded in the output filename only")
    pulls_parser.add_argument("--category", default=None, help="Category label for the output filename (default: combine.yaml's merge.merged_category_label, \"C\")")
    pulls_parser.set_defaults(func=make_pulls)

    # Collect GOF command (combineTool.py -M CollectGoodnessOfFit wrapper)
    collect_gof_parser = subparsers.add_parser("collect-gof", help="Merge GoF Observed+Toys into one gof.json (CollectGoodnessOfFit)")
    collect_gof_parser.add_argument("--combine-config", required=True, help="Path to combine.yaml")
    collect_gof_parser.add_argument("--input", required=True, help="higgsCombineObserved.GoodnessOfFit.mH120*.root file")
    collect_gof_parser.add_argument("--output", required=True, help="Output directory")
    collect_gof_parser.add_argument("--mass-point", help="Mass point label — embedded in the output filename only")
    collect_gof_parser.set_defaults(func=collect_gof)

    # Make GOF command (official plotGof.py wrapper)
    gof_parser = subparsers.add_parser("make-gof", help="Create goodness-of-fit plots (plotGof.py)")
    gof_parser.add_argument("--combine-config", required=True, help="Path to combine.yaml")
    gof_parser.add_argument("--input", required=True, help="Input gof.json file (see collect-gof / run_collect_goodness_of_fit)")
    gof_parser.add_argument("--output", required=True, help="Output directory")
    gof_parser.add_argument("--gof-algo", choices=["saturated", "KS", "AD"], help="GOF algorithm (overrides combine.yaml)")
    gof_parser.add_argument("--title-right", help="Right-header text on the plot (e.g. category/year)")
    gof_parser.add_argument("--mass-point", help="Mass point label — embedded in the output filename only")
    gof_parser.set_defaults(func=make_gof)

    # Channel merge command (e/mu)
    merge_emu_parser = subparsers.add_parser("merge-emu", help="Merge muon/electron channel CR histograms")
    merge_emu_parser.add_argument("--combine-config", required=True, help="Path to combine.yaml")
    merge_emu_parser.add_argument("--input", required=True, help="Region-plots root dir")
    merge_emu_parser.add_argument("--output", required=True, help="Output directory")
    merge_emu_parser.add_argument("--category", choices=["1b", "2b"], help="Restrict to one category")
    merge_emu_parser.set_defaults(func=merge_emu)

    # PDF normalization command
    normalize_pdf_parser = subparsers.add_parser("normalize-pdf", help="Normalize PDF weight shape variants")
    normalize_pdf_parser.add_argument("--combine-config", required=True, help="Path to combine.yaml")
    normalize_pdf_parser.add_argument("--input", required=True, help="Region-plots root dir")
    normalize_pdf_parser.add_argument("--output", required=True, help="Output directory")
    normalize_pdf_parser.add_argument("--category", choices=["1b", "2b"], help="Restrict to one category")
    normalize_pdf_parser.set_defaults(func=normalize_pdf)

    # Region merge command (SR + CRs -> one combined-region card, per category)
    merge_region_parser = subparsers.add_parser("merge-region", help="Merge SR+CR datacards for one category via combineCards.py")
    merge_region_parser.add_argument("--combine-config", required=True, help="Path to combine.yaml")
    merge_region_parser.add_argument("--input", required=True, help="Dir containing {category}/{mass_point,cr_dir}/datacard.txt")
    merge_region_parser.add_argument("--output", required=True, help="Output directory")
    merge_region_parser.add_argument("--category", choices=["1b", "2b"], help="Restrict to one category")
    merge_region_parser.add_argument("--mass-point", help="Restrict to one mass point")
    merge_region_parser.set_defaults(func=merge_region)

    # Category merge command (1b + 2b -> C)
    merge_categories_parser = subparsers.add_parser("merge-categories", help="Merge 1b+2b datacards via combineCards.py")
    merge_categories_parser.add_argument("--combine-config", required=True, help="Path to combine.yaml")
    merge_categories_parser.add_argument("--input", required=True, help="Dir containing {1b,2b}/{mass_point}/datacard.txt")
    merge_categories_parser.add_argument("--output", required=True, help="Output directory")
    merge_categories_parser.add_argument("--mass-point", help="Restrict to one mass point")
    merge_categories_parser.set_defaults(func=merge_categories)

    # Era merge command (active eras -> run3/C)
    merge_eras_parser = subparsers.add_parser("merge-eras", help="Merge active eras' category-merged datacards via combineCards.py")
    merge_eras_parser.add_argument("--combine-config", required=True, help="Path to combine.yaml")
    merge_eras_parser.add_argument("--input", required=True, help="Dir containing {year}/C/{mass_point}/datacard.txt per active era")
    merge_eras_parser.add_argument("--output", required=True, help="Output directory")
    merge_eras_parser.add_argument("--mass-point", help="Restrict to one mass point")
    merge_eras_parser.set_defaults(func=merge_eras)

    # Full pipeline orchestrator
    run_all_parser = subparsers.add_parser("run-all", help="Run the full Combine pipeline (datacard -> merge -> fits)")
    run_all_parser.add_argument("--combine-config", required=True, help="Path to combine.yaml (sole config source)")
    run_all_parser.add_argument("--input", help="Region-plots root dir (overrides combine.yaml input.region_root_dir_template for a single-era run; ignored for --era full)")
    run_all_parser.add_argument("--era", default="full",
                               help="Single era year (e.g. 2024) or 'full' for all active eras + merge-eras")
    run_all_parser.add_argument("--skip-histo-production", action="store_true",
                               help="No-op flag: run-all never invokes `analyze` itself, histo-production must already exist")
    run_all_parser.add_argument("--stages", nargs="+",
                               choices=["merge-emu", "normalize-pdf", "datacard", "merge-region",
                                        "merge-categories", "merge-eras", "gof", "impacts", "pulls",
                                        "prefit-postfit", "limit", "all"],
                               default=["all"], help="Pipeline stages to run")
    run_all_parser.add_argument("--mass-points", nargs="+", help="Restrict to specific mass points (overrides combine.yaml signal_grid.points)")
    run_all_parser.add_argument("--pulls-modes", nargs="+", choices=["CRonly", "asimov_t0", "sb_inj"], default=None,
                                help="Fits of the pulls stage (default: all three, CRonly asimov_t0 sb_inj)")
    run_all_parser.add_argument("--prefit-postfit-output", default=None,
                                help="Directory for the prefit-postfit stage plots (<dir>/<mass_point>/...); default: "
                                     "advanced.prefit_postfit.output_dir, else <card dir>/prefit_postfit")
    run_all_parser.set_defaults(func=run_all)

    # Limits summary aggregation (standalone; run-all also calls this automatically
    # when "limit" is in --stages)
    collect_limits_parser = subparsers.add_parser("collect-limits", help="Aggregate per-mass-point AsymptoticLimits results into one summary table + ROOT graphs")
    collect_limits_parser.add_argument("--combine-config", required=True, help="Path to combine.yaml")
    collect_limits_parser.add_argument("--input", required=True, help="Dir containing {mass_point}/higgsCombineTest.AsymptoticLimits.mH120*.root for each mass point")
    collect_limits_parser.add_argument("--output", required=True, help="Output directory for the summary .txt/.root")
    collect_limits_parser.add_argument("--name", default="limits_summary", help="Output file basename (default: limits_summary)")
    collect_limits_parser.add_argument("--mass-points", nargs="+", help="Restrict to specific mass points (overrides combine.yaml signal_grid.points)")
    collect_limits_parser.set_defaults(func=collect_limits)

    limit_plot_parser = subparsers.add_parser("make-limit-plot", help="Render Brazil-band exclusion plot(s) from a collect-limits .txt summary")
    limit_plot_parser.add_argument("--combine-config", required=True, help="Path to combine.yaml")
    limit_plot_parser.add_argument("--input", required=True, help="collect-limits .txt summary file")
    limit_plot_parser.add_argument("--output", required=True, help="Output directory")
    limit_plot_parser.add_argument("--name", default="limits_summary", help="Output file basename (default: limits_summary) — one PDF per MH3 slice: {name}_MH3_{mh3}.pdf")
    limit_plot_parser.add_argument("--lumi", type=float, help="Integrated luminosity label (fb^-1) — overrides combine.yaml's year_config lumi lookup")
    limit_plot_parser.add_argument("--year", help="Era to resolve lumi from (default: combine.yaml's first era) — ignored if --lumi is given")
    limit_plot_parser.set_defaults(func=make_limit_plot)

    # Parse arguments
    args = parser.parse_args()

    # Setup logging
    setup_logging(args.log_level)

    # Check if command was provided
    if not args.command:
        parser.print_help()
        sys.exit(1)

    # Execute command
    try:
        args.func(args)
    except Exception as e:
        import traceback; logging.error(f"Command failed: {e}"); logging.error(traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()
