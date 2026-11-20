"""
Data-driven QCD estimate by extrapolation in min DeltaPhi(jet, MET) (Run2 bbDM treatment, ported).

Method (per region, per bin of the region's fit variable):
  1. Fill a 2D histogram (min DeltaPhi x fit variable) for data and for every MC background group,
     applying the region cuts WITHOUT the DeltaPhi cut.
  2. QCD2D = data - sum(MC). Bins where the QCD fraction |QCD/(QCD+MC)| <= zero_fraction are zeroed,
     remaining negative bins are clipped to 0.
  3. For each variable bin, fit the low-DeltaPhi shape with  p0*exp(p1*x) + p2  (Poisson likelihood,
     bounded parameters) and sum the fitted function over the DeltaPhi > dphi_cut bins.
  4. The yield error comes from the fit covariance (fully correlated propagation of the parameter
     errors), and is written as the bin variance of the QCD histogram.

Differences with the Run2 scripts (qcd_estimation/step*_allCRs.py): the Run2 error was the quadrature
sum of per-bin confidence-band errors (parameter correlations ignored); here the correlated propagation
g^T C g is used. Sample-name handling uses the framework's pattern matching (no str.strip('.root')).
There is no HEM handling (Run2 2018 only).
"""

import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

DEFAULT_DPHI_EDGES = np.append(np.linspace(0.0, 3.10, 125), 3.14)   # Run2: 124 bins of 0.025 up to 3.10 plus [3.10, 3.14] (125 bins; 0.5 is an edge)
DEFAULT_P1_BOUNDS = (-100.0, -1.0)   # QCD falls with DeltaPhi: only decaying exponentials (a positive p1 blew up in low-stat CRs)


# --------------------------------------------------------------------------------------
# Fit
# --------------------------------------------------------------------------------------

def _model(p: np.ndarray, x: np.ndarray) -> np.ndarray:
    return p[0] * np.exp(p[1] * x) + p[2]


def _nll(p: np.ndarray, x: np.ndarray, n: np.ndarray) -> float:
    mu = np.clip(_model(p, x), 1e-12, None)
    return float(np.sum(mu - n * np.log(mu)))


def _numerical_hessian(f: Callable[[np.ndarray], float], p: np.ndarray, steps: np.ndarray) -> np.ndarray:
    k = len(p)
    H = np.zeros((k, k))
    f0 = f(p)
    for i in range(k):
        for j in range(i, k):
            ei = np.zeros(k); ei[i] = steps[i]
            ej = np.zeros(k); ej[j] = steps[j]
            if i == j:
                H[i, i] = (f(p + ei) - 2 * f0 + f(p - ei)) / steps[i] ** 2
            else:
                H[i, j] = H[j, i] = (f(p + ei + ej) - f(p + ei - ej) - f(p - ei + ej) + f(p - ei - ej)) / (4 * steps[i] * steps[j])
    return H


def fit_exp_const(x: np.ndarray, n: np.ndarray, p0_max: float, p2_max: float,
                  p1_bounds: Sequence[float] = DEFAULT_P1_BOUNDS) -> Tuple[np.ndarray, np.ndarray]:
    """Bounded Poisson-likelihood fit of p0*exp(p1*x)+p2 to counts n at bin centres x.

    Returns (params, covariance 3x3). Parameters sitting on a bound are held fixed in the covariance
    (zero variance), the remaining ones use the inverse numerical Hessian of the likelihood.
    """
    from scipy.optimize import minimize

    bounds = [(0.0, p0_max), (float(p1_bounds[0]), float(p1_bounds[1])), (0.0, p2_max)]
    n_pos = np.clip(n, 0.0, None)
    start0 = max(float(n_pos[:3].mean()) if len(n_pos) else 1.0, 1e-3)
    tail = float(n_pos[-3:].mean()) if len(n_pos) else 0.0
    best = None
    for p1 in (-3.0, -8.0, -20.0):
        for p2 in (min(tail, p2_max) * 0.5, min(tail, p2_max)):
            p_init = np.array([min(start0, p0_max), p1, min(max(p2, 0.0), p2_max)])
            res = minimize(_nll, p_init, args=(x, n_pos), method="L-BFGS-B", bounds=bounds)
            if best is None or res.fun < best.fun:
                best = res
    p = np.asarray(best.x, dtype=float)

    cov = np.zeros((3, 3))
    free = [i for i in range(3)
            if not (np.isclose(p[i], bounds[i][0], atol=1e-9) or np.isclose(p[i], bounds[i][1], atol=1e-9 * max(1.0, abs(bounds[i][1]))))]
    if free:
        steps = np.maximum(np.abs(p) * 1e-3, 1e-6)

        def f_free(q: np.ndarray) -> float:
            full = p.copy()
            full[free] = q
            return _nll(full, x, n_pos)

        # NLL = -lnL (no factor 2) -> covariance = inverse Hessian
        H = _numerical_hessian(f_free, p[free], steps[free])
        try:
            cov_free = np.linalg.pinv(H)
            cov_free = 0.5 * (cov_free + cov_free.T)
            for a, i in enumerate(free):
                for b, j in enumerate(free):
                    cov[i, j] = cov_free[a, b]
        except np.linalg.LinAlgError:
            logging.warning("QCD fit: Hessian inversion failed; error set to zero")
    return p, cov


def extrapolate_bin(h_dphi: np.ndarray, edges: np.ndarray, dphi_cut: float, fit_cfg: Dict[str, Any],
                    var_dphi: Optional[np.ndarray] = None) -> Tuple[float, float, Dict[str, Any]]:
    """Extrapolate one variable bin: fit the low-DeltaPhi part, sum the fit above dphi_cut.

    fit_cfg: p0_max, p2_max, ranges = [[max_bin_content_upper, fit_upper_dphi], ...] (last entry may
    have null upper bound). Returns (yield, error, info); a non-positive histogram gives (0, 0).
    """
    centres = 0.5 * (edges[:-1] + edges[1:])
    info: Dict[str, Any] = {"fit_range": None, "params": None}
    if not np.any(h_dphi > 0) or float(h_dphi.sum()) <= 0:
        return 0.0, 0.0, info

    hmax = float(h_dphi.max())
    fit_hi = None
    for upper, hi in fit_cfg["ranges"]:
        if upper is None or hmax <= upper:
            fit_hi = float(hi)
            break
    sel = edges[1:] <= fit_hi + 1e-9
    if sel.sum() < 4:
        return 0.0, 0.0, info
    p, cov = fit_exp_const(centres[sel], h_dphi[sel], float(fit_cfg["p0_max"]), float(fit_cfg["p2_max"]),
                           fit_cfg.get("p1_bounds", DEFAULT_P1_BOUNDS))

    # bins starting at or above the cut
    tail = edges[:-1] >= dphi_cut - 1e-9
    xt = centres[tail]
    yield_ = float(_model(p, xt).sum())
    e = np.exp(p[1] * xt)
    grad = np.array([e.sum(), (p[0] * xt * e).sum(), float(len(xt))])
    var = float(grad @ cov @ grad)
    info.update({"fit_range": fit_hi, "params": p.tolist(), "cov": cov.tolist()})
    if var_dphi is not None:
        ok = sel & (np.asarray(var_dphi) > 0)
        mu = _model(p, centres)
        info["chi2"] = float(np.sum((h_dphi[ok] - mu[ok]) ** 2 / var_dphi[ok]))
        info["ndf"] = int(max(sel.sum() - 3, 1))
    return yield_, float(np.sqrt(max(var, 0.0))), info


def tail_from_spectrum(h_dphi: np.ndarray, edges: np.ndarray, dphi_cut: float) -> Tuple[np.ndarray, np.ndarray]:
    """Tail histogram of the QCD CR (Run2 "qcdDphiCTS", paper: "the number of events passing the DeltaPhi requirement").

    Returns (x, T): x = upper edge of every bin, T = QCD events of the CR (DeltaPhi < dphi_cut) above x. T falls to 0
    at the CR boundary dphi_cut.
    """
    edges = np.asarray(edges)
    below = edges[1:] <= dphi_cut + 1e-9
    hb = np.where(below, h_dphi, 0.0)
    T = np.clip(hb.sum() - np.cumsum(hb), 0.0, None)
    return edges[1:], T


def extrapolate_bin_tail(h_dphi: np.ndarray, edges: np.ndarray, dphi_cut: float, fit_cfg: Dict[str, Any],
                         var_dphi: Optional[np.ndarray] = None) -> Tuple[float, float, Dict[str, Any]]:
    """Run2 / paper method: fit the tail histogram over DeltaPhi in [0, fit_range] (0.3), validate in [fit_range, dphi_cut]
    (0.3-0.5), and take the QCD yield of the SR as the fitted function at DeltaPhi = dphi_cut (the number of QCD events
    above the cut). The error is the fit covariance propagated to that point.

    fit_cfg: fit_range (default 0.3), p0_max, p2_max, optional p1_bounds, function ("exp_const" | "exp": p2 fixed to 0).
    """
    x, T = tail_from_spectrum(h_dphi, edges, dphi_cut)
    info: Dict[str, Any] = {"fit_range": None, "params": None, "x": x, "tail": T}
    if T[0] <= 0:
        return 0.0, 0.0, info
    fit_hi = float(fit_cfg.get("fit_range", 0.3))
    sel = x <= fit_hi + 1e-9
    if sel.sum() < 4:
        return 0.0, 0.0, info
    p2_max = 0.0 if fit_cfg.get("function", "exp_const") == "exp" else float(fit_cfg["p2_max"])
    p, cov = fit_exp_const(x[sel], T[sel], float(fit_cfg["p0_max"]), p2_max, fit_cfg.get("p1_bounds", DEFAULT_P1_BOUNDS))
    f = _model(p, np.array([dphi_cut]))[0]
    e = np.exp(p[1] * dphi_cut)
    grad = np.array([e, p[0] * dphi_cut * e, 1.0])
    err = float(np.sqrt(max(grad @ cov @ grad, 0.0)))
    ok = sel & (T > 0)
    info.update({"fit_range": fit_hi, "params": p.tolist(), "cov": cov.tolist(),
                 "chi2": float(np.sum((T[ok] - _model(p, x[ok])) ** 2 / T[ok])), "ndf": int(max(sel.sum() - 3, 1))})
    val = (x > fit_hi + 1e-9) & (x < dphi_cut - 1e-9) & (T > 0)     # validation range; T(dphi_cut) = 0 by construction
    info["chi2_val"] = float(np.sum((T[val] - _model(p, x[val])) ** 2 / T[val]))
    info["n_val"] = int(val.sum())
    return float(f), err, info


# --------------------------------------------------------------------------------------
# 2D subtraction and per-region estimate
# --------------------------------------------------------------------------------------

def subtract_mc(data2d: np.ndarray, data_var2d: np.ndarray, mc_sum2d: np.ndarray, mc_var2d: np.ndarray,
                zero_fraction: float = 0.01) -> Tuple[np.ndarray, np.ndarray]:
    """QCD2D = data - MC; zero bins with QCD fraction <= zero_fraction, clip negatives to 0."""
    qcd = data2d - mc_sum2d
    var = data_var2d + mc_var2d
    denom = qcd + mc_sum2d
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(denom != 0, np.abs(qcd / denom), 0.0)
    kill = (frac <= zero_fraction) | (qcd <= 0)
    qcd = np.where(kill, 0.0, qcd)
    var = np.where(kill, 0.0, var)
    return qcd, var


def blind_above_cut(data2d: np.ndarray, data_var2d: np.ndarray, dphi_edges: np.ndarray, dphi_cut: float
                    ) -> Tuple[np.ndarray, np.ndarray]:
    """Zero the data in the DeltaPhi >= cut bins (the signal region: blinded, and not accessible for QCD).

    The fit only uses DeltaPhi < cut, so this never changes the estimate; it keeps SR data out of the cache and plots.
    """
    above = np.asarray(dphi_edges)[:-1] >= dphi_cut - 1e-9
    d, v = data2d.copy(), data_var2d.copy()
    d[above, :] = 0.0
    v[above, :] = 0.0
    return d, v


def estimate_region_from_2d(data2d, data_var2d, mc_sum2d, mc_var2d, dphi_edges, qcd_cfg
                            ) -> Dict[str, Any]:
    """From the (dphi x variable) 2D histograms to the QCD yield in the dphi > cut region per variable bin."""
    data2d, data_var2d = blind_above_cut(data2d, data_var2d, np.asarray(dphi_edges), float(qcd_cfg["dphi_cut"]))
    qcd2d, var2d = subtract_mc(data2d, data_var2d, mc_sum2d, mc_var2d, qcd_cfg.get("zero_fraction", 0.01))
    nvar = qcd2d.shape[1]
    values = np.zeros(nvar)
    errors = np.zeros(nvar)
    infos = []
    for j in range(nvar):
        _fn = extrapolate_bin_tail if qcd_cfg.get("method", "tail") == "tail" else extrapolate_bin
        y, e, info = _fn(qcd2d[:, j], np.asarray(dphi_edges), float(qcd_cfg["dphi_cut"]), qcd_cfg["fit"], var2d[:, j])
        values[j], errors[j] = y, e
        infos.append(info)
    return {"values": values, "variances": errors ** 2, "qcd2d": qcd2d, "qcd_var2d": var2d, "fit_info": infos}


# --------------------------------------------------------------------------------------
# Filling from EVENTSELECTION.root
# --------------------------------------------------------------------------------------

def region_without_dphi(region_cfg: Dict[str, Any], name: str):
    """A Region built from region_cfg with the DeltaPhi cut removed."""
    from .regions import Region
    cfg = dict(region_cfg)
    cfg["cuts"] = {k: v for k, v in region_cfg.get("cuts", {}).items() if k != "DeltaPhi"}
    return Region(name, cfg)


def _variable_branch(var: str) -> str:
    try:
        from .plotting import _value_branch
        return _value_branch(var)
    except Exception:  # pragma: no cover
        return var


def fill_file_2d(path: Path, regions: Dict[str, Any], variables: Dict[str, str],
                 var_edges: Dict[str, np.ndarray], dphi_edges: np.ndarray, is_data: bool,
                 scale: float, weight_branch: str = "full_event_weight", step_size: str = "200 MB"
                 ) -> Dict[str, Tuple[np.ndarray, np.ndarray]]:
    """Fill {region: (H, sumw2)} 2D (dphi x var) from one EVENTSELECTION.root, chunk by chunk."""
    import awkward as ak
    import uproot

    out = {r: (np.zeros((len(dphi_edges) - 1, len(var_edges[r]) - 1)),
               np.zeros((len(dphi_edges) - 1, len(var_edges[r]) - 1))) for r in regions}
    with uproot.open(str(path)) as f:
        if "Events" not in f:
            logging.warning("QCD: no Events tree in %s", path.name)
            return out
        tree = f["Events"]
        names = [str(k) for k in tree.keys()
                 if not str(k).startswith(("weight_", "GenModel_"))]
        for chunk in tree.iterate(filter_name=names, step_size=step_size, library="np"):
            chunk = {k: v for k, v in chunk.items() if isinstance(v, np.ndarray) and v.ndim == 1 and v.dtype != object}
            events = ak.Array(chunk)
            dphi = np.asarray(chunk["dPhi_jetMET"], dtype=float)
            w = (np.ones(len(dphi)) if is_data
                 else np.asarray(chunk.get(weight_branch, np.ones(len(dphi))), dtype=float) * scale)
            for rname, region in regions.items():
                mask = np.asarray(region.apply_cuts(events, objects={}), dtype=bool)
                vb = _variable_branch(variables[rname])
                if vb not in chunk:
                    logging.warning("QCD: branch %s missing in %s", vb, path.name)
                    continue
                vals = np.asarray(chunk[vb], dtype=float)
                m = mask & (dphi >= 0) & (dphi <= dphi_edges[-1] + 1e-9) & (vals >= var_edges[rname][0])
                hi = var_edges[rname][-1]
                v = np.where(vals[m] >= hi, np.nextafter(hi, -np.inf), vals[m])
                h, _, _ = np.histogram2d(dphi[m], v, bins=[dphi_edges, var_edges[rname]], weights=w[m])
                h2, _, _ = np.histogram2d(dphi[m], v, bins=[dphi_edges, var_edges[rname]], weights=w[m] ** 2)
                out[rname] = (out[rname][0] + h, out[rname][1] + h2)
    return out


def _read_wte(path: Path) -> float:
    import uproot
    with uproot.open(str(path)) as f:
        for key in ("weighted_total_events", "weighted_total_events;1"):
            if key in f:
                return float(f[key].values()[0])
    return 0.0


def run_estimation(input_folder: str, plot_manager, regions_cfg: Dict[str, Any], qcd_cfg: Dict[str, Any],
                   cross_sections: Dict[str, float], luminosity: float,
                   regions: Optional[Sequence[str]] = None) -> Dict[str, Dict[str, Any]]:
    """Run the full estimate for every configured region. Returns {region: result dict + 'edges'}."""
    from .plotting import _find_xsec

    dphi_edges = np.asarray(qcd_cfg.get("dphi_edges") or DEFAULT_DPHI_EDGES, dtype=float)
    targets = [r for r in qcd_cfg["regions"] if regions is None or r in regions]
    exclude = set(qcd_cfg.get("exclude_mc_groups", ["QCD"]))

    region_objs, variables, var_edges = {}, {}, {}
    for r in targets:
        region_objs[r] = region_without_dphi(regions_cfg[r], r)
        variables[r] = qcd_cfg["regions"][r]["variable"]
        edges = plot_manager._build_bins_from_config(variables[r])
        if edges is None:
            raise ValueError(f"No binning for variable {variables[r]} in plotting.yaml variable_bins")
        var_edges[r] = np.asarray(edges, dtype=float)

    shapes = {r: (len(dphi_edges) - 1, len(var_edges[r]) - 1) for r in targets}
    data = {r: [np.zeros(shapes[r]), np.zeros(shapes[r])] for r in targets}
    mc = {r: [np.zeros(shapes[r]), np.zeros(shapes[r])] for r in targets}

    for label, patterns in plot_manager.process_groups.items():
        if label in exclude:
            continue
        for path in plot_manager._resolve_group_files(input_folder, patterns):
            if path.suffix != ".root":
                continue
            stem = path.stem.replace("_EVENTSELECTION", "")
            xsec = _find_xsec(path.stem, cross_sections) or _find_xsec(stem, cross_sections) or _find_xsec(path.name, cross_sections)
            wte = _read_wte(path)
            scale = (luminosity * xsec * 1000.0) / wte if xsec is not None and wte > 0 else (luminosity / wte if wte > 0 else 1.0)
            res = fill_file_2d(path, region_objs, variables, var_edges, dphi_edges, False, scale)
            for r, (h, h2) in res.items():
                mc[r][0] += h
                mc[r][1] += h2
            logging.info("[QCD][%s] %s xsec=%s", label, path.name, xsec)

    raw = plot_manager.config.get("process_groups", {})
    for label, patterns in plot_manager.data_groups.items():
        region_patterns = (raw.get(label, {}) or {}).get("regions", [])
        sub = {r: o for r, o in region_objs.items() if not region_patterns or any(p in r for p in region_patterns)}
        if not sub:
            continue
        for path in plot_manager._resolve_group_files(input_folder, patterns):
            if path.suffix != ".root":
                continue
            res = fill_file_2d(path, sub, variables, var_edges, dphi_edges, True, 1.0)
            for r, (h, h2) in res.items():
                data[r][0] += h
                data[r][1] += h2
            logging.info("[QCD][Data:%s] %s", label, path.name)

    results = {}
    for r in targets:
        res = estimate_region_from_2d(data[r][0], data[r][1], mc[r][0], mc[r][1], dphi_edges, qcd_cfg)
        _d, _dv = blind_above_cut(data[r][0], data[r][1], dphi_edges, float(qcd_cfg["dphi_cut"]))
        res["raw2d"] = {"data": _d, "data_var": _dv, "mc": mc[r][0], "mc_var": mc[r][1]}
        res["edges"] = var_edges[r]
        res["variable"] = variables[r]
        res["dphi_edges"] = dphi_edges
        results[r] = res
        logging.info("[QCD] %s (%s): yields=%s", r, variables[r], np.round(res["values"], 3).tolist())
    return results


# --------------------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------------------

def region_file_stem(region: str) -> Tuple[str, str]:
    """('1b:CR_Wmunu') -> ('1b', 'Wmunu'), matching plotting.py/combine_inputs naming."""
    from .combine_inputs import region_dir_from_role
    category, role = region.split(":")
    return category, region_dir_from_role(role)


def write_qcd_histograms(results: Dict[str, Dict[str, Any]], output_dir: str, key: str = "QCD") -> List[str]:
    """Write one qcd_<cat>_<region_dir>_<variable>.root per region with a weighted TH1 named `key`."""
    from .combine_inputs import write_hist
    import uproot
    out_paths = []
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    for region, res in results.items():
        cat, rdir = region_file_stem(region)
        path = Path(output_dir) / f"qcd_{cat}_{rdir}_{res['variable']}.root"
        with uproot.recreate(str(path)) as f:
            write_hist(f, key, res["values"], res["edges"], res["variances"])
        out_paths.append(str(path))
    return out_paths


def inject_into_region_file(region_root_dir: str, region: str, variable: str, values: np.ndarray,
                            edges: np.ndarray, variances: np.ndarray, key: str = "QCD",
                            add_to_total_bkg: bool = True) -> Optional[str]:
    """Add (or replace) the data-driven `key` histogram in an existing hist_<cat>_<region>_<var>_log.root.

    If the file already carries `key` (e.g. the QCD MC group) its contribution to TotalBkg is replaced.
    Returns the file path, or None if the region file does not exist.
    """
    import uproot
    from .combine_inputs import read_hist, region_hist_path, write_hist

    cat, rdir = region_file_stem(region)
    path = region_hist_path(region_root_dir, cat, rdir, variable)
    if not path.exists():
        logging.warning("QCD: region file %s not found, skipping injection", path)
        return None

    with uproot.open(str(path)) as f:
        stored = {}
        for k in {kk.split(";")[0] for kk in f.keys()}:
            try:
                stored[k] = read_hist(f, k)
            except Exception:
                logging.debug("QCD: could not read %s from %s", k, path.name)
    if "TotalBkg" in stored:
        tv, te, tvar = stored["TotalBkg"]
        if len(tv) != len(values):
            raise ValueError(f"{path.name}: TotalBkg has {len(tv)} bins, QCD estimate has {len(values)}")
        if add_to_total_bkg:
            if key in stored:
                tv = tv - stored[key][0]
                if tvar is not None and stored[key][2] is not None:
                    tvar = tvar - stored[key][2]
            tv = tv + values
            if tvar is not None:
                tvar = tvar + variances
            stored["TotalBkg"] = (tv, te, tvar)
    stored[key] = (np.asarray(values, float), np.asarray(edges, float), np.asarray(variances, float))
    with uproot.recreate(str(path)) as f:
        for k, (v, e, var) in stored.items():
            write_hist(f, k, v, e, var)
    return str(path)


def save_2d(results: Dict[str, Dict[str, Any]], path: str) -> str:
    """Cache the filled 2D histograms (npz) so the fit can be redone without re-reading the inputs."""
    arrays = {}
    for r, res in results.items():
        for k, v in res["raw2d"].items():
            arrays[f"{r}|{k}"] = v
        arrays[f"{r}|var_edges"] = res["edges"]
        arrays[f"{r}|dphi_edges"] = res["dphi_edges"]
        arrays[f"{r}|variable"] = np.array(res["variable"])
    np.savez_compressed(path, **arrays)
    return path


def estimate_from_saved_2d(path: str, qcd_cfg: Dict[str, Any], regions: Optional[Sequence[str]] = None
                           ) -> Dict[str, Dict[str, Any]]:
    """Redo subtraction + fits from a save_2d cache."""
    z = np.load(path, allow_pickle=False)
    names = sorted({k.split("|")[0] for k in z.files})
    results = {}
    for r in names:
        if regions is not None and r not in regions:
            continue
        res = estimate_region_from_2d(z[f"{r}|data"], z[f"{r}|data_var"], z[f"{r}|mc"], z[f"{r}|mc_var"],
                                      z[f"{r}|dphi_edges"], qcd_cfg)
        res["raw2d"] = {k: z[f"{r}|{k}"] for k in ("data", "data_var", "mc", "mc_var")}
        res["raw2d"]["data"], res["raw2d"]["data_var"] = blind_above_cut(
            res["raw2d"]["data"], res["raw2d"]["data_var"], z[f"{r}|dphi_edges"], float(qcd_cfg["dphi_cut"]))
        res["edges"] = z[f"{r}|var_edges"]
        res["dphi_edges"] = z[f"{r}|dphi_edges"]
        res["variable"] = str(z[f"{r}|variable"])
        results[r] = res
    return results


# --------------------------------------------------------------------------------------
# Fit diagnostics (Run2 "QCD CR" fit plots)
# --------------------------------------------------------------------------------------

_VARIABLE_LATEX = {"costheta_star": r"$|\cos\theta^{*}|$", "Recoil": "Recoil", "MET_pt": r"$p_{T}^{miss}$"}
_VARIABLE_UNIT = {"Recoil": " GeV", "MET_pt": " GeV"}


def plot_fits(results: Dict[str, Dict[str, Any]], output_dir: str, qcd_cfg: Dict[str, Any],
              lumi: Optional[float] = None, formats: Sequence[str] = ("png", "pdf")) -> List[str]:
    """One plot per region and variable bin (plus one for the sum of all bins): the QCD CR points with the fit.

    method "tail" (default, the paper figure): y = QCD events of the CR above each DeltaPhi threshold, black = points used
    in the fit (DeltaPhi <= fit_range), magenta = validation points (fit_range to dphi_cut), red = fit (solid in the fit range,
    dashed beyond), green = +-1 sigma band from the fit covariance, blue dashed line = dphi_cut; the yield is the fit at the cut.
    method "spectrum": the same for the DeltaPhi spectrum itself.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mplhep as hep

    method = qcd_cfg.get("method", "tail")
    fit_fn = extrapolate_bin_tail if method == "tail" else extrapolate_bin
    written: List[str] = []
    cut = float(qcd_cfg["dphi_cut"])
    xmax_plot = 1.0
    _rc_backup = matplotlib.rcParams.copy()
    plt.style.use(hep.style.CMS)
    for region, res in results.items():
        cat, rdir = region_file_stem(region)
        out_dir = Path(output_dir) / f"{cat}_{rdir}"
        out_dir.mkdir(parents=True, exist_ok=True)
        edges = np.asarray(res["dphi_edges"])
        centres = 0.5 * (edges[:-1] + edges[1:])
        vedges = np.asarray(res["edges"])
        var_label = _VARIABLE_LATEX.get(res["variable"], res["variable"])
        unit = _VARIABLE_UNIT.get(res["variable"], "")
        items = []   # (tag, h spectrum, var, info, yield, yield_err, title, extra line)
        for j, info_j in enumerate(res["fit_info"]):
            items.append((f"bin{j + 1}", res["qcd2d"][:, j], res["qcd_var2d"][:, j], info_j,
                          res["values"][j], float(np.sqrt(res["variances"][j])),
                          f"{region}\n{var_label} $\\in$ [{vedges[j]:g}, {vedges[j + 1]:g}){unit}", None))
        # all variable bins summed: one fit to the total (Run2 "allBins"), cross-check of the per-bin sum
        h_all, v_all = res["qcd2d"].sum(axis=1), res["qcd_var2d"].sum(axis=1)
        fit_all = dict(qcd_cfg["fit"])
        if "p2_max_total" in fit_all:
            fit_all["p2_max"] = fit_all["p2_max_total"]
        y_all, e_all, info_all = fit_fn(h_all, edges, cut, fit_all, v_all)
        sum_bins = f"$\\Sigma$ per-bin fits\n= {res['values'].sum():.1f} $\\pm$ {np.sqrt(res['variances'].sum()):.1f}"
        items.append(("allBins", h_all, v_all, info_all, y_all, e_all,
                      f"{region}\n{var_label} [{vedges[0]:g}, {vedges[-1]:g}]{unit}", sum_bins))
        for tag, h, var, info, y_val, y_err, title, extra in items:
            fig, ax = plt.subplots(figsize=(10, 10))
            if method == "tail":
                px, ph = tail_from_spectrum(h, edges, cut)
                pe = np.sqrt(ph)                      # TH1 default error of a histogram filled without errors (Run2)
                pm = (px < cut - 1e-9) & (ph > 0)
            else:
                px, ph, pe = centres, h, np.sqrt(np.clip(var, 0, None))
                pm = (edges[1:] <= cut + 1e-9) & (h > 0)   # above the cut is the (blinded) SR
            if info.get("params") is None:
                ax.text(0.5, 0.5, "no QCD in this bin", transform=ax.transAxes, ha="center")
            else:
                p = np.asarray(info["params"]); cov = np.asarray(info["cov"]); hi = info["fit_range"]
                used = px <= hi + 1e-9
                ax.errorbar(px[pm & used], ph[pm & used], yerr=pe[pm & used], fmt="o", color="k", ms=6, label="Used for fit")
                ax.errorbar(px[pm & ~used], ph[pm & ~used], yerr=pe[pm & ~used], fmt="o", color="magenta", ms=6,
                            label="Validation" if method == "tail" else "All points")
                x = np.linspace(0.0, xmax_plot, 400)
                f = _model(p, x)
                g = np.stack([np.exp(p[1] * x), p[0] * x * np.exp(p[1] * x), np.ones_like(x)])
                sig = np.sqrt(np.clip(np.einsum("ik,ij,jk->k", g, cov, g), 0, None))
                ax.fill_between(x, np.clip(f - sig, 1e-3, None), f + sig, color="#90ee90", alpha=0.8, label=r"$\pm1\sigma$")
                inr = x <= hi
                ax.plot(x[inr], f[inr], "r-", lw=2, label="Fit")
                ax.plot(x[~inr], f[~inr], "r--", lw=2, label="Fit function")
                if "chi2" in info:
                    ax.text(0.97, 0.60, rf"$\chi^2$/ndf = {info['chi2']:.2f}/{info['ndf']}", transform=ax.transAxes,
                            fontsize=24, ha="right", va="top")
                ax.text(0.97, 0.52, f"yield ($\\Delta\\phi>{cut}$)\n= {y_val:.1f} $\\pm$ {y_err:.1f}",
                        transform=ax.transAxes, fontsize=24, ha="right", va="top")
                lines = [extra] if extra else []
                if lines:
                    ax.text(0.97, 0.38, "\n".join(lines), transform=ax.transAxes, fontsize=24, ha="right", va="top")
            ax.axvline(cut, color="b", ls="--", lw=1.5)
            _xf = lambda x: x / xmax_plot   # data x -> axes fraction (xlim is [0, xmax_plot])
            ax.text(_xf(cut) - 0.015, 0.80, f"QCD CR\n($\\Delta\\phi<{cut}$)", transform=ax.transAxes,
                    ha="right", va="center", color="b", fontsize=24)
            ax.text(_xf(cut) + 0.015, 0.80, f"SR\n($\\Delta\\phi>{cut}$)", transform=ax.transAxes,
                    ha="left", va="center", color="b", fontsize=24)
            ax.set_yscale("log")
            pos = ph[pm]
            ax.set_ylim(max(0.1 * (pos.min() if pos.size else 1.0), 1e-2), 20 * (pos.max() if pos.size else 10.0))
            ax.set_xlim(0, xmax_plot)
            ax.set_xlabel(r"min($\Delta\phi$(jet, $\vec{p}_T^{miss}$))")
            ax.set_ylabel("Events")
            ax.text(0.04, 0.96, title, transform=ax.transAxes, fontsize=22, fontweight="bold", va="top")
            hep.cms.label(llabel="Work in progress", data=True, lumi=lumi, com=13.6, loc=0, ax=ax)
            ax.legend(loc="upper right", fontsize=18, frameon=False)
            for fmt in formats:
                path = out_dir / f"qcd_fit_{cat}_{rdir}_{res['variable']}_{tag}.{fmt}"
                fig.savefig(path, dpi=130, bbox_inches="tight")
                written.append(str(path))
            plt.close(fig)
    matplotlib.rcParams.update(_rc_backup)
    return written
