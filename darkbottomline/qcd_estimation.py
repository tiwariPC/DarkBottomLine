"""
Data-driven QCD estimate by extrapolation in min DeltaPhi(jet, MET).

Default method "tail" (per region, per bin of the region's fit variable):
  1. Fill a 2D histogram (min DeltaPhi x fit variable) for data and for every MC background group
     (the QCD MC group is not subtracted), applying the region cuts WITHOUT the DeltaPhi cut. The QCD CR is DeltaPhi < dphi_cut.
  2. QCD2D = data - sum(MC) in the QCD CR. If |sum(QCD)/sum(data)| <= zero_fraction over the whole region, every bin is set to 0;
     then every bin <= 0 is set to 0.
  3. Tail histogram of each variable bin: bin i = QCD events above the upper edge of bin i (total minus running sum), drawn at the
     bin centres. ROOT fit of p0*exp(p1*x)+p2 (Poisson likelihood, p0 in [0, 2e4], p2 in [0, 0.1], p1 free) over DeltaPhi in
     [0, 0.5 / 0.4 / 0.3 for a tail maximum <= 10 / < 50 / else]; the all-variable-bins fit uses 0.4 / 0.325 and p2 <= 0.5.
  4. Yield = hint.IntegralAndError(FindBin(0.5), FindBin(3.14)) of the fitted function / confidence-band histogram: the plain sum of the
     fitted-function bin contents (no bin width), error = quadrature sum of the per-bin band errors.
  The ROOT fit is reproduced bin by bin by scripts/tests against the reference scripts (bbdm_analysis/qcd_estimation).

Other methods: "tail_at_cut" (numpy fit of the same tail, yield = fitted tail at dphi_cut) and "spectrum" (fit of the DeltaPhi
spectrum itself, summed above the cut). Sample-name handling uses the framework's pattern matching (no str.strip('.root')).
There is no HEM handling (2018 only).
"""

import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .regions import DPHI_CUT_KEYS, min_dphi_jet_recoil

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
    """Method "tail_at_cut": fit the tail histogram over DeltaPhi in [0, fit_range] (0.3), validate in [fit_range, dphi_cut]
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
# Default method: tail histogram, ROOT fit, yield from the fitted function (reference scripts: bbdm_analysis/qcd_estimation)
# --------------------------------------------------------------------------------------

def _root_module():
    """PyROOT, configured quietly. The method is a ROOT fit (Minuit2, option "LFRS") with a ROOT confidence band."""
    try:
        import ROOT
    except ImportError as exc:   # pragma: no cover - environment without ROOT
        raise RuntimeError("qcd.method 'tail' needs PyROOT (the fit is a ROOT TF1 fit)") from exc
    ROOT.gROOT.SetBatch(True)
    ROOT.TH1.AddDirectory(False)
    ROOT.gErrorIgnoreLevel = ROOT.kError
    return ROOT


def qcd_cr_2d(data2d: np.ndarray, mc_sum2d: np.ndarray, dphi_edges: np.ndarray, dphi_cut: float,
               zero_fraction: float = 0.01) -> np.ndarray:
    """QCD 2D histogram of the QCD CR as built in the reference step2: data - sum(MC), restricted to the QCD CR (DeltaPhi < cut).

    If |sum(QCD)/sum(data)| <= 1% over the whole histogram, every bin is set to 0 (one decision per region, not per bin);
    then every bin with content <= 0 is set to 0.
    """
    cr = np.asarray(dphi_edges)[1:] <= dphi_cut + 1e-9
    d = np.where(cr[:, None], data2d, 0.0)
    m = np.where(cr[:, None], mc_sum2d, 0.0)
    q = d - m
    tot = float(d.sum())
    frac = float(q.sum()) / tot if tot != 0 else 0.0
    if abs(frac) <= zero_fraction:
        q = np.zeros_like(q)
    return np.where(q <= 0.0, 0.0, q)


def cumulative_tail(q_dphi: np.ndarray) -> np.ndarray:
    """Tail histogram (qcdDphiCTS): bin i = (all QCD events of the variable bin) - (running sum through bin i)."""
    return q_dphi.sum() - np.cumsum(q_dphi)


def fit_tail_root(tail: np.ndarray, dphi_edges: np.ndarray, mode: str = "bin", p2_max: float = 0.1,
                  p0_max: float = 2.0e4, fit_range: Optional[float] = None, dphi_cut: float = 0.5) -> Dict[str, Any]:
    """The fit of one tail histogram (ROOT), exactly as in step3_fitQCD_binwise_allCRs.py (mode "bin") or
    step3_fitQCD_total_allCRs.py (mode "total").

    function p0*exp(p1*x)+p2 with p0 in [0, p0_max], p2 in [0, p2_max] and p1 free; binned Poisson likelihood ("LFRS") over
    [0, fit range]; the confidence band of the fit is filled in a histogram with the DeltaPhi binning and the yield is
    hint.IntegralAndError(FindBin(0.5), FindBin(3.14)): the plain sum of the fitted-function bin contents (no bin width),
    error = quadrature sum of the per-bin band errors. Fit range, "bin": 0.5 / 0.4 / 0.3 for a tail maximum <= 10 / < 50 / else;
    "total": 0.4 for a maximum < 40 else 0.325 (fit of the histogram restricted to the bins below the range).
    fit_range: a number fixes the upper edge of the fit (and the start of the validation range, up to dphi_cut) instead of the rule
    above. The points between the fit range and dphi_cut are the validation points: info["chi2_val"], info["ndf_val"].
    """
    from array import array

    ROOT = _root_module()
    edges = np.asarray(dphi_edges, dtype=float)
    n = len(edges) - 1
    out: Dict[str, Any] = {"fit_range": None, "params": None, "tail": np.asarray(tail, dtype=float),
                           "x": 0.5 * (edges[:-1] + edges[1:]), "yield": 0.0, "error": 0.0, "mode": mode}
    h = ROOT.TH1F("qcd_tail_tail", "qcd_tail_tail", n, array("d", edges))
    for i, v in enumerate(tail):
        h.SetBinContent(i + 1, float(v))
    h.Sumw2()
    hmax = h.GetMaximum()
    if mode == "total":
        fit_hi = float(fit_range) if fit_range is not None else (0.4 if hmax < 40 else 0.325)
        bins_in_use = [e for e in edges if e < fit_hi]
        to_fit = ROOT.TH1F("qcd_tail_tofit", "qcd_tail_tofit", len(bins_in_use) - 1, array("d", bins_in_use))
        for i in range(1, len(bins_in_use) + 1):
            to_fit.SetBinContent(i, h.GetBinContent(i))
        empty = to_fit.Integral() <= 0
    else:
        fit_hi = float(fit_range) if fit_range is not None else (0.5 if hmax <= 10 else (0.4 if hmax < 50 else 0.3))
        bins_in_use = [e for e in edges if e <= fit_hi]
        to_fit = h
        probe = ROOT.TH1F("qcd_tail_probe", "qcd_tail_probe", len(bins_in_use) - 1, array("d", bins_in_use))
        for i in range(1, len(bins_in_use) + 1):
            probe.SetBinContent(i, h.GetBinContent(i))
        empty = probe.Integral() <= 0
    if empty:
        return out
    f = ROOT.TF1("qcd_tail_f", "[0]*exp([1]*x)+[2]", 0, fit_hi)
    f.SetParLimits(0, 0.0, p0_max)
    f.SetParLimits(2, 0.0, p2_max)
    res = to_fit.Fit(f, "LFRSQ", "", 0, fit_hi)
    hint = ROOT.TH1D("qcd_tail_hint", "qcd_tail_hint", n, array("d", edges))
    ROOT.TVirtualFitter.GetFitter().GetConfidenceIntervals(hint)
    err = array("d", [0.0])
    integral = hint.IntegralAndError(hint.FindBin(0.5), hint.FindBin(3.14), err)
    cov = np.zeros((3, 3))
    try:
        cm = res.GetCovarianceMatrix()
        for a in range(3):
            for b in range(3):
                cov[a, b] = cm[a][b]
    except Exception:   # pragma: no cover
        pass
    xc = out["x"]
    val = (xc > fit_hi) & (xc < dphi_cut) & (out["tail"] > 0)
    fv = np.array([f.Eval(v) for v in xc[val]])
    chi_val = float(np.sum((out["tail"][val] - fv) ** 2 / np.clip(out["tail"][val], 1.0, None))) if val.any() else 0.0
    out.update({"chi2_val": chi_val, "ndf_val": int(val.sum())})
    out.update({"fit_range": fit_hi, "params": [f.GetParameter(i) for i in range(3)],
                "param_errors": [f.GetParError(i) for i in range(3)], "cov": cov.tolist(),
                "chi2": float(f.GetChisquare()), "ndf": int(f.GetNDF()),
                "yield": float(integral), "error": float(err[0]),
                "hint": np.array([hint.GetBinContent(i + 1) for i in range(n)]),
                "hint_err": np.array([hint.GetBinError(i + 1) for i in range(n)])})
    return out


# --------------------------------------------------------------------------------------
# Binning-independent method: fit of the DeltaPhi spectrum as a density, yield = its integral above the cut
# --------------------------------------------------------------------------------------

def _density_bin_integrals(p: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Integral over [lo, hi] of f(x) = p0*exp(p1*x) + p2 (events per unit DeltaPhi)."""
    p0, p1, p2 = p
    if abs(p1) < 1e-9:
        return p0 * (hi - lo) + p2 * (hi - lo)
    return p0 / p1 * (np.exp(p1 * hi) - np.exp(p1 * lo)) + p2 * (hi - lo)


def _fit_exp_profiled(L: np.ndarray, H: np.ndarray, N: np.ndarray, p1_bounds: Sequence[float]) -> Tuple[float, float]:
    """Poisson fit of the density p0*exp(p1*x) (x measured from the fit window's lower edge) to counts N in bins [L, H]. For fixed p1 the
    likelihood is maximal at p0 = sum N / sum I_i(p1) (I_i = integral of exp(p1*x) over bin i), so only p1 is minimised: a grid over the
    bounds, then a bounded scalar search around the best grid point. Returns (p0, p1)."""
    from scipy.optimize import minimize_scalar

    def integ(k):
        return (np.exp(k * H) - np.exp(k * L)) / k

    tot = float(N.sum())

    def nll_k(k):
        I = integ(k)
        mu = np.clip(tot / I.sum() * I, 1e-12, None)
        return float(np.sum(mu - N * np.log(mu)))

    k_lo, k_hi = float(p1_bounds[0]), float(p1_bounds[1])
    grid = -np.geomspace(-k_hi, -k_lo, 200)[::-1]          # k_lo ... k_hi (both negative), log-spaced in |k|
    vals = [nll_k(k) for k in grid]
    i = int(np.argmin(vals))
    a_, b_ = grid[max(i - 1, 0)], grid[min(i + 1, len(grid) - 1)]
    r = minimize_scalar(nll_k, bounds=(min(a_, b_), max(a_, b_)), method="bounded", options={"xatol": 1e-8})
    k = float(r.x) if r.fun <= vals[i] else float(grid[i])
    return tot / float(integ(k).sum()), k


def fit_spectrum_density(n: np.ndarray, edges: np.ndarray, fit_hi: float, dphi_cut: float, p0_max: float = 1.0e9,
                         function: str = "exp_const", p1_bounds: Sequence[float] = (-100.0, -1e-3),
                         p2_max: Optional[float] = None, top: float = 3.14, fit_lo: float = 0.0) -> Dict[str, Any]:
    """Poisson fit of the QCD events per DeltaPhi bin n (QCD CR bins in [fit_lo, fit_hi]) with the density f(x) = p0*exp(p1*x) + p2,
    the expected content of a bin being the integral of f over the bin, so the result does not depend on the binning. The yield is
    the integral of f from dphi_cut to `top`; its error propagates the fit covariance (g^T C g).

    function "exp": p2 = 0, fitted with p0 profiled analytically (_fit_exp_profiled: a one-dimensional minimisation, robust). The
    three-parameter L-BFGS-B fit used before stopped short of the minimum on the Run 3 CR spectra (-ln L 50-400 above it, yield
    1.5x too high). "exp_const": L-BFGS-B, also started from the profiled exponential fit. The fit works with x measured from fit_lo
    (p0 = density at the window's lower edge, a well-scaled starting point); the returned params / cov are converted to the x = 0
    convention (p0*exp(p1*x) + p2). p2_max None: the floor is bounded by the lowest density seen in the fitted bins (events per unit
    DeltaPhi). Returns {"yield", "error", "params" (None for an empty histogram), "cov", "fit_range", "fit_lo", "chi2", "ndf", ...}.
    """
    from scipy.optimize import minimize

    edges = np.asarray(edges, dtype=float)
    lo, hi = edges[:-1], edges[1:]
    w = hi - lo
    sel = (hi <= fit_hi + 1e-9) & (lo >= fit_lo - 1e-9)
    nn = np.clip(np.asarray(n, dtype=float), 0.0, None)
    out: Dict[str, Any] = {"yield": 0.0, "error": 0.0, "params": None, "fit_range": fit_hi, "fit_lo": fit_lo, "edges": edges, "counts": nn}
    if sel.sum() < 3 or nn[sel].sum() <= 0:
        return out
    x0 = float(fit_lo)
    dens = nn[sel] / w[sel]
    pos = dens[dens > 0]
    p2_cap = 0.0 if function == "exp" else (float(pos.min()) if p2_max is None else float(p2_max))
    bounds = [(0.0, p0_max), (float(p1_bounds[0]), float(p1_bounds[1])), (0.0, p2_cap)]
    L, H, N = lo[sel] - x0, hi[sel] - x0, nn[sel]

    def nll(q):
        mu = np.clip(_density_bin_integrals(q, L, H), 1e-12, None)
        return float(np.sum(mu - N * np.log(mu)))

    p0e, p1e = _fit_exp_profiled(L, H, N, p1_bounds)
    p = np.array([min(p0e, p0_max), p1e, 0.0])
    if function != "exp":
        best = None
        starts = [p.copy(), np.array([p[0], p[1], 0.5 * p2_cap])]
        starts += [np.array([min(float(dens[:3].mean()), p0_max), p1, f2 * p2_cap]) for p1 in (-3.0, -8.0, -20.0) for f2 in (0.0, 0.5)]
        for init in starts:
            res = minimize(nll, init, method="L-BFGS-B", bounds=bounds)
            if best is None or res.fun < best.fun:
                best = res
        if best.fun < nll(p):
            p = np.asarray(best.x, dtype=float)
    free = [i for i in range(3) if not (np.isclose(p[i], bounds[i][0], atol=1e-9) or np.isclose(p[i], bounds[i][1], atol=1e-9 * max(1.0, abs(bounds[i][1]))))]
    if function == "exp" and 2 in free:
        free.remove(2)
    cov = np.zeros((3, 3))
    if free:
        steps = np.maximum(np.abs(p) * 1e-4, 1e-7)

        def f_free(qv):
            full = p.copy(); full[free] = qv
            return nll(full)

        Hs = _numerical_hessian(f_free, p[free], steps[free])
        try:
            cf = np.linalg.pinv(Hs); cf = 0.5 * (cf + cf.T)
            for a_, i in enumerate(free):
                for b_, j in enumerate(free):
                    cov[i, j] = cf[a_, b_]
        except np.linalg.LinAlgError:
            pass
    # back to the x = 0 convention: p0 -> p0*exp(-p1*x0), with the Jacobian applied to the covariance
    if x0 != 0.0:
        s = np.exp(-p[1] * x0)
        J = np.array([[s, -x0 * p[0] * s, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
        cov = J @ cov @ J.T
        p = np.array([p[0] * s, p[1], p[2]])
        L, H = L + x0, H + x0
    a, b = float(dphi_cut), float(top)
    Y = float(_density_bin_integrals(p, np.array([a]), np.array([b]))[0])
    e1 = (np.exp(p[1] * b) - np.exp(p[1] * a)) / p[1] if abs(p[1]) > 1e-9 else (b - a)
    d1 = p[0] * ((b * np.exp(p[1] * b) - a * np.exp(p[1] * a)) / p[1] - (np.exp(p[1] * b) - np.exp(p[1] * a)) / p[1] ** 2) if abs(p[1]) > 1e-9 else 0.0
    g = np.array([e1, d1, b - a])
    mu = _density_bin_integrals(p, L, H)
    ok = mu > 0
    out.update({"yield": Y, "error": float(np.sqrt(max(g @ cov @ g, 0.0))), "params": p.tolist(), "cov": cov.tolist(),
                "chi2": float(np.sum((N[ok] - mu[ok]) ** 2 / mu[ok])), "ndf": int(max(sel.sum() - len(free), 1))})
    return out


def estimate_region_spectrum_cr(data2d: np.ndarray, data_var2d: np.ndarray, mc_sum2d: np.ndarray, mc_var2d: np.ndarray,
                                dphi_edges: np.ndarray, qcd_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Binning-independent estimate: QCD CR = data - MC (zeroed as a whole if <= zero_fraction, negative bins clipped), one density
    fit per variable bin of the DeltaPhi spectrum over [spectrum_fit_min, spectrum_fit_range], yield = integral above dphi_cut."""
    edges = np.asarray(dphi_edges, dtype=float)
    cut = float(qcd_cfg["dphi_cut"])
    q2d = qcd_cr_2d(data2d, mc_sum2d, edges, cut, float(qcd_cfg.get("zero_fraction", 0.01)))
    cr = (edges[1:] <= cut + 1e-9)[:, None]
    var2d = np.where(q2d > 0, np.where(cr, data_var2d + mc_var2d, 0.0), 0.0)
    fc = qcd_cfg["fit"]
    nvar = q2d.shape[1]
    values, errors, infos = np.zeros(nvar), np.zeros(nvar), []
    for j in range(nvar):
        info = fit_spectrum_density(q2d[:, j], edges, float(fc.get("spectrum_fit_range", 0.5)), cut,
                                    float(fc.get("p0_max_density", 1.0e9)), fc.get("spectrum_function", fc.get("function", "exp_const")),
                                    fc.get("spectrum_p1_bounds", (-100.0, -1e-3)), fc.get("p2_max_density"),
                                    fit_lo=float(fc.get("spectrum_fit_min", 0.0)))
        values[j], errors[j] = info["yield"], info["error"]
        infos.append(info)
    return {"values": values, "variances": errors ** 2, "qcd2d": q2d, "qcd_var2d": var2d, "fit_info": infos}


def _tail_fit_range(fit_cfg: Dict[str, Any]) -> Optional[float]:
    """fit.tail_fit_range: "auto" (null) = the range follows the tail maximum (0.5 / 0.4 / 0.3 per variable bin; 0.4 / 0.325 for all bins),
    a number = the same fit upper edge everywhere (the validation range is then the points from there to dphi_cut)."""
    v = fit_cfg.get("tail_fit_range", "auto")
    return None if v is None or str(v).lower() == "auto" else float(v)


def estimate_region_tail(data2d: np.ndarray, data_var2d: np.ndarray, mc_sum2d: np.ndarray, mc_var2d: np.ndarray,
                         dphi_edges: np.ndarray, qcd_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Estimate of one region: QCD CR (DeltaPhi < cut) 2D histogram, tail per variable bin, ROOT fit, yield = sum of the
    fitted function over the bins DeltaPhi >= 0.5 (see fit_tail_root)."""
    edges = np.asarray(dphi_edges, dtype=float)
    cut = float(qcd_cfg["dphi_cut"])
    q2d = qcd_cr_2d(data2d, mc_sum2d, edges, cut, float(qcd_cfg.get("zero_fraction", 0.01)))
    cr = (edges[1:] <= cut + 1e-9)[:, None]
    var2d = np.where(q2d > 0, np.where(cr, data_var2d + mc_var2d, 0.0), 0.0)
    fc = qcd_cfg["fit"]
    nvar = q2d.shape[1]
    values, errors, infos = np.zeros(nvar), np.zeros(nvar), []
    for j in range(nvar):
        info = fit_tail_root(cumulative_tail(q2d[:, j]), edges, "bin", float(fc.get("p2_max", 0.1)), float(fc.get("p0_max", 2.0e4)),
                             _tail_fit_range(fc), cut)
        values[j], errors[j] = info["yield"], info["error"]
        infos.append(info)
    return {"values": values, "variances": errors ** 2, "qcd2d": q2d, "qcd_var2d": var2d, "fit_info": infos}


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


def estimate_region_from_2d(data2d, data_var2d, mc_sum2d, mc_var2d, dphi_edges, qcd_cfg,
                            qcdmc2d: Optional[np.ndarray] = None, qcdmc_var2d: Optional[np.ndarray] = None
                            ) -> Dict[str, Any]:
    """From the (dphi x variable) 2D histograms to the QCD yield in the dphi > cut region per variable bin.

    Hybrid (qcdmc2d given, config qcd.mc_hybrid): the QCD MC (full DeltaPhi range) is treated as part of the MC. The CR residual
    data - (all MC incl. the QCD MC) is extrapolated with the configured method, and the QCD MC above the cut is added bin by bin:
        QCD(dphi > cut) = extrapolation(data - MC - QCD MC) + QCD MC(dphi > cut)
    qcd.mc_hybrid_uncertainty is the relative uncertainty of the QCD MC piece (added in quadrature to its statistical one).
    """
    if qcdmc2d is None:
        return _estimate_region_core(data2d, data_var2d, mc_sum2d, mc_var2d, dphi_edges, qcd_cfg)
    edges = np.asarray(dphi_edges, dtype=float)
    cut = float(qcd_cfg["dphi_cut"])
    cr = (edges[1:] <= cut + 1e-9)[:, None]
    qv = np.zeros_like(qcdmc2d) if qcdmc_var2d is None else qcdmc_var2d
    res = _estimate_region_core(data2d, data_var2d, mc_sum2d + np.where(cr, qcdmc2d, 0.0), mc_var2d + np.where(cr, qv, 0.0),
                                edges, qcd_cfg)
    above = qcdmc2d[~cr[:, 0], :].sum(axis=0)
    above_var = qv[~cr[:, 0], :].sum(axis=0) + (float(qcd_cfg.get("mc_hybrid_uncertainty", 0.5)) * above) ** 2
    res["extrapolated"] = res["values"].copy()
    res["qcd_mc_above_cut"] = above
    res["values"] = res["values"] + above
    res["variances"] = res["variances"] + above_var
    return res


def _estimate_region_core(data2d, data_var2d, mc_sum2d, mc_var2d, dphi_edges, qcd_cfg
                          ) -> Dict[str, Any]:
    """The configured extrapolation (method tail / tail_at_cut / spectrum / spectrum_cr) of data - MC in the QCD CR."""
    data2d, data_var2d = blind_above_cut(data2d, data_var2d, np.asarray(dphi_edges), float(qcd_cfg["dphi_cut"]))
    if qcd_cfg.get("method", "tail") == "spectrum_cr":
        return estimate_region_spectrum_cr(data2d, data_var2d, mc_sum2d, mc_var2d, dphi_edges, qcd_cfg)
    if qcd_cfg.get("method", "tail") == "tail":
        return estimate_region_tail(data2d, data_var2d, mc_sum2d, mc_var2d, dphi_edges, qcd_cfg)
    qcd2d, var2d = subtract_mc(data2d, data_var2d, mc_sum2d, mc_var2d, qcd_cfg.get("zero_fraction", 0.01))
    nvar = qcd2d.shape[1]
    values = np.zeros(nvar)
    errors = np.zeros(nvar)
    infos = []
    for j in range(nvar):
        _fn = extrapolate_bin_tail if qcd_cfg.get("method", "tail") == "tail_at_cut" else extrapolate_bin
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
    cfg["cuts"] = {k: v for k, v in region_cfg.get("cuts", {}).items() if k not in DPHI_CUT_KEYS}
    return Region(name, cfg)


def qcd_region_config(regions_cfg: Dict[str, Any], region: str, qcd_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """The QCD CR definition of a physics region: the region named by `qcd.regions[region].qcd_region` (e.g. 1b:CR_QCDWmunu), or the
    physics region itself when none is named / defined (the QCD CR is then the same selection with the DeltaPhi cut dropped).

    The named QCD region must have the same selection as the physics region apart from the DeltaPhi cut (checked; a mismatch raises).
    """
    name = (qcd_cfg.get("regions", {}).get(region, {}) or {}).get("qcd_region")
    if not name or name not in regions_cfg:
        return regions_cfg[region]
    strip = lambda cfg: {k: v for k, v in cfg.get("cuts", {}).items() if k not in DPHI_CUT_KEYS}
    phys, qcd = regions_cfg[region], regions_cfg[name]
    if strip(phys) != strip(qcd) or phys.get("trigger") != qcd.get("trigger"):
        raise ValueError(f"QCD region {name} differs from {region} by more than the DeltaPhi cut")
    return qcd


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
        for arr in tree.iterate(filter_name=names, step_size=step_size, library="ak"):
            chunk = {k: ak.to_numpy(arr[k]) for k in arr.fields if arr[k].ndim == 1 and str(ak.type(arr[k]).content) != "string"}
            events = ak.Array(chunk)
            # min DeltaPhi(jet, MET + leptons), the variable of the region cut DeltaPhi (all jets: the jagged jet_phi branch)
            dphi = min_dphi_jet_recoil(events if "jet_phi" not in arr.fields else ak.with_field(events, arr["jet_phi"], "jet_phi"))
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
        region_objs[r] = region_without_dphi(qcd_region_config(regions_cfg, r, qcd_cfg), r)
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

    qcdmc = None
    if qcd_cfg.get("mc_hybrid", False):
        qcdmc = fill_mc_group_2d(input_folder, plot_manager, regions_cfg, qcd_cfg, cross_sections, luminosity,
                                 qcd_cfg.get("mc_hybrid_group", "QCD"), regions)
    results = {}
    for r in targets:
        res = estimate_region_from_2d(data[r][0], data[r][1], mc[r][0], mc[r][1], dphi_edges, qcd_cfg,
                                      None if qcdmc is None else qcdmc[r]["h"], None if qcdmc is None else qcdmc[r]["h2"])
        _d, _dv = blind_above_cut(data[r][0], data[r][1], dphi_edges, float(qcd_cfg["dphi_cut"]))
        res["raw2d"] = {"data": _d, "data_var": _dv, "mc": mc[r][0], "mc_var": mc[r][1]}
        if qcdmc is not None:
            res["raw2d"]["qcdmc"], res["raw2d"]["qcdmc_var"] = qcdmc[r]["h"], qcdmc[r]["h2"]
        res["edges"] = var_edges[r]
        res["variable"] = variables[r]
        res["dphi_edges"] = dphi_edges
        results[r] = res
        logging.info("[QCD] %s (%s): yields=%s", r, variables[r], np.round(res["values"], 3).tolist())
    return results


def fill_mc_group_2d(input_folder: str, plot_manager, regions_cfg: Dict[str, Any], qcd_cfg: Dict[str, Any],
                     cross_sections: Dict[str, float], luminosity: float, group: str = "QCD",
                     regions: Optional[Sequence[str]] = None) -> Dict[str, Dict[str, Any]]:
    """The (DeltaPhi x variable) 2D histogram of ONE MC process group (default the QCD MC) per region, filled with the region cuts
    without the DeltaPhi cut, over the full DeltaPhi range: {region: {"h", "h2", "dphi_edges", "var_edges", "variable"}}.
    Used for closure tests of the estimate (the QCD MC above the cut is the truth)."""
    from .plotting import _find_xsec

    dphi_edges = np.asarray(qcd_cfg.get("dphi_edges") or DEFAULT_DPHI_EDGES, dtype=float)
    targets = [r for r in qcd_cfg["regions"] if regions is None or r in regions]
    region_objs, variables, var_edges = {}, {}, {}
    for r in targets:
        region_objs[r] = region_without_dphi(qcd_region_config(regions_cfg, r, qcd_cfg), r)
        variables[r] = qcd_cfg["regions"][r]["variable"]
        var_edges[r] = np.asarray(plot_manager._build_bins_from_config(variables[r]), dtype=float)
    out = {r: {"h": np.zeros((len(dphi_edges) - 1, len(var_edges[r]) - 1)), "h2": None, "dphi_edges": dphi_edges,
               "var_edges": var_edges[r], "variable": variables[r]} for r in targets}
    for r in targets:
        out[r]["h2"] = np.zeros_like(out[r]["h"])
    for path in plot_manager._resolve_group_files(input_folder, plot_manager.process_groups[group]):
        if path.suffix != ".root":
            continue
        stem = path.stem.replace("_EVENTSELECTION", "")
        xsec = _find_xsec(path.stem, cross_sections) or _find_xsec(stem, cross_sections) or _find_xsec(path.name, cross_sections)
        wte = _read_wte(path)
        scale = (luminosity * xsec * 1000.0) / wte if xsec is not None and wte > 0 else (luminosity / wte if wte > 0 else 1.0)
        for r, (h, h2) in fill_file_2d(path, region_objs, variables, var_edges, dphi_edges, False, scale).items():
            out[r]["h"] += h
            out[r]["h2"] += h2
    return out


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
        hybrid = bool(qcd_cfg.get("mc_hybrid", False)) and f"{r}|qcdmc" in z.files
        if qcd_cfg.get("mc_hybrid", False) and not hybrid:
            logging.warning("[QCD] mc_hybrid is on but the cache has no QCD MC for %s: plain estimate", r)
        res = estimate_region_from_2d(z[f"{r}|data"], z[f"{r}|data_var"], z[f"{r}|mc"], z[f"{r}|mc_var"],
                                      z[f"{r}|dphi_edges"], qcd_cfg,
                                      z[f"{r}|qcdmc"] if hybrid else None, z[f"{r}|qcdmc_var"] if hybrid else None)
        res["raw2d"] = {k: z[f"{r}|{k}"] for k in ("data", "data_var", "mc", "mc_var") + (("qcdmc", "qcdmc_var") if hybrid else ())}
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

    method "tail_at_cut" (fit value at the cut): y = QCD events of the CR above each DeltaPhi threshold, black = points used
    in the fit (DeltaPhi <= fit_range), magenta = validation points (fit_range to dphi_cut), red = fit (solid in the fit range,
    dashed beyond), green = +-1 sigma band from the fit covariance, blue dashed line = dphi_cut; the yield is the fit at the cut.
    method "spectrum": the same for the DeltaPhi spectrum itself.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mplhep as hep

    method = qcd_cfg.get("method", "tail")
    if method == "tail":
        return _plot_fits_tail(results, output_dir, qcd_cfg, lumi, formats)
    if method == "spectrum_cr":
        return _plot_fits_spectrum_cr(results, output_dir, qcd_cfg, lumi, formats)
    fit_fn = extrapolate_bin_tail if method == "tail_at_cut" else extrapolate_bin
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
            if method == "tail_at_cut":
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
                            label="Validation" if method == "tail_at_cut" else "All points")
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
                ax.text(0.97, 0.455, f"yield ($\\Delta\\phi>{cut}$)\n= {y_val:.1f} $\\pm$ {y_err:.1f}",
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


def _plot_fits_tail(results: Dict[str, Dict[str, Any]], output_dir: str, qcd_cfg: Dict[str, Any],
                    lumi: Optional[float] = None, formats: Sequence[str] = ("png", "pdf")) -> List[str]:
    """Fit plots (Overlay_binned_fitted_* style): the tail histogram (QCD CR events above each DeltaPhi value, drawn at the bin
    centres) with the points used in the fit (black, bin centres up to the fit range), the remaining points (magenta), the ROOT fit
    (solid in the fit range, dashed beyond) and the ROOT confidence band (green). One plot per variable bin plus the all-bins fit
    (step3_fitQCD_total: own fit range and p2 limit)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mplhep as hep

    written: List[str] = []
    cut = float(qcd_cfg["dphi_cut"])
    fc = qcd_cfg["fit"]
    _rc_backup = matplotlib.rcParams.copy()
    plt.style.use(hep.style.CMS)
    for region, res in results.items():
        cat, rdir = region_file_stem(region)
        out_dir = Path(output_dir) / f"{cat}_{rdir}"
        out_dir.mkdir(parents=True, exist_ok=True)
        edges = np.asarray(res["dphi_edges"])
        vedges = np.asarray(res["edges"])
        var_label = _VARIABLE_LATEX.get(res["variable"], res["variable"])
        unit = _VARIABLE_UNIT.get(res["variable"], "")
        items = []
        for j, info_j in enumerate(res["fit_info"]):
            items.append((f"bin{j + 1}", info_j, f"{region}\n{var_label} $\\in$ [{vedges[j]:g}, {vedges[j + 1]:g}){unit}", None))
        q_all = res["qcd2d"].sum(axis=1)
        info_all = fit_tail_root(cumulative_tail(q_all), edges, "total", float(fc.get("p2_max_total", 0.5)), float(fc.get("p0_max_total", 1.0e7)), _tail_fit_range(fc), cut)
        sum_bins = f"$\\Sigma$ per-bin fits\n= {res['values'].sum():.1f} $\\pm$ {np.sqrt(res['variances'].sum()):.1f}"
        items.append(("allBins", info_all, f"{region}\n{var_label} [{vedges[0]:g}, {vedges[-1]:g}]{unit}", sum_bins))
        for tag, info, title, extra in items:
            fig, ax = plt.subplots(figsize=(10, 10))
            px, ph = info["x"], info["tail"]
            cmax = None   # highest curve / band value in the text area (right part of the plot)
            pm = (ph > 1e-6 * max(float(ph.max()), 1.0)) & (px < 1.0)   # the running-sum subtraction leaves ~1e-12 residues above the cut
            if info.get("params") is None:
                ax.text(0.5, 0.5, "no QCD in this bin", transform=ax.transAxes, ha="center")
                pos = ph[pm]
            else:
                p = np.asarray(info["params"]); hi = info["fit_range"]
                pe = np.sqrt(np.clip(ph, 0, None))
                used = px <= hi
                ax.errorbar(px[pm & used], ph[pm & used], yerr=pe[pm & used], fmt="o", color="k", ms=6, label="Used for fit")
                ax.errorbar(px[pm & ~used], ph[pm & ~used], yerr=pe[pm & ~used], fmt="o", color="magenta", ms=6, label="All points")
                x = np.linspace(0.0, 1.0, 400)
                f = _model(p, x)
                bm = px < 1.0
                right = (x >= 0.55)
                cmax = max(float(f[right].max()), float((info["hint"] + info["hint_err"])[(px >= 0.55) & bm].max()))
                ax.fill_between(px[bm], np.clip(info["hint"][bm] - info["hint_err"][bm], 1e-3, None),
                                info["hint"][bm] + info["hint_err"][bm], color="#90ee90", alpha=0.8, label="Confidence band")
                inr = x <= hi
                ax.plot(x[inr], f[inr], "r-", lw=2, label="Fit")
                ax.plot(x[~inr], f[~inr], "r--", lw=2, label="Fit function")
                ax.text(0.97, 0.725, rf"$\chi^2$/ndf = {info['chi2']:.2f}/{info['ndf']}" + "\n"
                        + f"p0 = {p[0]:.2f} $\\pm$ {info['param_errors'][0]:.2f}\n"
                        + f"p1 = {p[1]:.2f} $\\pm$ {info['param_errors'][1]:.2f}\n"
                        + f"p2 = {p[2]:.2f} $\\pm$ {info['param_errors'][2]:.2f}"
                        + (f"\n$\\chi^2_{{val}}$/n = {info['chi2_val']:.1f}/{info['ndf_val']}" if info.get("ndf_val") else ""),
                        transform=ax.transAxes, fontsize=20, ha="right", va="top")
                ax.text(0.97, 0.455, f"yield ($\\Delta\\phi>{cut}$)\n= {info['yield']:.1f} $\\pm$ {info['error']:.1f}",
                        transform=ax.transAxes, fontsize=22, ha="right", va="top")
                if extra:
                    ax.text(0.97, 0.345, extra, transform=ax.transAxes, fontsize=22, ha="right", va="top")
                pos = ph[pm]
            ax.axvline(cut, color="b", ls=":", lw=1.5)
            ax.text(cut - 0.015, 0.80, f"QCD CR\n($\\Delta\\phi<{cut}$)", transform=ax.transAxes, ha="right", va="center", color="b", fontsize=22)
            ax.text(cut + 0.015, 0.80, f"Analysis\n($\\Delta\\phi>{cut}$)", transform=ax.transAxes, ha="left", va="center", color="b", fontsize=22)
            ax.set_yscale("log")
            ymin = max(0.3 * (pos.min() if pos.size else 1.0), 1e-2)
            if cmax is None:
                ymax = 20 * (pos.max() if pos.size else 10.0)
            else:   # headroom: the fit curve and band right of 0.55 stay in the lower third, the legend and the text above
                ymax = max(ymin * (max(cmax, 10 * ymin) / ymin) ** (1 / 0.32), 30 * (pos.max() if pos.size else 10.0))
            ax.set_ylim(ymin, ymax)
            ax.set_xlim(0, 1.0)
            ax.set_xlabel(r"min($\Delta\phi$(jet, $\vec{p}_T^{miss}$))")
            ax.set_ylabel("Events above $\\Delta\\phi$")
            ax.text(0.04, 0.96, title, transform=ax.transAxes, fontsize=22, fontweight="bold", va="top")
            hep.cms.label(llabel="Work in progress", data=True, lumi=lumi, com=13.6, loc=0, ax=ax)
            ax.legend(loc="upper right", fontsize=16, frameon=False, bbox_to_anchor=(1.0, 1.0))
            for fmt in formats:
                path = out_dir / f"qcd_fit_{cat}_{rdir}_{res['variable']}_{tag}.{fmt}"
                fig.savefig(path, dpi=130, bbox_inches="tight")
                written.append(str(path))
            plt.close(fig)
    matplotlib.rcParams.update(_rc_backup)
    return written


def _plot_fits_spectrum_cr(results: Dict[str, Dict[str, Any]], output_dir: str, qcd_cfg: Dict[str, Any],
                           lumi: Optional[float] = None, formats: Sequence[str] = ("png", "pdf")) -> List[str]:
    """Fit plots of method "spectrum_cr": the QCD CR events per unit DeltaPhi (QCD = data - MC) with the density fit, its +-1 sigma band
    from the covariance, and the yield = integral of the fit above the cut. One plot per variable bin plus the all-bins fit."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mplhep as hep

    written: List[str] = []
    cut = float(qcd_cfg["dphi_cut"])
    fc = qcd_cfg["fit"]
    fit_hi = float(fc.get("spectrum_fit_range", 0.5))
    fit_lo = float(fc.get("spectrum_fit_min", 0.0))
    _rc_backup = matplotlib.rcParams.copy()
    plt.style.use(hep.style.CMS)
    for region, res in results.items():
        cat, rdir = region_file_stem(region)
        out_dir = Path(output_dir) / f"{cat}_{rdir}"
        out_dir.mkdir(parents=True, exist_ok=True)
        edges = np.asarray(res["dphi_edges"]); centres = 0.5 * (edges[:-1] + edges[1:]); w = np.diff(edges)
        vedges = np.asarray(res["edges"])
        var_label = _VARIABLE_LATEX.get(res["variable"], res["variable"])
        unit = _VARIABLE_UNIT.get(res["variable"], "")
        items = [(f"bin{j + 1}", res["fit_info"][j], res["qcd2d"][:, j],
                  f"{region}\n{var_label} $\\in$ [{vedges[j]:g}, {vedges[j + 1]:g}){unit}", None) for j in range(len(res["fit_info"]))]
        q_all = res["qcd2d"].sum(axis=1)
        info_all = fit_spectrum_density(q_all, edges, fit_hi, cut, float(fc.get("p0_max_density", 1.0e9)),
                                        fc.get("spectrum_function", fc.get("function", "exp_const")),
                                        fc.get("spectrum_p1_bounds", (-100.0, -1e-3)), fc.get("p2_max_density"), fit_lo=fit_lo)
        extra = f"$\\Sigma$ per-bin fits\n= {res['values'].sum():.1f} $\\pm$ {np.sqrt(res['variances'].sum()):.1f}"
        items.append(("allBins", info_all, q_all, f"{region}\n{var_label} [{vedges[0]:g}, {vedges[-1]:g}]{unit}", extra))
        for tag, info, q, title, ex in items:
            fig, ax = plt.subplots(figsize=(10, 10))
            dens = q / w
            pm = (edges[1:] <= cut + 1e-9) & (q > 0)
            cmax = None
            if info.get("params") is None:
                ax.text(0.5, 0.5, "no QCD in this bin", transform=ax.transAxes, ha="center")
            else:
                p = np.asarray(info["params"]); cov = np.asarray(info["cov"])
                used = pm & (edges[1:] <= fit_hi + 1e-9) & (edges[:-1] >= fit_lo - 1e-9)
                below = pm & (edges[:-1] < fit_lo - 1e-9)
                ax.errorbar(centres[used], dens[used], yerr=np.sqrt(q[used]) / w[used], fmt="o", color="k", ms=6, label="Used for fit")
                if below.any():
                    ax.errorbar(centres[below], dens[below], yerr=np.sqrt(q[below]) / w[below], fmt="o", color="grey", mfc="none", ms=6,
                                label=f"Not fitted ($\\Delta\\phi<{fit_lo:g}$)")
                val = pm & ~used & ~below
                if val.any():
                    ax.errorbar(centres[val], dens[val], yerr=np.sqrt(q[val]) / w[val], fmt="o", color="magenta", ms=6, label="Validation")
                x = np.linspace(0.0, 1.0, 400)
                f = _model(p, x)
                g = np.stack([np.exp(p[1] * x), p[0] * x * np.exp(p[1] * x), np.ones_like(x)])
                sig = np.sqrt(np.clip(np.einsum("ik,ij,jk->k", g, cov, g), 0, None))
                ax.fill_between(x, np.clip(f - sig, 1e-3, None), f + sig, color="#90ee90", alpha=0.8, label=r"$\pm1\sigma$")
                inr = (x <= fit_hi) & (x >= fit_lo)
                ax.plot(x[inr], f[inr], "r-", lw=2, label="Fit")
                ax.plot(x[x > fit_hi], f[x > fit_hi], "r--", lw=2, label="Fit function")
                if fit_lo > 0:
                    ax.plot(x[x < fit_lo], f[x < fit_lo], "r--", lw=2)
                cmax = float((f + sig)[x >= 0.55].max())
                ax.text(0.97, 0.725, rf"$\chi^2$/ndf = {info['chi2']:.2f}/{info['ndf']}" + "\n"
                        + f"p0 = {p[0]:.3g}, p1 = {p[1]:.2f}, p2 = {p[2]:.3g}", transform=ax.transAxes, fontsize=20, ha="right", va="top")
                ax.text(0.97, 0.52, f"yield ($\\Delta\\phi>{cut}$)\n= {info['yield']:.1f} $\\pm$ {info['error']:.1f}",
                        transform=ax.transAxes, fontsize=22, ha="right", va="top")
                if ex:
                    ax.text(0.97, 0.40, ex, transform=ax.transAxes, fontsize=22, ha="right", va="top")
            ax.axvline(cut, color="b", ls=":", lw=1.5)
            ax.text(cut - 0.015, 0.80, f"QCD CR\n($\\Delta\\phi<{cut}$)", transform=ax.transAxes, ha="right", va="center", color="b", fontsize=22)
            ax.text(cut + 0.015, 0.80, f"Analysis\n($\\Delta\\phi>{cut}$)", transform=ax.transAxes, ha="left", va="center", color="b", fontsize=22)
            ax.set_yscale("log")
            pos = dens[pm]
            ymin = max(0.3 * (pos.min() if pos.size else 1.0), 1e-2)
            ymax = 20 * (pos.max() if pos.size else 10.0) if cmax is None else max(ymin * (max(cmax, 10 * ymin) / ymin) ** (1 / 0.32), 30 * (pos.max() if pos.size else 10.0))
            ax.set_ylim(ymin, ymax); ax.set_xlim(0, 1.0)
            ax.set_xlabel(r"min($\Delta\phi$(jet, $\vec{p}_T^{miss}$))")
            ax.set_ylabel("QCD events / unit $\\Delta\\phi$")
            ax.text(0.04, 0.96, title, transform=ax.transAxes, fontsize=22, fontweight="bold", va="top")
            hep.cms.label(llabel="Work in progress", data=True, lumi=lumi, com=13.6, loc=0, ax=ax)
            ax.legend(loc="upper right", fontsize=16, frameon=False, bbox_to_anchor=(1.0, 1.0))
            for fmt in formats:
                path = out_dir / f"qcd_fit_{cat}_{rdir}_{res['variable']}_{tag}.{fmt}"
                fig.savefig(path, dpi=130, bbox_inches="tight")
                written.append(str(path))
            plt.close(fig)
    matplotlib.rcParams.update(_rc_backup)
    return written
