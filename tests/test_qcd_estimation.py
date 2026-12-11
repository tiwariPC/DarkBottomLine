"""Tests for the data-driven QCD (DeltaPhi extrapolation) estimate."""
import numpy as np
import pytest
import uproot

from darkbottomline import qcd_estimation as qe

FIT_CFG = {"p0_max": 20000.0, "p2_max": 0.1, "ranges": [[10, 0.5], [50, 0.4], [None, 0.3]]}
QCD_CFG = {"dphi_cut": 0.5, "zero_fraction": 0.01, "method": "spectrum", "fit": FIT_CFG}
EDGES = qe.DEFAULT_DPHI_EDGES


def _shape(p0, p1, p2):
    x = 0.5 * (EDGES[:-1] + EDGES[1:])
    return p0 * np.exp(p1 * x) + p2


def test_dphi_edges_run2_binning():
    assert len(EDGES) == 126            # 125 bins: 124 x 0.025 + [3.10, 3.14]
    assert EDGES[0] == 0.0 and EDGES[-1] == pytest.approx(3.14)
    assert np.diff(EDGES)[:124] == pytest.approx(0.025)
    assert np.any(np.isclose(EDGES, 0.5, atol=1e-9))   # the DeltaPhi cut is a bin edge


def test_fit_recovers_exp_plus_const():
    shape = _shape(300.0, -12.0, 0.05)
    # exact (Asimov) counts: the likelihood minimum is the true parameters
    centres = 0.5 * (EDGES[:-1] + EDGES[1:])
    sel = EDGES[1:] <= 0.5
    p, cov = qe.fit_exp_const(centres[sel], shape[sel], 20000.0, 0.1)
    assert p[0] == pytest.approx(300.0, rel=0.05)
    assert p[1] == pytest.approx(-12.0, rel=0.05)
    assert np.all(np.diag(cov) >= 0)


def test_extrapolate_bin_yield_matches_truth():
    shape = _shape(3.0, -12.0, 0.05)        # hmax <= 10 -> fit range 0.5, so the constant floor is constrained
    y, e, info = qe.extrapolate_bin(shape, EDGES, 0.5, FIT_CFG)
    truth = shape[EDGES[:-1] >= 0.5 - 1e-9].sum()
    assert y == pytest.approx(truth, rel=0.05)
    assert e >= 0
    assert info["fit_range"] == 0.5


def test_empty_bin_gives_zero():
    y, e, _ = qe.extrapolate_bin(np.zeros(len(EDGES) - 1), EDGES, 0.5, FIT_CFG)
    assert (y, e) == (0.0, 0.0)


def test_subtract_zeroes_small_fraction_and_clips_negative():
    data = np.array([[100.0, 100.0, 50.0]])
    mc = np.array([[99.5, 60.0, 80.0]])          # QCD: 0.5 (0.5% -> zeroed), 40 (kept), -30 (clipped)
    z = np.zeros_like(data)
    qcd, var = qe.subtract_mc(data, data, mc, z, zero_fraction=0.01)
    assert qcd.tolist() == [[0.0, 40.0, 0.0]]
    assert var[0, 0] == 0.0 and var[0, 2] == 0.0 and var[0, 1] == pytest.approx(100.0)


def test_estimate_region_from_2d_shapes():
    nd, nv = len(EDGES) - 1, 3
    qcd_shape = _shape(3.0, -12.0, 0.02)   # hmax <= 10 -> fit range 0.5 (floor constrained); p2 * 3 below the p2_max cap
    mc = np.zeros((nd, nv))
    data = np.zeros((nd, nv))
    for j in range(nv):
        data[:, j] = qcd_shape * (j + 1)
    res = qe.estimate_region_from_2d(data, data, mc, np.zeros_like(mc), EDGES, QCD_CFG)
    assert res["values"].shape == (nv,)
    assert res["values"][2] == pytest.approx(3 * res["values"][0], rel=0.1)
    assert np.all(res["variances"] >= 0)


def test_region_without_dphi_drops_only_dphi():
    cfg = {"trigger": "met", "cuts": {"Njets": "<=2", "DeltaPhi": ">0.5", "Nleptons": "==0"}}
    region = qe.region_without_dphi(cfg, "1b:SR")
    assert set(region.cuts) == {"Njets", "Nleptons"}
    assert region.trigger == "met"


def test_region_file_stem():
    assert qe.region_file_stem("1b:SR") == ("1b", "SR")
    assert qe.region_file_stem("2b:CR_Topmunu") == ("2b", "Topmunu")


def test_inject_replaces_qcd_and_updates_total_bkg(tmp_path):
    edges = np.array([250.0, 300.0, 400.0, 550.0, 1000.0])
    path = tmp_path / "hist_1b_SR_Recoil_log.root"
    with uproot.recreate(str(path)) as f:
        f["ttbar"] = (np.array([1.0, 2.0, 3.0, 4.0]), edges)
        f["QCD"] = (np.array([10.0, 10.0, 10.0, 10.0]), edges)
        f["TotalBkg"] = (np.array([11.0, 12.0, 13.0, 14.0]), edges)
    vals = np.array([1.0, 1.0, 1.0, 1.0])
    out = qe.inject_into_region_file(str(tmp_path), "1b:SR", "Recoil", vals, edges, vals)
    assert out == str(path)
    with uproot.open(str(path)) as f:
        assert f["QCD"].values().tolist() == vals.tolist()
        assert f["TotalBkg"].values().tolist() == [2.0, 3.0, 4.0, 5.0]
        assert f["ttbar"].values().tolist() == [1.0, 2.0, 3.0, 4.0]


def test_inject_missing_file_returns_none(tmp_path):
    edges = np.array([0.0, 1.0])
    assert qe.inject_into_region_file(str(tmp_path), "1b:SR", "Recoil", np.ones(1), edges, np.ones(1)) is None


def test_qcd_config_regions_have_binning():
    import yaml
    from pathlib import Path
    root = Path(__file__).parent.parent / "configs"
    qcd = yaml.safe_load(open(root / "qcd.yaml"))["qcd"]
    regions = yaml.safe_load(open(root / "regions.yaml"))["regions"]
    bins = yaml.safe_load(open(root / "plotting.yaml"))["variable_bins"]
    for r, spec in qcd["regions"].items():
        assert r in regions, r
        assert spec["variable"] in bins, spec["variable"]


def test_combine_yaml_wires_qcd_as_data_driven_process():
    import yaml
    from pathlib import Path
    cfg = yaml.safe_load(open(Path(__file__).parent.parent / "configs" / "combine.yaml"))
    dc = cfg["datacard"]
    assert dc["processes"]["qcd"]["enabled"] is True
    assert dc["processes"]["qcd"]["plot_group_label"] == "QCD"
    syst = dc["systematics"]
    qcd_yaml = yaml.safe_load(open(Path(__file__).parent.parent / "configs" / "qcd.yaml"))["qcd"]
    # one lnN per SR on the data-driven QCD, kappa = 1 + qcd.norm_uncertainty of that SR; norm_qcd = the QCD MC of the CRs only
    for name, region in (("norm_qcd_SR1b", "1b:SR"), ("norm_qcd_SR2b", "2b:SR")):
        assert syst[name]["type"] == "lnN" and syst[name]["processes"] == ["qcd"] and syst[name]["regions"] == [region]
        assert syst[name]["value"] == pytest.approx(1.0 + qcd_yaml["norm_uncertainty"][region])
    assert syst["norm_qcd"]["type"] == "lnN" and syst["norm_qcd"]["processes"] == ["qcd"]
    assert not any(r.endswith("SR") for r in syst["norm_qcd"]["regions"])
    # data-driven: no MC-only nuisances on QCD
    for name, s in syst.items():
        if not name.startswith("norm_qcd"):
            assert "qcd" not in s.get("processes", []), name


def test_fill_file_2d_applies_region_cuts_without_dphi(tmp_path):
    n = 6
    branches = {
        "event": np.arange(n),
        "dPhi_jetRecoil": np.array([0.1, 0.1, 0.7, 2.0, 0.1, 0.1]),   # min DeltaPhi(jet, MET + leptons), the DeltaPhi cut variable
        "Recoil": np.array([260.0, 310.0, 260.0, 2000.0, 260.0, 260.0]),
        "n_jets": np.array([1, 1, 1, 1, 5, 1]),
        "full_event_weight": np.full(n, 2.0),
        "pass_met_trigger": np.array([1, 1, 1, 1, 1, 0]),
    }
    path = tmp_path / "sample_EVENTSELECTION.root"
    with uproot.recreate(str(path)) as f:
        f["Events"] = branches
    # Njets cut (n_jets branch) + trigger, DeltaPhi removed; events 4 (njets) and 5 (trigger) drop out
    cfg = {"trigger": "met", "cuts": {"Njets": "<=2", "DeltaPhi": ">0.5"}}
    region = qe.region_without_dphi(cfg, "1b:SR")
    var_edges = {"1b:SR": np.array([250.0, 300.0, 400.0, 1000.0])}
    dphi_edges = np.array([0.0, 0.5, 1.0, 3.14])
    out = qe.fill_file_2d(path, {"1b:SR": region}, {"1b:SR": "Recoil"}, var_edges, dphi_edges,
                          is_data=False, scale=0.5)
    h, h2 = out["1b:SR"]
    # kept: dphi 0.1/Recoil 260 -> (0,0); 0.1/310 -> (0,1); 0.7/260 -> (1,0); 2.0/2000 overflow -> (2,2); weight 2*0.5 = 1
    assert h.tolist() == [[1.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]
    assert h2.sum() == pytest.approx(4.0)


def test_plot_manager_swaps_qcd_row_for_estimate(tmp_path):
    from darkbottomline.plotting import PlotManager
    edges = np.array([250.0, 300.0, 400.0, 550.0, 1000.0])
    with uproot.recreate(str(tmp_path / "qcd_1b_SR_Recoil.root")) as f:
        qe_vals = np.array([5.0, 4.0, 3.0, 2.0])
        from darkbottomline.combine_inputs import write_hist
        write_hist(f, "QCD", qe_vals, edges, qe_vals)
    pm = PlotManager(config={"qcd_estimate_dir": str(tmp_path)})
    mc = np.ones(4)
    rows = [("ttbar", mc, mc), ("QCD", 100 * mc, mc)]
    out = dict((r[0], r) for r in pm._apply_qcd_estimate(rows, "1b:SR", "Recoil", edges))
    assert out["QCD"][1].tolist() == qe_vals.tolist()          # data-driven replaces the MC row
    assert "ttbar" in out
    # no estimate for this variable -> the QCD MC row is dropped, never mixed
    assert [r[0] for r in pm._apply_qcd_estimate(rows, "1b:SR", "MET_pt", edges)] == ["ttbar"]
    # no qcd dir configured -> untouched
    assert PlotManager(config={})._apply_qcd_estimate(rows, "1b:SR", "Recoil", edges) == rows


def test_plot_manager_qcd_estimate_only_in_listed_regions(tmp_path):
    """qcd_estimate_regions: the SR takes the DeltaPhi estimate, a region not listed (W CR) keeps the QCD MC for
    every variable; without the list a region with no estimate file loses its QCD row (the old behaviour)."""
    from darkbottomline.plotting import PlotManager
    from darkbottomline.combine_inputs import write_hist
    edges = np.array([250.0, 300.0, 400.0, 550.0, 1000.0])
    qe_vals = np.array([5.0, 4.0, 3.0, 2.0])
    with uproot.recreate(str(tmp_path / "qcd_1b_SR_Recoil.root")) as f:
        write_hist(f, "QCD", qe_vals, edges, qe_vals)
    mc = np.ones(4)
    rows = [("ttbar", mc, mc), ("QCD", 100 * mc, mc)]
    pm = PlotManager(config={"qcd_estimate_dir": str(tmp_path), "qcd_estimate_regions": ["1b:SR", "2b:SR"]})
    out = dict((r[0], r) for r in pm._apply_qcd_estimate(rows, "1b:SR", "Recoil", edges))
    assert out["QCD"][1].tolist() == qe_vals.tolist()
    assert [r[0] for r in pm._apply_qcd_estimate(rows, "1b:SR", "MET_pt", edges)] == ["ttbar"]   # listed: never mixed
    for var in ("Recoil", "mt"):
        assert pm._apply_qcd_estimate(rows, "1b:CR_Wmunu", var, edges) == rows                 # not listed: MC kept
    old = PlotManager(config={"qcd_estimate_dir": str(tmp_path)})
    assert [r[0] for r in old._apply_qcd_estimate(rows, "1b:CR_Wmunu", "Recoil", edges)] == ["ttbar"]
    # the "QCD (data-driven)" legend label follows the same rule
    assert pm._qcd_estimate_applies("1b:SR") and not pm._qcd_estimate_applies("1b:CR_Wmunu")
    assert old._qcd_estimate_applies("1b:CR_Wmunu") and not old._qcd_estimate_applies("event_selection")
    assert not PlotManager(config={})._qcd_estimate_applies("1b:SR")


def test_fit_never_grows_with_dphi():
    # a flat/rising low-statistics histogram must not give a growing exponential (old failure: yields ~1e15)
    n = np.zeros(len(EDGES) - 1)
    n[:20] = [0, 1, 0, 2, 0, 1, 3, 0, 1, 2, 4, 2, 5, 3, 6, 4, 7, 8, 6, 9]   # rises towards the fit edge
    y, e, info = qe.extrapolate_bin(n, EDGES, 0.5, FIT_CFG)
    assert info["params"][1] <= -1.0 + 1e-9
    assert y < 1e5


def test_data_above_dphi_cut_is_blinded_and_does_not_change_estimate():
    nd, nv = len(EDGES) - 1, 1
    shape = _shape(3.0, -12.0, 0.02)[:, None]
    z = np.zeros((nd, nv))
    above = EDGES[:-1] >= 0.5 - 1e-9
    spoiled = shape.copy()
    spoiled[above] += 1e4                       # wild "SR data" above the cut
    d, v = qe.blind_above_cut(spoiled, spoiled, EDGES, 0.5)
    assert d[above].sum() == 0 and v[above].sum() == 0
    assert d[~above].tolist() == spoiled[~above].tolist()
    a = qe.estimate_region_from_2d(shape, shape, z, z, EDGES, QCD_CFG)["values"]
    b = qe.estimate_region_from_2d(spoiled, spoiled, z, z, EDGES, QCD_CFG)["values"]
    assert a.tolist() == b.tolist()


# ---- tail_at_cut method ---------------------------------------------------------------
TAIL_FIT = {"p0_max": 20000.0, "p2_max": 0.1, "fit_range": 0.3}
QCD_CFG_TAIL = {"dphi_cut": 0.5, "zero_fraction": 0.01, "method": "tail_at_cut", "fit": TAIL_FIT}


def test_tail_counts_events_above_each_threshold_within_the_cr():
    h = np.zeros(len(EDGES) - 1)
    h[0], h[1], h[2], h[19] = 10.0, 5.0, 2.0, 1.0       # bins 0-0.025, ..., and 0.475-0.5 (last bin of the CR)
    h[30] = 99.0                                         # above the CR: ignored
    x, T = qe.tail_from_spectrum(h, EDGES, 0.5)
    assert x[0] == pytest.approx(0.025)
    assert T[0] == pytest.approx(8.0) and T[1] == pytest.approx(3.0) and T[2] == pytest.approx(1.0)
    assert T[19] == 0.0 and T[30] == 0.0                 # the tail ends at the CR boundary


def test_tail_fit_yield_is_the_fitted_tail_at_the_cut():
    # build a spectrum whose tail is exactly a0*exp(a1*x)+a2 on the upper bin edges, then recover the value at 0.5
    a = np.array([1000.0, -9.0, 0.05])
    xu = EDGES[1:]
    T = a[0] * np.exp(a[1] * xu) + a[2]
    T = np.where(xu <= 0.5 + 1e-9, T, 0.0)
    h = np.zeros(len(EDGES) - 1)
    tot = T[0]
    h[0] = 1000.0 - T[0] + 0.0                           # arbitrary first bin so that T[0] = sum of the rest
    h[1:] = -np.diff(T)                                  # differences give the spectrum above bin 0
    h[0] = 0.0
    y, e, info = qe.extrapolate_bin_tail(h, EDGES, 0.5, TAIL_FIT)
    assert y == pytest.approx(a[0] * np.exp(a[1] * 0.5) + a[2], rel=0.25)
    assert info["fit_range"] == 0.3 and info["n_val"] > 0 and e >= 0


def test_tail_method_ignores_data_above_the_cut():
    nd, nv = len(EDGES) - 1, 2
    shape = _shape(300.0, -12.0, 0.02)[:, None] * np.ones(nv)
    z = np.zeros((nd, nv))
    above = EDGES[:-1] >= 0.5 - 1e-9
    spoiled = shape.copy(); spoiled[above] += 1e4
    a = qe.estimate_region_from_2d(shape, shape, z, z, EDGES, QCD_CFG_TAIL)["values"]
    b = qe.estimate_region_from_2d(spoiled, spoiled, z, z, EDGES, QCD_CFG_TAIL)["values"]
    assert a.tolist() == b.tolist() and np.all(a >= 0)


# ---- default method "tail": tail histogram + ROOT fit, yield = sum of the fitted-function bins from 0.5 -----------------

def _tail_cfg():
    return {"dphi_cut": 0.5, "zero_fraction": 0.01, "method": "tail", "fit": {"p0_max": 2.0e4, "p2_max": 0.1, "p2_max_total": 0.5}}


def test_qcd_cr_2d_zeroes_the_whole_region_below_one_percent_and_clips():
    e = qe.DEFAULT_DPHI_EDGES
    data, mc = np.zeros((len(e) - 1, 2)), np.zeros((len(e) - 1, 2))
    data[:5, 0], mc[:5, 0] = [100, 100, 100, 100, 100], [99.5, 99.5, 99.5, 99.5, 101]   # 0.4% QCD in the region
    assert qe.qcd_cr_2d(data, mc, e, 0.5, 0.01).sum() == 0.0
    mc[:5, 0] = [50, 50, 50, 50, 120]                                                     # 38%: kept, negative bin clipped
    q = qe.qcd_cr_2d(data, mc, e, 0.5, 0.01)
    assert q[:4, 0].tolist() == [50, 50, 50, 50] and q[4, 0] == 0.0


def test_qcd_cr_2d_only_uses_the_qcd_cr():
    e = qe.DEFAULT_DPHI_EDGES
    data, mc = np.zeros((len(e) - 1, 1)), np.zeros((len(e) - 1, 1))
    data[:3, 0], mc[:3, 0], data[30, 0], mc[30, 0] = 10, 1, 500, 0       # a bin above the cut must be ignored
    q = qe.qcd_cr_2d(data, mc, e, 0.5, 0.01)
    assert q[30, 0] == 0.0 and q[:3, 0].tolist() == [9, 9, 9]


def test_cumulative_tail_is_events_above_each_bin():
    assert qe.cumulative_tail(np.array([4.0, 3.0, 2.0, 1.0])).tolist() == [6.0, 3.0, 1.0, 0.0]


def test_tail_fit_range_follows_the_tail_maximum_and_yield_is_the_plain_sum():
    pytest.importorskip("ROOT")
    e = qe.DEFAULT_DPHI_EDGES
    x = 0.5 * (e[:-1] + e[1:])
    for amp, rng in ((8.0, 0.5), (30.0, 0.4), (400.0, 0.3)):
        tail = np.where(x < 0.5, amp * np.exp(-3.0 * x) - amp * np.exp(-1.5), 0.0).clip(0)
        info = qe.fit_tail_root(tail, e, "bin", 0.1)
        assert info["fit_range"] == rng
        sel = x >= 0.5
        assert info["yield"] == pytest.approx(info["hint"][sel].sum(), rel=1e-9)
        assert info["error"] == pytest.approx(np.sqrt((info["hint_err"][sel] ** 2).sum()), rel=1e-9)
    assert qe.fit_tail_root(np.zeros(len(x)), e, "bin", 0.1)["yield"] == 0.0


def test_estimate_region_tail_is_the_default_and_empty_bins_give_zero():
    pytest.importorskip("ROOT")
    e = qe.DEFAULT_DPHI_EDGES
    nd = len(e) - 1
    x = 0.5 * (e[:-1] + e[1:])
    data = np.zeros((nd, 2)); mc = np.zeros((nd, 2))
    data[:20, 0] = 20 * np.exp(-3.0 * x[:20]) + 1.0
    cfg = _tail_cfg(); cfg.pop("method")
    res = qe.estimate_region_from_2d(data, data, mc, mc, e, cfg)
    assert res["values"][0] > 0 and res["values"][1] == 0.0
    assert res["variances"][0] > 0


# ---- one named QCD region per physics region ------------------------------------------------------------

def test_every_physics_region_has_a_named_qcd_region_with_reversed_dphi():
    import yaml
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    regions = yaml.safe_load(open(root / "configs/regions.yaml"))["regions"]
    qcd = yaml.safe_load(open(root / "configs/qcd.yaml"))["qcd"]["regions"]
    for phys, spec in qcd.items():
        name = spec["qcd_region"]
        assert name in regions and "QCD" in name.split(":")[1]
        cfg = qe.qcd_region_config(regions, phys, {"regions": qcd})
        assert cfg is regions[name]
        assert regions[name]["cuts"]["DeltaPhi"] == "<0.5" and regions[phys]["cuts"]["DeltaPhi"] == ">0.5"


def test_qcd_region_config_rejects_a_different_selection_and_falls_back():
    regions = {"1b:SR": {"trigger": "met", "cuts": {"A": "==1", "DeltaPhi": ">0.5"}},
               "1b:CR_QCDSR": {"trigger": "met", "cuts": {"A": "==2", "DeltaPhi": "<0.5"}}}
    with pytest.raises(ValueError):
        qe.qcd_region_config(regions, "1b:SR", {"regions": {"1b:SR": {"qcd_region": "1b:CR_QCDSR"}}})
    assert qe.qcd_region_config(regions, "1b:SR", {"regions": {"1b:SR": {}}}) is regions["1b:SR"]
    assert qe.qcd_region_config(regions, "1b:SR", {"regions": {"1b:SR": {"qcd_region": "1b:CR_missing"}}}) is regions["1b:SR"]


def test_tail_fit_range_flag_and_validation_number():
    pytest.importorskip("ROOT")
    e = qe.DEFAULT_DPHI_EDGES
    x = 0.5 * (e[:-1] + e[1:])
    tail = np.where(x < 0.5, 400.0 * np.exp(-3.0 * x) - 400.0 * np.exp(-1.5), 0.0).clip(0)
    auto = qe.fit_tail_root(tail, e, "bin", 0.1)
    fixed = qe.fit_tail_root(tail, e, "bin", 0.1, fit_range=0.4)
    assert auto["fit_range"] == 0.3 and fixed["fit_range"] == 0.4
    assert fixed["ndf_val"] < auto["ndf_val"] and auto["ndf_val"] > 0 and auto["chi2_val"] >= 0
    assert qe._tail_fit_range({}) is None and qe._tail_fit_range({"tail_fit_range": "auto"}) is None
    assert qe._tail_fit_range({"tail_fit_range": 0.3}) == 0.3


# ---- method "spectrum_cr": density fit, binning-independent yield ------------------------------------------------

def _toy_spectrum(edges, a=4000.0, b=6.0, c=2.0, seed=0, noise=False):
    mu = (a / b) * (np.exp(-b * edges[:-1]) - np.exp(-b * edges[1:])) + c * np.diff(edges)
    return np.random.default_rng(seed).poisson(mu).astype(float) if noise else mu


def _truth(a=4000.0, b=6.0, c=2.0, cut=0.5, top=3.14):
    return (a / b) * (np.exp(-b * cut) - np.exp(-b * top)) + c * (top - cut)


def test_density_integral_matches_numerical_integration():
    p = np.array([700.0, -4.0, 1.5])
    lo, hi = np.array([0.1, 0.5]), np.array([0.2, 3.14])
    xs = [np.linspace(a, b, 200001) for a, b in zip(lo, hi)]
    num = [np.trapezoid(p[0] * np.exp(p[1] * x) + p[2], x) for x in xs]
    assert qe._density_bin_integrals(p, lo, hi) == pytest.approx(num, rel=1e-7)


def test_spectrum_density_fit_yield_is_independent_of_the_binning():
    e1 = np.append(np.linspace(0.0, 3.10, 125), 3.14)
    e2 = np.append(e1[:124:2], e1[124:])
    e4 = np.append(e1[:124:4], e1[124:])
    ys = []
    for e in (e1, e2, e4):
        n = _toy_spectrum(e)                                    # exact expectation: no statistical fluctuation
        n = np.where(e[1:] <= 0.5 + 1e-9, n, 0.0)
        info = qe.fit_spectrum_density(n, e, 0.5, 0.5, function="exp_const")
        ys.append(info["yield"])
    assert ys[0] == pytest.approx(_truth(), rel=0.02)
    assert ys == pytest.approx([ys[0]] * 3, rel=0.02)


def test_spectrum_cr_method_is_selected_by_config_and_empty_bins_give_zero():
    e = qe.DEFAULT_DPHI_EDGES
    n = _toy_spectrum(e, c=0.0, seed=1, noise=True)      # pure exponential: a floor is not constrained by the CR alone
    data = np.zeros((len(e) - 1, 2)); mc = np.zeros_like(data)
    data[:, 0] = np.where(e[1:] <= 0.5 + 1e-9, n, 0.0)
    cfg = {"dphi_cut": 0.5, "zero_fraction": 0.01, "method": "spectrum_cr",
           "fit": {"spectrum_fit_range": 0.5, "spectrum_function": "exp"}}
    res = qe.estimate_region_from_2d(data, data, mc, mc, e, cfg)
    assert res["values"][1] == 0.0 and res["values"][0] == pytest.approx(_truth(c=0.0), rel=0.35)
    assert res["variances"][0] > 0


def test_spectrum_exp_fit_with_a_window_recovers_a_pure_exponential():
    e = qe.DEFAULT_DPHI_EDGES
    n = np.where(e[1:] <= 0.5 + 1e-9, _toy_spectrum(e, c=0.0), 0.0)      # exact expectation of a pure exponential
    for lo in (0.0, 0.2):
        info = qe.fit_spectrum_density(n, e, 0.5, 0.5, function="exp", fit_lo=lo)
        assert info["params"][1] == pytest.approx(-6.0, rel=1e-4)
        assert info["params"][0] == pytest.approx(4000.0, rel=1e-4)        # returned in the x = 0 convention
        assert info["yield"] == pytest.approx(_truth(c=0.0), rel=1e-4)
        assert info["fit_lo"] == lo


def test_spectrum_exp_fit_is_at_the_likelihood_minimum():
    # large counts and a steep spectrum (the regime where the former 3-parameter L-BFGS-B fit stopped short of the minimum)
    e = qe.DEFAULT_DPHI_EDGES
    n = np.where(e[1:] <= 0.5 + 1e-9, _toy_spectrum(e, a=2.0e5, b=7.0, c=0.0, seed=3, noise=True), 0.0)
    info = qe.fit_spectrum_density(n, e, 0.5, 0.5, function="exp", fit_lo=0.2)
    p = np.asarray(info["params"])
    sel = (e[1:] <= 0.5 + 1e-9) & (e[:-1] >= 0.2 - 1e-9)
    L, H, N = e[:-1][sel], e[1:][sel], n[sel]

    def nll(q):
        mu = qe._density_bin_integrals(np.array([q[0], q[1], 0.0]), L, H)
        return float(np.sum(mu - N * np.log(mu)))
    f0 = nll(p[:2])
    for d in ((1.001, 1.0), (0.999, 1.0), (1.0, 1.001), (1.0, 0.999)):
        assert nll(p[:2] * np.array(d)) >= f0 - 1e-6
    assert info["error"] > 0 and info["ndf"] == int(sel.sum()) - 2


# ---- hybrid: extrapolation of data - MC - QCD MC, plus the QCD MC above the cut ----------------------------------

def test_hybrid_adds_the_qcd_mc_above_the_cut_and_extrapolates_the_residual():
    e = qe.DEFAULT_DPHI_EDGES
    nd = len(e) - 1
    x = 0.5 * (e[:-1] + e[1:])
    resid = np.where(x < 0.5, 80.0 * np.exp(-6.0 * x), 0.0)
    qmc = np.zeros((nd, 1)); qmc[:20, 0] = 10.0; qmc[30:40, 0] = 5.0           # CR part + a flat MC tail above the cut
    data = np.zeros((nd, 1)); data[:20, 0] = resid[:20] + 10.0
    mc = np.zeros_like(data)
    cfg = {"dphi_cut": 0.5, "zero_fraction": 0.0, "method": "spectrum_cr", "fit": {"spectrum_fit_range": 0.5, "spectrum_function": "exp"},
           "mc_hybrid_uncertainty": 0.5}
    plain = qe.estimate_region_from_2d(data, data, mc, mc, e, cfg)
    hyb = qe.estimate_region_from_2d(data, data, mc, mc, e, cfg, qmc, qmc)
    assert hyb["qcd_mc_above_cut"][0] == pytest.approx(50.0)
    assert hyb["values"][0] == pytest.approx(hyb["extrapolated"][0] + 50.0)
    assert hyb["extrapolated"][0] < plain["values"][0]                         # the QCD MC part of the CR is no longer extrapolated
    assert hyb["variances"][0] > hyb["extrapolated"][0] * 0 + (0.5 * 50.0) ** 2 * 0.99


def test_hybrid_without_qcd_mc_is_the_plain_estimate():
    e = qe.DEFAULT_DPHI_EDGES
    data = np.zeros((len(e) - 1, 1)); data[:20, 0] = 30.0
    cfg = {"dphi_cut": 0.5, "zero_fraction": 0.0, "method": "spectrum_cr", "fit": {"spectrum_fit_range": 0.5, "spectrum_function": "exp"}}
    a = qe.estimate_region_from_2d(data, data, 0 * data, 0 * data, e, cfg)
    b = qe.estimate_region_from_2d(data, data, 0 * data, 0 * data, e, cfg, 0 * data, 0 * data)
    assert b["values"][0] == pytest.approx(a["values"][0])
