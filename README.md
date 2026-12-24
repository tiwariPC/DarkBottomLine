# DarkBottomLine Framework

CMS Run 3 bbMET analysis framework. Coffea-based NanoAOD processor producing event-selected flat ROOT files and stacked region plots.

## Overview

DarkBottomLine processes NanoAOD datasets through event selection, region analysis (1b/2b categories with control regions), and plot generation. Config-driven per year (2022–2024). Supports DNN scoring integration.

## Features

- Config-driven object selection, triggers, corrections (no hardcoded cuts)
- Multi-region analysis: 1b/2b categories, SR + W/Top/Z CRs
- Per-region trigger routing: MET/SingleMuon trigger for SR and muon CRs; EGamma trigger for electron CRs
- Three analysis modes: `event-selection`, `region-analysis`, `full`
- Stacked MC+data plots: PDF, PNG, ROOT TH1, TXT yield tables, TEX yield tables (5 formats)
- Cutflow plots per region with event-selection and region-cut steps on log scale
- SR blinding by default (bkg-sum as pseudo-data); `--show-data` to unblind
- DNN scoring integration (train or apply)
- Executors: iterative, futures, Dask
- Multi-core parallelization (`multiprocessing`) for DNN training/plotting and region-plot generation — see [Parallelization](#parallelization)

---

## Installation

### Local

```bash
git clone https://github.com/tiwariPC/DarkBottomLine.git
cd DarkBottomLine
source local_setup.sh      # conda env + pip install -e . + TinyTeX in .local/ (LaTeX for the usetex plots)
```

### Lxplus

```bash
source /cvmfs/sft.cern.ch/lcg/views/LCG_109/x86_64-el9-gcc15-opt/setup.sh
git clone https://github.com/tiwariPC/DarkBottomLine.git
cd DarkBottomLine
python3 check_requirements.py --install
./lxplus_setup.sh
# future sessions:
source start.sh
```

### Condor

```bash
voms-proxy-init --voms cms --valid 192:00
cp /tmp/x509up_u$(id -u) /afs/cern.ch/user/${USER:0:1}/${USER}/private/
python3 condorJobs/event-selection/submit_samples.py --year 2024 --dry-run
```

See [condorJobs/event-selection/README.md](condorJobs/event-selection/README.md) for the
pilot → production → resubmit workflow.

### Combine (optional)

Only needed for `run-combine`/`merge-categories`/`merge-eras` (fit-running);
datacard-generation works without it.

```bash
# Local (conda) — must be `source`d, not `bash`-executed: the script calls
# `conda activate`, which only takes effect in the current (sourced) shell.
INSTALL_COMBINE=1 source local_setup.sh

# Lxplus
python3 check_requirements.py --install-combine
```

`local_setup.sh`'s `INSTALL_COMBINE=1` path auto-installs its own build
toolchain (`cmake`, `ninja`, `eigen`) from conda-forge into the `darkbottomline`
env before building CombinedLimit — no system package manager or root access
needed, even on a bare AlmaLinux/CentOS box with no `eigen3-devel` installed.

---

## Single Command: `analyze`

All pipeline modes run via one command with `--mode`:

| `--mode`                                            | Input                      | What runs                                     |
| --------------------------------------------------- | -------------------------- | --------------------------------------------- |
| `event-selection`                                   | NanoAOD ROOT               | Event selection → EVENTSELECTION.root         |
| `event-selection` + `--make-event-selection-plots`  | EVENTSELECTION.root folder | Stacked pre-region plots only                 |
| `region-analysis` + `--make-region-plots`           | EVENTSELECTION.root folder | Region cuts → stacked region plots            |
| `full` + `--make-region-plots`                      | NanoAOD ROOT               | Event selection + region analysis + plots     |

---

## Mode 1: `event-selection` — NanoAOD → EVENTSELECTION.root

Runs trigger, filters, object building, preselection. Saves flat ROOT per sample.

```bash
# MC sample
darkbottomline analyze \
    --mode event-selection \
    --config configs/2022.yaml \
    --input /path/to/TTto2L2Nu_NanoAOD.root \
    --event-selection-output outputs/eventsel/TTto2L2Nu_EVENTSELECTION.root

# Collision data (golden JSON lumi mask applied, MC weights skipped)
darkbottomline analyze \
    --mode event-selection \
    --config configs/2022.yaml \
    --input /path/to/JetMET-Run2022C_NanoAOD.root \
    --event-selection-output outputs/eventsel/JetMET-Run2022C_EVENTSELECTION.root \
    --data
```

**Output:** `outputs/eventsel/SAMPLENAME_EVENTSELECTION.root`

Loop over all samples:

```bash
EVTSEL=outputs/eventsel
for f in /path/to/NanoAODv12_2022/*.root; do
    base=$(basename "$f"); dataset="${base%___*}"
    [[ "$dataset" == JetMET-Run* || "$dataset" == EGamma-Run* ]] && flag="--data" || flag=""
    darkbottomline analyze \
        --mode event-selection \
        --config configs/2022.yaml \
        --input "$f" \
        --event-selection-output ${EVTSEL}/${dataset}_EVENTSELECTION.root \
        $flag 2>&1 | tee -a ${EVTSEL}/run.log
done
```

### `--one-mc-for-all`: disjoint MC split across years (MC only)

When the same MC sample is processed once per year (2024, 2025, 2026), each
year's job fills its Combine channel from the same events, so `autoMCStats`
treats three correlated channels as independent and underestimates the MC
statistical uncertainty. `--one-mc-for-all` makes the three year-channels
statistically disjoint.

```bash
# Run once per year, same MC file, same flag
for yr in 2024 2025 2026; do
  darkbottomline analyze \
      --mode event-selection \
      --config configs/${yr}.yaml \
      --input /path/to/DYto2L-2Jets_..._NanoAOD.root \
      --event-selection-output outputs/eventsel/${yr}/DYto2L-2Jets_EVENTSELECTION.root \
      --one-mc-for-all
done
```

How it works:

- Each event is hashed on `(run, luminosityBlock, event, salt)` into a uniform
  number in [0, 1). Cumulative luminosity fractions assign it to exactly one
  year, so every job computes the same assignment and keeps only its own bucket.
- Year `y` keeps a fraction `f_y = L_y / (L_2024 + L_2025 + L_2026)` of the
  events (about 44.6% / 44.9% / 10.5% with the current luminosities), and the
  three kept sets never overlap.
- The weights are **not** rescaled. The saved `total_events` and
  `weighted_total_events` are those of the kept slice (about `f_y` of the whole
  file), so the usual normalisation `weight * xsec * lumi_y / weighted_total_events`
  already gives the full-sample yield for year `y`, with the statistical power of
  the slice. Summed over the three years, `total_events` and
  `weighted_total_events` equal the values of one run without the flag.
  (Rescaling the weights by `1/f_y` as well would overshoot the yield by `1/f_y`.)
- Year-specific corrections (pileup, SFs, JEC, b-tag) are still applied to each
  year's own slice.
- MC only: the flag is ignored (with a warning) together with `--data`.
- Off by default: without the flag every year processes 100% of the file,
  exactly as before.

Configuration lives in the top-level `one_mc_for_all:` block of each
`configs/<year>.yaml` (`years`, `lumi_by_year`, `salt`). **Keep this block
identical in all three year configs**: the same `salt` and luminosities are what
make the three jobs agree on the split, and `lumi_by_year` must match each
config's `lumi:` value. The statistics each year sees drop by `f_y`; that is the
real information content of the shared sample.

---

## Mode 1 + plots: `event-selection` + `--make-event-selection-plots`

Reads EVENTSELECTION.root folder, produces stacked plots **without** applying region cuts.

```bash
darkbottomline analyze \
    --mode event-selection \
    --config configs/2022.yaml \
    --input outputs/eventsel/ \
    --output-dir outputs/ \
    --xsection-json data/cross-section/xsection_background.json \
    --plot-config configs/plotting.yaml \
    --make-event-selection-plots
```

**Output:**

```text
outputs/plots/{version}/png/event_selection/hist_event_selection_{var}.png
outputs/plots/{version}/png/event_selection/hist_event_selection_{var}_log.png
outputs/plots/{version}/pdf/event_selection/hist_event_selection_{var}.pdf
outputs/plots/{version}/text/event_selection/hist_event_selection_{var}.txt
outputs/plots/{version}/root/hist_event_selection_{var}.root
```

---

## Mode 2: `region-analysis` — EVENTSELECTION.root → region plots

Applies region cuts in-memory, produces stacked plots per region.

```bash
# All regions (SR blinded by default — bkg-sum shown as pseudo-data)
darkbottomline analyze \
    --mode region-analysis \
    --config configs/2022.yaml \
    --regions-config configs/regions.yaml \
    --input outputs/eventsel/ \
    --output-dir outputs/ \
    --xsection-json data/cross-section/xsection_background.json \
    --plot-config configs/plotting.yaml \
    --make-region-plots

# Single region
darkbottomline analyze \
    --mode region-analysis \
    --config configs/2022.yaml \
    --regions-config configs/regions.yaml \
    --input outputs/eventsel/ \
    --output-dir outputs/ \
    --xsection-json data/cross-section/xsection_background.json \
    --plot-config configs/plotting.yaml \
    --make-region-plots \
    --plot-regions "1b:SR"

# Multiple specific regions
darkbottomline analyze \
    --mode region-analysis \
    --config configs/2022.yaml \
    --regions-config configs/regions.yaml \
    --input outputs/eventsel/ \
    --output-dir outputs/ \
    --xsection-json data/cross-section/xsection_background.json \
    --plot-config configs/plotting.yaml \
    --make-region-plots \
    --plot-regions "1b:SR" "2b:SR" "1b:CR_Wmunu"

# Unblind SR (show real data in SR)
darkbottomline analyze \
    --mode region-analysis \
    --config configs/2022.yaml \
    --regions-config configs/regions.yaml \
    --input outputs/eventsel/ \
    --output-dir outputs/ \
    --xsection-json data/cross-section/xsection_background.json \
    --plot-config configs/plotting.yaml \
    --make-region-plots \
    --show-data

# Both region plots + event-selection plots
darkbottomline analyze \
    --mode region-analysis \
    --config configs/2022.yaml \
    --regions-config configs/regions.yaml \
    --input outputs/eventsel/ \
    --output-dir outputs/ \
    --xsection-json data/cross-section/xsection_background.json \
    --plot-config configs/plotting.yaml \
    --make-region-plots \
    --make-event-selection-plots

# Specific variables only
darkbottomline analyze \
    --mode region-analysis \
    --config configs/2022.yaml \
    --regions-config configs/regions.yaml \
    --input outputs/eventsel/ \
    --output-dir outputs/ \
    --xsection-json data/cross-section/xsection_background.json \
    --plot-config configs/plotting.yaml \
    --make-region-plots \
    --plot-regions "1b:SR" \
    --plot-variables Recoil PFMET_pt Jet1Pt n_bjets

# With signal overlay (×100 scale for shape visibility) + systematic plots
darkbottomline analyze \
    --mode region-analysis \
    --config configs/2022.yaml \
    --regions-config configs/regions.yaml \
    --input outputs/eventsel/ \
    --xsection-json data/cross-section/xsection_background.json \
    --xsection-signal-json data/cross-section/xsection_signal.json \
    --plot-config configs/plotting.yaml \
    --make-region-plots \
    --signal-scale 100 \
    --make-syst-plots
```

**New flags:**

| Flag | Description |
|------|-------------|
| `--xsection-signal-json JSON` | Signal cross sections: `{model: {masspoint: xsec_pb}}` e.g. `data/cross-section/xsection_signal.json` |
| `--signal-scale N` | Multiply all signal histograms by N for shape visibility (shown as `×N` in legend, default: 1) |
| `--make-syst-plots` | Also produce central+UP+DOWN comparison plots per uncertainty (same output dirs as normal plots) |

**Output:**

```text
outputs/plots/{version}/
  png/region_analysis/1b_SR/
      hist_1b_SR_{var}.png              ← stacked bkg + signal overlay
      cutflow_1b_SR.png                 ← event-sel steps + region cuts, log scale
      1b_SR_{var}_weight_pdf.png        ← syst plot: central/UP/DOWN (--make-syst-plots)
      1b_SR_{var}_weight_scale.png
      1b_SR_{var}_JES.png
      ...
  pdf/region_analysis/1b_SR/            ← same, PDF format
  text/region_analysis/{region}/
      hist_{region}_{var}.txt           ← yield tables (booktabs)
      cutflow_{region}.txt              ← cut-by-cut yield table
  root/
      hist_{cat}_{region}_{var}.root    ← all bkg TH1s + TotalBkg + data_obs + sig_* per masspoint
      hist_{cat}_{region}_{var}_weight_pdfUP.root    ← syst variations
      ...
      cutflow_{region}.root             ← TH1D, bin = cut step
```

**Cutflow plot:** blue bars = event-selection steps (OR Trigger → Noise filters → Recoil → ...) + orange bars = region cuts (MET trigger → Nbjets → Njets → Nleptons → ...), lumi×xsec weighted, log y-axis.

---

## Mode 3: `full` — NanoAOD → event-selection + region plots

Full pipeline in one command.

```bash
darkbottomline analyze \
    --mode full \
    --config configs/2022.yaml \
    --regions-config configs/regions.yaml \
    --input /path/to/sample_NanoAOD.root \
    --event-selection-output outputs/eventsel/sample_EVENTSELECTION.root \
    --output-dir outputs/ \
    --xsection-json data/cross-section/xsection_background.json \
    --plot-config configs/plotting.yaml \
    --make-region-plots \
    [--make-event-selection-plots] \
    [--show-data] \
    [--output outputs/hists/sample.pkl]   # optional: save PKL for make-plots
```

`--output` is optional in `full` mode when `--make-region-plots` is set.

---

## Combine Limit-Setting Pipeline

CMS Combine datacard generation, region/category/era merging, and
fit-running, driven entirely by `configs/combine.yaml` (single source of
config — CLI flags only override yaml values). Consumes the ROOT
histograms already produced by `region-analysis`'s `--make-region-plots`
(Mode 2 above) — run that first.

Combine (`combine`/`combineTool.py`/`text2workspace.py`) is an **optional**
install — datacard-generation doesn't need it, only the fit-running steps do.
See [Installation](#installation) below.

`configs/combine.yaml`'s `datacard.binning_mode` selects the datacard shape:
`"unbinned"` (default — one Combine channel per region, shape histogram
carries all bins) or `"binned"` (Run2-production convention — each
histogram bin becomes its own single-bin Combine channel, `region_bin1`,
`region_bin2`, ...; `rateParam` names get a `_binN` suffix so each bin
floats independently). Both modes support `combine_emu` and per-bin/region
`rateParam` tying between CRs and SR identically.

### Datacard generation

```bash
darkbottomline make-datacard \
    --combine-config configs/combine.yaml \
    --output outputs/combine/2024/ \
    --year 2024 \
    [--input outputs/region_plots/plots/<version>/root]  # override combine.yaml's path
    [--category 1b|2b] \
    [--region SR|CR_Wmunu|...] \
    [--mass-point MH3_600_MH4_150_Mchi_1] \
    [--blind | --unblind]
```

### Channel merge (e/μ) — optional, gated by `combine_emu: true`

```bash
darkbottomline merge-emu \
    --combine-config configs/combine.yaml \
    --input outputs/region_plots/plots/<version>/root \
    --output outputs/combine/2024/merged_regions/ \
    [--category 1b|2b]
```

### PDF normalization — optional, gated by `pdf_normalize: true`

```bash
darkbottomline normalize-pdf \
    --combine-config configs/combine.yaml \
    --input outputs/combine/2024/merged_regions/ \
    --output outputs/combine/2024/normalized/ \
    [--category 1b|2b]
```

### Region merge (SR + CRs → one combined-region card, per category)

Required before category merge — CR `rateParam`s only constrain the fit
once SR and its CR bins share one datacard, and GoF's channel-masking
(`mask_SR_*`) needs CR bins present to mask against.

```bash
darkbottomline merge-region \
    --combine-config configs/combine.yaml \
    --input outputs/combine/2024/ \
    --output outputs/combine/2024/region_merged/ \
    [--category 1b|2b] [--mass-point MH3_600_MH4_150_Mchi_1]
```

### Category merge (1b + 2b → C)

```bash
darkbottomline merge-categories \
    --combine-config configs/combine.yaml \
    --input outputs/combine/2024/region_merged/ \
    --output outputs/combine/2024/C/ \
    [--mass-point MH3_600_MH4_150_Mchi_1]
```

### Era merge (active eras → run3/C)

```bash
darkbottomline merge-eras \
    --combine-config configs/combine.yaml \
    --input outputs/combine/ \
    --output outputs/combine/run3/C/ \
    [--mass-point MH3_600_MH4_150_Mchi_1]
```

### Run fits

```bash
darkbottomline run-combine --combine-config configs/combine.yaml \
    --mode AsymptoticLimits|FitDiagnostics|GoodnessOfFit|Impacts \
    --datacard outputs/combine/run3/C/<mass_point>/datacard.txt \
    --output outputs/combine/run3/C/<mass_point>/ \
    [--sr-datacard <SR-only .txt>]   # if --datacard is a workspace.root, for GoF channel-masking
    [--toys 500] [--gof-algo saturated|KS|AD] [--blind | --unblind]
```

### Diagnostic plots

```bash
# GoF: collect Observed+Toys into one json, then plot (matplotlib, matches
# Run2's plotGOF_fromDanyer.py aesthetics — filled toy histogram, red
# observed marker/tail, CMS/Internal + sqrt(s) header via mplhep)
darkbottomline collect-gof --combine-config configs/combine.yaml \
    --input outputs/combine/run3/C/<mass_point>/higgsCombineObserved.GoodnessOfFit.mH120*.root \
    --output outputs/combine/run3/C/<mass_point>/
darkbottomline make-gof --combine-config configs/combine.yaml \
    --input outputs/combine/run3/C/<mass_point>/gof.json \
    --output outputs/combine/run3/C/<mass_point>/ \
    [--gof-algo saturated] [--title-right "S+B hypothesis(1b+2b 2024)"] \
    [--mass-point MH3_600_MH4_150_Mchi_1]   # embedded in output filename only

# Impacts (plotImpacts.py wrapper)
darkbottomline make-impact --combine-config configs/combine.yaml \
    --input outputs/combine/run3/C/<mass_point>/impacts.json \
    --output outputs/combine/run3/C/<mass_point>/

# Pulls (diffNuisances.py + PlotPulls.C wrapper) — 4 modes, matching Run2's pulls_oneRP.sh
darkbottomline make-pulls --combine-config configs/combine.yaml \
    --input outputs/combine/run3/C/<mass_point>/workspace_....root \
    --sr-datacard outputs/combine/run3/C/<mass_point>/datacard.txt \
    --output outputs/combine/run3/C/<mass_point>/ \
    --mode CRonly|asimov_t0|sb_t0|sb_t1 \
    [--year 2024]

# Pre-fit / post-fit summary plots of one FitDiagnostics file (the same plots as run-all's `prefit-postfit` stage)
darkbottomline make-prefit-postfit --combine-config configs/combine.yaml \
    --input outputs/combine/run3/C/<mass_point>/fitDiagnostics_CRonly.root \
    --fit-dir b|s \
    --output outputs/prefit_postfit/<mass_point>/ \
    [--mass-point MH3_600_MH4_150_Mchi_1] [--year 2024] [--unblind-sr]
```

The `prefit-postfit` plots (`darkbottomline/prefit_postfit.py`) show, for each category (1b, 2b) and each fit listed in
`advanced.prefit_postfit.fits`, the stacked processes of every region block (SR, then the CRs), the post-fit total with its
uncertainty, the data and a Data/Pred. ratio pad with post-fit and pre-fit points. Channel and process names are read from the
FitDiagnostics file, so merged (`Wlnu`, `Topl`, `Zll`) and separate (`Wmunu`, `Wenu`, ...) e/μ CRs both work; process colours are
those of the data/MC plots. While the SR is blinded the post-fit background sum stands in for the data there; set `unblind_sr: true`
for a fit in `combine.yaml` to draw the SR data. The FitDiagnostics pulls commands carry `--rMin -20 --rMax 20`: without it the
post-fit uncertainty step (`--saveWithUncertainties`) fails on a sampled r < 0 and the post-fit folders come out empty.

### Full pipeline (orchestrator)

```bash
# Single era
darkbottomline run-all --combine-config configs/combine.yaml --era 2024

# Full Run3 (all active: true eras + merge-eras)
darkbottomline run-all --combine-config configs/combine.yaml --era full

# Restrict stages / mass points
darkbottomline run-all --combine-config configs/combine.yaml --era 2024 \
    --stages datacard merge-region merge-categories gof limit \
    --mass-points MH3_600_MH4_150_Mchi_1 MH3_1000_MH4_400_Mchi_1
```

`--stages` choices: `merge-emu normalize-pdf datacard merge-region merge-categories merge-eras gof impacts pulls prefit-postfit limit all` (default `all`; `prefit-postfit` reads the FitDiagnostics files of `pulls`, so run it after or with `pulls`; `--prefit-postfit-output DIR` writes its plots to `DIR/<mass_point>/` instead of `<card dir>/prefit_postfit/`). `run-all` never invokes `analyze` itself — histo-production must already exist. Also aggregates limits automatically (`collect-limits`) whenever `limit` is in `--stages`.

### Limits summary + Brazil-band plots

```bash
darkbottomline collect-limits --combine-config configs/combine.yaml \
    --input outputs/combine/run3/C/ --output outputs/combine/limits/ \
    [--name limits_summary] [--mass-points ...]

darkbottomline make-limit-plot --combine-config configs/combine.yaml \
    --input outputs/combine/limits/limits_summary.txt \
    --output outputs/combine/limits/ \
    [--name limits_summary] [--lumi 109.82] [--year 2024]
```

---

### Low-statistics shape variations (`datacard.shape_cleaning`)

With `--one-mc-for-all` a year can hold only a small slice of the MC (2026: ~10%). In bins with few MC events the up/down templates of
the shape systematics fluctuate by far more than the physical effect (e.g. a W+jets 2b bin of 6 ± 15 events with a pileup shift of
−85%/+205%); Combine extrapolates these linearly beyond ±1σ, the bin yield goes negative and the fits fail (NaN, erratic limits).
With `datacard.shape_cleaning.enabled: true` the shapes are cleaned when written: in bins whose MC stat error exceeds `min_rel_err`
(default 0.5) of the yield, a shift smaller than `stat_sigma` (1.0) × the stat error is replaced by the nominal, and a larger shift is clamped
to `max_rel_shift` (0.5) × nominal. Well-populated bins are untouched (zero bins changed for 2024/2025), so with a full-size MC sample the
option does nothing. It is off by default; the number of changed bins is logged for every shapes file.

Independent of this option, a bin without nominal events stays empty in every variation: Combine extrapolates the ratio to the nominal
exponentially, so 0 → 0.4 events at 1σ would become about 10⁸ events at 2.5σ and act as a wall for that nuisance.

## Data-driven QCD (`estimate-qcd`)

QCD is estimated from data by extrapolating in min Δφ(jet, MET) (Run2 bbDM treatment). For each region of
`configs/qcd.yaml` the region cuts are applied **without** the `DeltaPhi` cut, data − MC (all background
groups except `QCD`) is filled in a Δφ × fit-variable histogram, and each variable bin is fitted at low Δφ
with `p0·exp(p1·x)+p2` (Poisson likelihood) and extrapolated to Δφ > 0.5. The yield error is the fit-covariance
propagation and becomes the bin variance of the `QCD` histogram; `combine.yaml` adds a flat 20% `norm_qcd`.

```bash
darkbottomline estimate-qcd --input <eventselection_dir> --config configs/2024.yaml \
    --xsection-json data/cross-section/xsection_background_run3.json \
    --output outputs/qcd/2024 --region-root-dir outputs/region_plots/<version>/root
```

Run it after region-analysis plots and before `make-datacard`: with `--region-root-dir` the estimate replaces the
`QCD` key (and its share of `TotalBkg`) in each `hist_<cat>_<region>_<var>_log.root`. Set `enabled: false` on the
`qcd` process in `combine.yaml` to produce datacards without it. Fit ranges and parameter caps (Run2 values) are in
`configs/qcd.yaml`; `p2_max` should be revisited for the Run3 luminosity.

## EWK NLO correction (W+jets, Z+jets, DY)

The Run2 electroweak NLO correction (`getEWKW` / `getEWKZ` of `EWKfactory_2018.py`, 24 bins of generator-level boson pT) is applied as an
event weight in `CorrectionManager.compute_event_weights`, so it is part of `full_event_weight`. The tables are in
`data/corrections/ewk_nlo.yaml` (generated from the Run2 functions), enabled per year with `corrections.ewkNLO`.

- **Samples:** by name prefix, as in Run2 (set in the yaml): `WtoLNu` gets the W table, `DYto2L` and `Zto2Nu` the Z table. Other samples and data are not corrected.
- **Boson pT:** the first last-copy generator W (`|pdgId| == 24`) or Z (`pdgId == 23`) in `GenPart` (`statusFlags` bit 13). Events without one get 1.0;
  `lhe_vpt_fallback: true` uses `LHE_Vpt` for them (about 5% of the DY events have no Z stored in `GenPart`).
- **Systematic:** `weight_ewkUP` / `weight_ewkDOWN` = +/-100% of the correction around the nominal k (`weight_ewkUP` = 2k - 1, `weight_ewkDOWN` = 1), the `ewk` shape nuisance `CMS_ewk_13p6TeV` on wjets, zjets and dyjets in `configs/combine.yaml`.
- The weight is computed at the event-selection stage, so the W, Z and DY samples must be re-run through event-selection for it to take effect.

## SR Blinding

| Flag           | SR behavior                                    | CR behavior       |
| -------------- | ---------------------------------------------- | ----------------- |
| (default)      | Bkg-sum shown as pseudo-data points, ratio = 1 | Real data points  |
| `--show-data`  | Real data points                               | Real data points  |

---

## Region Names

| Category | Regions |
| -------- | ------- |
| `1b` | `SR`, `CR_Wmunu`, `CR_Wenu`, `CR_Zmumu`, `CR_Zee` |
| `2b` | `SR`, `CR_Topmunu`, `CR_Topenu`, `CR_Zmumu`, `CR_Zee` |

1b has no Top CR. 2b has no W CR.

---

## Process Groups & Data Routing

Configured in `configs/plotting.yaml`:

```yaml
process_groups:
  WtoLNuJets:
    type: background
    patterns: ["WtoLNu-2Jets_PTLNu-40to100_2J", ...]
  MET_Data:
    type: data
    regions: ["SR", "munu", "mumu"]   # JetMET → SR + muon CRs
    patterns: ["JetMET-Run", "MET-Run"]
  EGamma_Data:
    type: data
    regions: ["enu", "Zee"]           # EGamma → electron CRs
    patterns: ["EGamma-Run"]
```

Cross sections: `data/cross-section/xsection_background.json` (keyed by filename stem).

### Signal group

```yaml
process_groups:
  Signal_2HDMa:
    type: signal
    patterns:
      - "BBDM-2HDMa"
```

PNG/PDF: first 3 masspoints as dashed lines. ROOT: all masspoints as individual TH1s (`sig_MH3_..._MH4_...`).

---

## Plotting yaml — full reference

All plot appearance controlled by `configs/plotting.yaml`. No hardcoded values in Python.

| Key | Default | Description |
|-----|---------|-------------|
| `cms_label` | `"Work in progress"` | CMS label text (e.g. `"Preliminary"`, `"Simulation"`) |
| `com_energy` | `13.6` | Centre-of-mass energy in TeV |
| `dpi` | `200` | Output PNG/PDF resolution |
| `figsize_ratio` | `[12, 12]` | Figure size with ratio panel |
| `figsize_no_ratio` | `[12, 10]` | Figure size without ratio panel |
| `figsize_cutflow` | `[12, 12]` | Cutflow figure size |
| `subplots_top/bottom/left/right` | `0.92/0.09/0.14/0.95` | Subplot margins |
| `subplots_hspace` | `0.08` | Gap between main and ratio panels |
| `main_height` / `ratio_height` | `3.0` / `1.0` | Height ratio of main:ratio panels |
| `fontsize_axis` | `22` | Axis label font size |
| `fontsize_legend` | `20` | Legend font size |
| `fontsize_xtick_cutflow` | `16` | Cutflow x-tick font size |
| `ratio_ylim` | `[0.0, 2.0]` | Data/MC ratio panel y range |
| `data_markersize` | `5.5` | Data point marker size |
| `data_elinewidth` | `1.2` | Data error bar line width |
| `data_color` | `"black"` | Data point color |
| `signal_linewidth` | `2.0` | Signal overlay line width |
| `signal_colors` | `["#000000", "#e31a1c", ...]` | Colors for signal masspoint lines |
| `legend_ncol` | `2` | Legend column count |
| `uncertainty_facecolor` | `"#bbbbbb"` | MC stat band fill color |
| `uncertainty_edgecolor` | `"#666666"` | MC stat band edge color |
| `uncertainty_hatch` | `"////"` | MC stat band hatch pattern |
| `uncertainty_alpha` | `0.5` | MC stat band opacity |
| `uncertainty_label` | `"Stat. unc."` | MC stat band legend label |
| `n_bins_default` | `40` | Auto-bin count when no `variable_bins` entry |
| `variable_bins` | — | Per-variable bin edges (linspace or explicit edges) |
| `no_log_scale_vars` | — | Variables plotted linear (not log) |
| `common_variables` | — | Variables plotted in every region |
| `region_variables` | — | Per-region additional variables |
| `event_selection_variables` | — | Variables for pre-region plots |
| `systematic_variables` | — | Variables for which syst ROOT files are produced |
| `met_suffix_patterns` | — | Branch suffixes treated as MET-type for binning |

### Bin configuration

```yaml
variable_bins:
  Recoil:   {edges: [250, 300, 400, 550, 1000]}   # explicit edges
  MET_pt:   {edges: [100, 200, 300, 400, 500, 750, 1000]}
  Jet1Pt:   {low: 30., high: 800., n: 24}          # linspace
```

Bins always applied as-is — x-axis range uses full config edges regardless of data content.

---

## Signal Samples (2HDMa multi-masspoint)

Signal NanoAOD files contain events from multiple mass-plane grid points in a single file. Each event belongs to exactly one grid point, identified by a boolean branch:

```text
GenModel_MH3_600_MH4_10_Mchi_1      # 1 if event is MH3=600, MH4=10, Mchi=1; else 0
GenModel_MH3_600_MH4_50_Mchi_1
...
GenModel_MH3_1500_MH4_1450_Mchi_1   # 29 branches total for 2HDMa Type-II
```

**Exactly one flag is 1 per event.** The framework preserves all GenModel branches through event selection automatically — no special flag needed.

### Running event selection on signal

```bash
darkbottomline analyze \
    --mode event-selection \
    --config configs/2024.yaml \
    --input /path/to/BBDM-2HDMa-fullsim_NanoAOD.root \
    --event-selection-output outputs/eventsel/BBDM-2HDMa_EVENTSELECTION.root
```

The output EVENTSELECTION.root Events TTree contains all 29 `GenModel_*` branches as `int8` alongside all standard physics branches. Use them downstream to select events for a specific masspoint:

```python
import uproot, numpy as np
f = uproot.open("BBDM-2HDMa_EVENTSELECTION.root")
ev = f["Events"].arrays(library="np")
mask = ev["GenModel_MH3_600_MH4_200_Mchi_1"] == 1
recoil_600_200 = ev["Recoil"][mask]
```

### Cross sections

Signal cross sections go in `data/cross-section/xsection_signal.json`. Nested by model name (extensible for future signal models):

```json
{
  "2HDMa": {
    "_comment": "tanb=35, sint=0.7, mchi=1 GeV",
    "MH3_600_MH4_200_Mchi_1":  0.20796,
    "MH3_1500_MH4_200_Mchi_1": 0.20593
  }
}
```

Keys match the `GenModel_*` branch suffix (strip `GenModel_` prefix). All models in the file are merged into the cross-section lookup — add future models as new top-level keys.

---

## DNN Integration

The framework supports training a binary classifier (optionally **parametric** — conditioned on the
signal mass hypothesis) and injecting per-event DNN scores (`ml_score`) into the analysis pipeline.

### Workflow

```
  outputs/eventsel/*_EVENTSELECTION.root  (signal + background + data)
       │
       ▼
  darkbottomline train-dnn  ──→  data/dnn/dnn_model.pt, scaler.json, features.json
       │
       ▼
  darkbottomline analyze --mode region-analysis --apply-dnn  ──→  region plots with ml_score
```

### Step 0 — Event selection (run once per sample)

`scripts/production/run_all_steps.sh`'s Step 1 (`--steps eventsel`) loops
`darkbottomline analyze --mode event-selection` over every `.root` file in
`RAW_INPUT_DIR`, auto-detecting data files (via filename pattern) and
applying `--data` to them — no separate script, this is inlined directly
in `run_all_steps.sh` so it has no sibling-script dependency:

```bash
scripts/production/run_all_steps.sh --steps eventsel [--dry-run]

# e.g., with overrides via env vars
RAW_INPUT_DIR=/path/to/NanoAODv15_2024 EVENTSEL_DIR=outputs/eventsel CONFIG=configs/2024.yaml \
    scripts/production/run_all_steps.sh --steps eventsel
```

Defaults: `RAW_INPUT_DIR=../TestingSamples/NanoAODv15_2024`, `EVENTSEL_DIR=outputs/eventsel`,
`CONFIG=configs/${YEAR}.yaml`. `--dry-run` prints the planned per-file commands without running them.

### Step 1 — Train

```bash
darkbottomline train-dnn \
  --dnn-config configs/dnn.yaml \
  --input outputs/eventsel \
  --weight-branch full_event_weight \
  --outdir data/dnn \
  --plot-dir outputs/dnn \
  --xsection-signal-json data/cross-section/xsection_signal.json \
  --xsection-json data/cross-section/xsection_background_run3.json
```

Signal/background split, feature list, and model architecture all come from `configs/dnn.yaml`
(`features:`, `model:`, `training:`) — no separate `--signal-prefix`/`--signal-pattern` needed when
`--input` is an `outputs/eventsel/` folder, since signal vs. background is resolved from
`configs/plotting.yaml`'s `process_groups` (`type: signal` / `type: background` entries).

Writes `data/dnn/dnn_model.pt` (+ `_scaler.json`, `features.json`, `train_metrics.json`,
`feature_significance.json`) and diagnostic plots (ROC, loss/AUC curves, score distributions,
feature correlation/significance) to `outputs/dnn/`.

**Parametric training** — set `model.parametric_input: true` in `configs/dnn.yaml` to train a single
network conditioned on the signal's `(MH3, MH4)` mass grid instead of one mass-averaged classifier:
signal events get their true masspoint (parsed from the `GenModel_MH3_*_MH4_*_Mchi_*` flag set on
that event); background events get a masspoint sampled uniformly at random from the same 29-point
grid. Same `train-dnn` command as above — no extra flags needed, the grid is derived automatically
from `--xsection-signal-json`. `parametric_input: false` (default) trains the plain non-parametric
classifier described above.

### Step 2 — Apply, in region-analysis

```bash
darkbottomline analyze \
    --mode region-analysis \
    --config configs/2024.yaml \
    --regions-config configs/regions.yaml \
    --input outputs/eventsel \
    --output-dir outputs/region_plots \
    --xsection-json data/cross-section/xsection_background_run3.json \
    --plot-config configs/plotting.yaml --make-region-plots \
    --apply-dnn --dnn-model data/dnn/dnn_model.pt --dnn-config configs/dnn.yaml \
    --xsection-signal-json data/cross-section/xsection_signal.json --signal-scale 10
```

`--apply-dnn` scores every event and adds `ml_score` as a plotted variable in every region
(`common_variables` in `configs/plotting.yaml`) — same output structure as any other variable
(PNG/PDF/ROOT/TXT per region).

**Parametric models** — whether `data/dnn/dnn_model.pt` is parametric was decided at training time by
`configs/dnn.yaml`'s `model.parametric_input` (`true`/`false`), baked into the checkpoint (`spec.parametric`)
and read from there at apply time — there's no separate switch here, and no way to apply a
non-parametric checkpoint as if it were parametric or vice versa. `--dnn-config` is only used to
resolve the feature list if `features.json` is missing next to the checkpoint; it does **not**
re-decide parametric-ness.

By default `ml_score` is scored once at the checkpoint's benchmark masspoint (`mass_grid[0]`), same
single-branch output as a non-parametric model — this is what you get with `parametric_input: false`,
and it's also the default with `parametric_input: true` if `--dnn-mass-scan` is omitted. Add
`--dnn-mass-scan` to evaluate a parametric checkpoint at other masspoints instead — produces one
`ml_score_mh3_<a>_mh4_<b>` branch (and one full set of region plots) per point scanned:

```bash
# Two specific masspoints
darkbottomline analyze \
    --mode region-analysis \
    --config configs/2024.yaml \
    --regions-config configs/regions.yaml \
    --input outputs/eventsel \
    --output-dir outputs/region_plots \
    --xsection-json data/cross-section/xsection_background_run3.json \
    --plot-config configs/plotting.yaml --make-region-plots \
    --apply-dnn --dnn-model data/dnn/dnn_model.pt --dnn-config configs/dnn.yaml \
    --xsection-signal-json data/cross-section/xsection_signal.json --signal-scale 10 \
    --dnn-mass-scan MH3_600_MH4_300_Mchi_1,MH3_1500_MH4_1000_Mchi_1

# Every grid point (29 sets of region plots)
    --dnn-mass-scan all
```

Ignored (no-op) for a non-parametric model.

### Standalone scoring (`apply-dnn`)

Score existing `EVENTSELECTION.root` files directly, writing `ml_score` (or `ml_score_mh3_*` per
scanned point) back to the ROOT file in-place or to `--output-dir`, without running region analysis:

```bash
darkbottomline apply-dnn \
    --input outputs/eventsel/sample_EVENTSELECTION.root \
    --model data/dnn/dnn_model.pt \
    --config configs/dnn.yaml \
    --score-branch ml_score \
    --output-dir scored_outputs/ \
    [--dnn-mass-scan all]   # parametric models only
```

### Key DNN flags

| Flag | Subcommand(s) | Default | Description |
| ---- | ------------- | ------- | ----------- |
| `--dnn-config CONFIG` | `train-dnn` | required | DNN config YAML (`configs/dnn.yaml`) |
| `--input FILES/DIR` | `train-dnn`, `apply-dnn` | required | `EVENTSELECTION.root` files or a folder |
| `--weight-branch BRANCH` | `train-dnn` | `full_event_weight` | Per-event weight branch to train with |
| `--outdir DIR` | `train-dnn` | `data/dnn` | Model artifacts: `dnn_model.pt`, `scaler.json`, `features.json`, `train_metrics.json` |
| `--plot-dir DIR` | `train-dnn` | `outputs/dnn` | Training plots: ROC, loss, AUC, score distributions, feature significance |
| `--xsection-signal-json JSON` | `train-dnn`, `analyze` | — | Signal cross sections / mass grid, e.g. `data/cross-section/xsection_signal.json` |
| `--xsection-json JSON` | `train-dnn`, `analyze` | — | Background cross sections for per-file lumi×xsec weighting |
| `--apply-dnn` | `analyze` | `False` | Score events with `--dnn-model`/`--dnn-config` in the region-plots path |
| `--dnn-model PATH` | `analyze`, `apply-dnn` | — | Pre-trained `.pt` checkpoint |
| `--dnn-config CONFIG` | `analyze`, `apply-dnn` | — | DNN config for inference (feature list, etc.) |
| `--dnn-mass-scan SPEC` | `analyze`, `apply-dnn` | — (single benchmark) | Parametric models only: `all`, or comma list of `MH3_<a>_MH4_<b>_Mchi_<c>` labels |
| `--signal-scale N` | `analyze` | `1` | Multiply signal histograms by N for shape visibility |

### DNN configuration (`configs/dnn.yaml`)

- **model**: architecture (hidden layers, dropout), `parametric_input` (mass-conditioned training)
- **training**: batch size, learning rate, epochs, early stopping, class balancing, seed
- **feature_selection**: top-K by Asimov significance, single-feature scans
- **topology_decorrelation**: penalty weight for score vs topology correlations
- **features**: input variables (MET, jet kinematics, angular variables, b-tag scores)
- **variable_labels**: LaTeX x-axis labels for feature/score distribution plots

---

## Parallelization

`train-dnn` and `analyze --mode region-analysis` dispatch independent per-item work
(one input ROOT file, one feature, or one region/variable plot) across CPU cores via
`multiprocessing.Pool` (`spawn` context) — not threads, since the work is CPU-bound
(numpy/torch/matplotlib) and would serialize on the GIL under `threading`. Coffea's
`--executor futures/dask` (file-chunk level parallelism) is unaffected and independent
of this.

| Stage | Command | Env var (default: `os.cpu_count()`) |
| ----- | ------- | ------------------------------------ |
| Loading input ROOT files | `train-dnn` | `DNN_LOAD_WORKERS` |
| Per-feature significance ranking | `train-dnn` | `DNN_SIGNIF_WORKERS` |
| Per-feature 1D DNN scan (post-training) | `train-dnn` | `DNN_SCAN_WORKERS` |
| Region/variable plot generation | `analyze --make-region-plots` | `PLOT_NUM_WORKERS` |

```bash
# Force serial (e.g. to compare timing, or on a memory-constrained node)
DNN_LOAD_WORKERS=1 DNN_SCAN_WORKERS=1 darkbottomline train-dnn ...
PLOT_NUM_WORKERS=1 darkbottomline analyze --mode region-analysis --make-region-plots ...

# Cap worker count explicitly
PLOT_NUM_WORKERS=4 darkbottomline analyze --mode region-analysis --make-region-plots ...
```

**Notes:**

- Each worker pins `OMP_NUM_THREADS=1`/`OPENBLAS_NUM_THREADS=1` (and `torch.set_num_threads(1)`
  for torch-based workers) to avoid N workers × M BLAS threads oversubscribing the host.
- In `train-dnn`, the per-feature DNN scan (`DNN_SCAN_WORKERS`) trains one small model per
  feature — on large datasets (10⁶+ events) this stage is bound by per-worker `DataLoader`
  mini-batch iteration, not raw core count, so speedup is sub-linear; reducing
  `single_feature_epochs` or increasing `batch_size` in `configs/dnn.yaml` helps more than
  adding workers.
- In `analyze --mode region-analysis` (`--input` an `EVENTSELECTION.root` folder), only the
  final draw+save step per region/variable is parallelized — region-cut application and DNN
  scoring on the raw event arrays happens once, serially, before dispatch.

---

## EGamma HLT Scale Factor Map

Standalone script to plot the EGamma HLT trigger scale factor (SF) as a 2D map
(electron pT vs η) from correctionlib JSON files.  Uses `mplhep` CMS style.
Outputs PNG + PDF.

```bash
# Single HLT path
python scripts/plotting/plot_egamma_hlt_sf.py \
    --json data/corrections/2022/Run3-22CDSep23-Summer22-NanoAODv12_electronHlt.json.gz \
    --path HLT_SF_Ele30_TightID \
    --lumi 8.1 --com 13.6 \
    --outdir outputs/hlt_sf/

# All HLT paths in one go
python scripts/plotting/plot_egamma_hlt_sf.py \
    --json data/corrections/2024/Run3-24CDEReprocessingFGHIPrompt-Summer24-NanoAODv15_electronHlt.json.gz \
    --all-paths \
    --lumi 109 --com 13.6 --label Internal \
    --outdir outputs/hlt_sf/2024/

# sfup / sfdown variations
python scripts/plotting/plot_egamma_hlt_sf.py \
    --json data/corrections/2022/Run3-22EFGSep23-Summer22EE-NanoAODv12_electronHlt.json.gz \
    --path HLT_SF_Ele30_TightID \
    --valtype sfup \
    --lumi 26.7 --outdir outputs/hlt_sf/

# List available HLT paths in a file (omit --path and --all-paths)
python scripts/plotting/plot_egamma_hlt_sf.py \
    --json data/corrections/2022/Run3-22CDSep23-Summer22-NanoAODv12_electronHlt.json.gz
```

### Key options

| Flag | Default | Description |
|------|---------|-------------|
| `--json` | — | Correctionlib `.json` or `.json.gz` file |
| `--corr` | `Electron-HLT-SF` | Correction name inside the JSON |
| `--year` | auto | Year key (auto-detected when only one present) |
| `--path` | — | HLT path key, e.g. `HLT_SF_Ele30_TightID` |
| `--all-paths` | — | Plot all available HLT paths |
| `--valtype` | `sf` | `sf` \| `sfup` \| `sfdown` |
| `--lumi` | — | Luminosity in fb⁻¹ for CMS header |
| `--com` | `13.6` | Centre-of-mass energy in TeV |
| `--label` | `Internal` | CMS label: `Internal` \| `Preliminary` \| `Work in Progress` |
| `--pt-min` | `30.0` | Minimum pT to display [GeV] |
| `--pt-max` | `500.0` | Maximum pT to display [GeV] |
| `--outdir` | `plots/hlt_sf` | Output directory (PNG + PDF written here) |
| `--vmin/--vmax` | auto | Manual color scale limits |

Works with both 2022/2023 (float ±inf edges) and 2024 (string `'-inf'` edges) JSON formats.

---

## B-tag MC-truth Efficiency Map + Fixed-WP SF Reweighting

The BTV fixed-WP b-tag SF prescription needs a per-flavor MC-truth
tagging-efficiency map to correctly reweight events with untagged jets (the
`(1-SF·eff)/(1-eff)` term). Two self-contained scripts (no `darkbottomline`
import) produce that map from NanoAOD, condor-compatible (one NanoAOD file
in → one ROOT file out per job), modeled on the old Run2 custom-ntuple
maker (`bEff_Slimmer.py` + `btag_EffMaker.py`), with binning that matches
Run2's real production maps exactly (6 signed η bins, 9 pt bins).

### Stage 1 — Slimmer (per file, MC only)

```bash
python scripts/btag/btag_efficiency_slimmer.py \
    --config configs/2024.yaml \
    --input /path/to/one_nanoaod_file.root \
    --output outputs/btageff/2024/sample_0.root \
    [--max-events 500000]
```

Fills 2D (η, pt) **count** histograms per truth jet flavor (b/c/light) and
per working point (Loose/Medium/Tight, `configs/{year}.yaml`'s
`btagging.score_loose/score/score_tight`):
`hist_<flavor>_efficiency_denominator`, `hist_<flavor>_efficiency_pass_<wp>`,
`hist_<flavor>_efficiency_fail_<wp>`. Additive counts only — no division
here, since efficiency = pass/denominator is not additive (summing per-file
efficiencies would be statistically wrong).

### Stage 2 — Maker (once, after all slimmer files exist)

```bash
python scripts/btag/btag_efficiency_maker.py \
    --inputs "outputs/btageff/2024/*.root" \
    --output data/corrections/2024/heavyflavor_efficiency_maps_2024.root
```

Sums the count histograms across every slimmer output (the `hadd`
equivalent, done via uproot), then divides into the actual efficiency
ratio: `hist_<flavor>_denominator_<wp>`, `hist_<flavor>_pass_<wp>`,
`hist_<flavor>_efficiency_<wp>` for `<flavor>` in `b`/`c`/`light` and `<wp>`
in `lwp`/`mwp`/`twp`. Warns on any bin at 0% or 100% efficiency (breaks the
`1/(1-eff)` term — usually too few MC events in that cell).

### Config wiring

```yaml
btagging:
  efficiency_map: data/corrections/2024/heavyflavor_efficiency_maps_2024.root
```

`corrections.py::_evaluate_btag_sf` loads this file lazily via uproot
(`_load_btag_efficiency_maps`) and applies the full BTV fixed-WP formula
per jet: `SF` for tagged jets, `(1-SF·eff)/(1-eff)` for untagged jets — same
formula as the Run2 reference (`ExoPieUtils/scalefactortools/
btag_SFMaker.py::getJetWeight`).

### Split b-tag weight: true vs mistag

The per-jet factor is further split into two independent components,
matching the Run2 reference's `weightB`/`weightFakeB` split
(`ExoPieAnalyzer/bbMETAnalyzer.py`): true b-jets (`hadronFlavour==5`) vs
everything else (c+light), each with its own product and its own
systematic, since the b-tagging-efficiency and mistag-rate uncertainties
are independent, uncorrelated sources.

| Branch | Component |
| ------ | --------- |
| `weight_btagUP` / `weight_btagDOWN` | Combined (both components varied together) — kept for backward compatibility |
| `weight_btag_trueUP` / `weight_btag_trueDOWN` | True b-jets only (mistag held central) |
| `weight_btag_mistagUP` / `weight_btag_mistagDOWN` | c+light jets only (true-b held central) |

Use either the combined branch **or** the two split branches as
uncorrelated nuisances downstream — never all three together, that would
double-count the same underlying uncertainty.

---

## Scripts

`scripts/` is grouped by purpose; every script finds the repository from its own location, so it runs from any directory (the production
scripts take the production directory as an argument).

| Directory | Contents |
|---|---|
| `scripts/production/` | `run_region_year.sh` (region PKLs + plots for a year), `chunked_region_pkls.py`, `merge_rootfiles.py` (per-job EVENTSELECTION outputs → one file per sample), `make_combine_config.py`, `run_limits.sh`, `run_diagnostics.sh`, `run_all_steps.sh` (tmux driver for the full chain) |
| `scripts/limits/` | `plot_limits.py` (+ `limit_plot_lib.py`): expected-limit plots, per-year vs combination, Run 2 comparison |
| `scripts/plotting/` | `plot_region_composition_pies.py` (background composition of SR/CRs), `plot_merged_region_analysis.py`, `plot_egamma_hlt_sf.py`, `plot_nTrueInt_noPU.py` |
| `scripts/met_trigger/` | `met_trigger_efficiency.py` (skim / analyze), `run_met_trigger_plots.sh` (per-year plots, same MC for all years) |
| `scripts/btag/` | `btag_efficiency_slimmer.py`, `btag_efficiency_maker.py` (see *B-tag MC-truth Efficiency Map*) |
| `scripts/dnn/` | `train_per_masspoint.py` and the DNN training / benchmark run scripts |
| `scripts/tools/` | `add_genmodel_counts.py`, `switch_sample_mode.py`, `lumi_calculator.py`, `nuisance_audit.py`, `verify_xsec_mapping.py`, `benchmark_weight_schemes.py`, `test_golden_json_executor.py`, `tag_version.sh` |

### Reproducing a production (`--one-mc-for-all`, three years)

```bash
# 1. region plots of each year (merged EVENTSELECTION files in BASE/<year>/input/eventsel_merged; configs in BASE/<year>/configs)
scripts/production/run_region_year.sh BASE 2024 109p82
scripts/production/run_region_year.sh BASE 2025 110p628
scripts/production/run_region_year.sh BASE 2026 25p794
for y in 2024:109p82 2025:110p628 2026:25p794; do ln -sfn BASE/${y%%:*}/region_lumi${y##*:}_incl BASE/${y%%:*}/region_incl; done

# 2. limits: combination + each year; --shape-cleaning is needed when a year has few MC events (see below)
python scripts/production/make_combine_config.py --base BASE --out-base BASE/limits/combine \
       --config-out BASE/limits/configs/run3.yaml --shape-cleaning
scripts/production/run_limits.sh BASE/limits/configs/run3.yaml           # -> BASE/limits/combine/limits/limits_bbDM_<2024|2025|2026|run3>.txt

# 3. limit plots (the Run 2 table: columns mA ma exp2.5 exp16 exp50 exp84 exp97.5 observed, in pb)
python scripts/limits/plot_limits.py years  --limits-dir BASE/limits/combine/limits --out BASE/limits/plots --run2 --run2-file RUN2_TABLE
python scripts/limits/plot_limits.py single --limits-dir BASE/limits/combine/limits --out BASE/limits/plots --tag 2026 --run2-file RUN2_TABLE
# a combination of a subset of the years (its own run of make_combine_config.py --years 2024 2025):
python scripts/limits/plot_limits.py years --limits-dir BASE/limits/combine/limits --combined-dir BASE2/combine/limits --years 2024 2025 --combined-label 2024+25 --out PLOTS

# 4. diagnostics of the combination on one mass point (GoF, impacts, pulls, pre/post-fit)
python scripts/production/make_combine_config.py --base BASE --out-base BASE/diagnostics/combine \
       --config-out BASE/diagnostics/combine_diag.yaml --points MH3_600_MH4_150_Mchi_1 --shape-cleaning
scripts/production/run_diagnostics.sh BASE/diagnostics/combine_diag.yaml
```

## Framework Components

| File | Role |
| ---- | ---- |
| `analyzer.py` | `DarkBottomLineAnalyzer`: full pipeline, `process()`, `process_from_eventselection()` |
| `objects.py` | `build_objects()`, object selection functions |
| `selections.py` | `apply_selection()`: trigger → filters → recoil → multiplicities → jet → dphi |
| `regions.py` | `RegionManager`, `Region.apply_cuts()`, flat-branch fallbacks for CR variables |
| `variables.py` | `compute_event_variables()`: all output branch computation |
| `histograms.py` | `HistogramManager`: ~40+ histogram definitions |
| `plotting.py` | `PlotManager`: stacked plots, 5 formats (PDF/PNG/ROOT/TXT/TEX), SR blinding, process group routing |
| `corrections.py` | `CorrectionManager`: correctionlib scale factors |
| `weights.py` | `WeightCalculator` |
| `combine_tools.py` | `CombineDatacardWriter`, `CombineRunner`: datacard/shapes generation, region/category/era merge, `combine`/`combineTool.py` invocation (masked GoF, 4 pulls modes, Impacts, pre-fit/post-fit plots via `prefit_postfit.py`), and official-tool plotting wrappers (`plotGof.py`, `plotImpacts.py`, `diffNuisances.py`+`PlotPulls.C`) |
| `prefit_postfit.py` | Pre-fit / post-fit summary plots (stack, post-fit total, data, Data/Pred. ratio) from a FitDiagnostics file; used by `run-all --stages prefit-postfit` and `make-prefit-postfit` |
| `combine_inputs.py` | Region-histogram I/O, e/mu merge (incl. shape-systematic variants), PDF normalization, signal-grid/era resolution for the Combine pipeline |
| `cli.py` | CLI: `analyze` (all modes), `make-plots`, `make-stacked-plots`, Combine pipeline (`make-datacard`, `run-combine`, `merge-emu`, `normalize-pdf`, `merge-region`, `merge-categories`, `merge-eras`, `run-all`, `collect-gof`, `make-gof`, `make-impact`, `make-pulls`, `make-prefit-postfit`) |

---

## Configuration

```text
configs/
  2022.yaml / 2022EE.yaml / 2023.yaml / 2024.yaml   # year-specific
  regions.yaml      # region definitions and cuts
  plotting.yaml     # process groups, exclusions, bin edges, log scale vars
  combine.yaml      # Combine pipeline: eras, blind, categories, systematics, rateParams
```

All thresholds in YAML — no hardcoded cuts in Python. Missing key → loud `KeyError`.

---

## PKL Output Structure

`--output out.pkl` saves (used by `make-plots`):

```text
pkl
├── region_histograms   {region: {var: hist.Hist}}
├── regions             {region: {n_events, variables, dnn_scores}}
├── region_cutflow      {total_events, regions: {n_events, fraction}}
├── event_selection_cutflow  {cut_name: count}
├── region_validation   {status, overlaps, warnings}
└── metadata            {n_events_processed, weighted_total_events, luminosity}
```

---

## Versioning

Scheme: `YYYYMMDD+<sha7>` (`_version.py`), `YYYYMMDD-<sha7>` (git tags).

```bash
scripts/tools/tag_version.sh   # bumps _version.py, commits, tags, gh release
```

---

## Troubleshooting

| Problem | Fix |
| ------- | --- |
| Corrupt EVENTSELECTION.root | Re-run `--mode event-selection` for that sample |
| 0 plots for CRs | Check `plotting.yaml` process group patterns match filenames |
| `--output` required error | Add `--output` or `--make-region-plots` to `--mode full` |
| Memory issues | `--max-events N` for testing; `--chunk-size 25000` for futures/dask |
| ROOT format missing | ROOT not installed — PNG/PDF/TXT still written |

---

## Dependencies

- Core: `coffea`, `awkward`, `uproot`, `correctionlib`
- Histogramming: `hist`, `boost-histogram`
- Plotting: `matplotlib`, `mplhep`
- Output: `pyarrow`, `pandas`
- Execution: `dask`, `distributed`

```bash
source local_setup.sh
```
