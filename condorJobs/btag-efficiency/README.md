# B-tag efficiency maps on Condor

**One cluster per samplelist `.txt`, one job per BATCH-sized slice of ROOT files**
(mirrors `condorJobs/met_trigger`). Each job's slice = lines
`[ProcId*BATCH+1 .. ProcId*BATCH+BATCH]` of the `.txt`; the slimmer's `--inputs`
mode sums that whole slice's raw counts into ONE output. A `.txt` with 120 files
and the default `BATCH=50` becomes a cluster of `ceil(120/50)=3` jobs. Output:

```text
<OUTDIR>/<txtfile stem>/<txtfile stem>_<ClusterId>_<ProcId>.root
```

i.e. each samplelist `.txt` gets its own subdirectory under `OUTDIR`, with one
merged-slice efficiency-map ROOT per condor job inside it (the
`_<ClusterId>_<ProcId>` suffix keeps concurrent and resubmitted jobs for the
same `.txt` from writing the same file).

## What the maps are (selection, binning, process groups)

- **Jets entering the efficiency** (`--selection analysis`, the default): the jets of the events that pass the full
  analysis event selection, with **no b-tag selection** (BTV recommendation). The slimmer runs the framework's own
  `build_objects` + `apply_selection` (triggers, noise filters, lepton/tau/photon/jet multiplicities, recoil, leading-jet
  pT, Δφ(jet,MET), MET quality; JEC-corrected jet pT, jet ID, lepton cleaning), so it needs the repo and its
  `data/corrections` on the job node (the job already sets `PYTHONPATH` to the repo). `--selection loose` gives the old
  preselection (MET > 100 or recoil > 200, cleaned jets). Each file is read in chunks (`--step-size`, default 50000 events).
- **Binning**: 6 signed-η bins (−2.5, −1.5, −0.5, 0, 0.5, 1.5, 2.5) and the BTV recommended pT bins
  `[20, 30, 50, 70, 100, 140, 200, 300, 600, 1000]` (the corrections read the edges from the map file, so older maps with
  the previous binning still work).
- **Process groups**: each input file is labelled with a group from `btagging.efficiency_groups` in the year config
  (sample-name prefixes: ttbar, singletop, vjets, diboson, higgs, qcd, signal), inferred from the file name or its path;
  `--process-group NAME` forces one group for all the inputs. The slimmer writes the inclusive count histograms and a copy
  per group (`<name>__<group>`); the maker sums them separately and writes the inclusive map
  (`hist_<flavor>_efficiency_<wp>`) plus one map per group (`hist_<flavor>_efficiency_<wp>__<group>`). A sample whose name
  matches no group only enters the inclusive map. To use the per-group maps in the analysis set
  `btagging.efficiency_per_group: true` in the year config (a sample without a group, or a group missing from the file, falls
  back to the inclusive map).

## Files

| File | Role |
|------|------|
| `run_slimmer.sh`  | Job executable: env setup, slice this ProcId's BATCH of files, run the slimmer, verify the write |
| `submit.sub`      | Per-`.txt` submit template; `queue $(NJOBS)`; vars injected by `submit_all.sh` |
| `submit_all.sh`   | Loops the joblist, one `condor_submit` per `.txt` → a separate cluster each |
| `make_joblist.sh` | Build `joblist.txt` from `data/samplelist/<era>/` (MC only, no data PDs) |

## Run

```bash
# 1. Grid proxy — XRootD reads inside the jobs need it. Put it under your AFS home
#    with the default voms name (x509up_u<uid>); submit.sub ships it to the sandbox:
voms-proxy-init --voms cms --valid 192:00 \
    --out /afs/cern.ch/user/${USER:0:1}/${USER}/private/x509up_u$(id -u)

# 2. Build the joblist for an era (all non-data samplelists, including signal)
condorJobs/btag-efficiency/make_joblist.sh 2024

# 3. Edit submit.sub:
#      REPO_DIR / OUTDIR  -> replace the /CHANGE/ME/ placeholders with your paths
#                            (OUTDIR must be job-visible: AFS or EOS).
#      Proxy_filename     -> x509up_u<your uid> (matches step 1). The proxy DIR
#                            auto-resolves from $(USER_INITIAL)/$ENV(USER).

# 4. Submit — one cluster per txt, ceil(NFILES/BATCH) jobs each (BATCH=50 default)
condorJobs/btag-efficiency/submit_all.sh
#    retune batch size:  BATCH=100 condorJobs/btag-efficiency/submit_all.sh
#                   or:  condorJobs/btag-efficiency/submit_all.sh <joblist> 100
```

`submit_all.sh` counts the ROOT lines in each `.txt`, computes
`NJOBS=ceil(NFILES/BATCH)`, creates `logs/` next to the scripts, and calls
`condor_submit` once per `.txt`, passing `TXTFILE` / `BATCH` / `NJOBS` /
`USER_INITIAL` / `LOGDIR` into `submit.sub` — so each `.txt` gets its own
`ClusterId` with `NJOBS` jobs.

The job sets up the software env itself (`source LCG_109 setup.sh` + repo `.local`
on `PYTHONPATH`), same pattern as `condorJobs/met_trigger/run_skim.sh`. The proxy
is shipped via `transfer_input_files` and `run_slimmer.sh` exports
`X509_USER_PROXY` from it before any XRootD read.

### Write verification + retry

EOS (via `eosxd` FUSE) has been observed to silently corrupt a small fraction of
sibling files written concurrently by many condor jobs into the same output
directory — the slimmer's own write can report success while a subset of
histogram keys in the file on disk decompress to garbage afterwards. `run_slimmer.sh`
re-opens and verifies every histogram key after writing, retrying the whole
slimmer run (up to 3x) before giving up; a job that still fails is held and
retried by Condor itself (`periodic_release`, also up to 3x).

## After the jobs finish

Per-job outputs land in `<OUTDIR>/<txtstem>/<txtstem>_<ClusterId>_<ProcId>.root`.
**No `hadd` step** — `scripts/btag/btag_efficiency_maker.py` sums raw counts directly
from every job's output across every sample in ONE call, writing a SINGLE merged
efficiency map (the `--inputs` glob spans every sample subdirectory at once):

```bash
python3 scripts/btag/btag_efficiency_maker.py \
    --inputs "<OUTDIR>/*/*.root" \
    --output <OUTDIR>/heavyflavor_efficiency_maps_2024.root
```

The maker skips (and clearly reports, then exits non-zero) any input file with a
corrupted histogram key instead of crashing on the first one — re-run the
corresponding condor job(s) for any file it flags, then re-run the maker. The maker prints the overall efficiency of the
inclusive map and of each process group; then set `btagging.efficiency_map` to the new file and, to use the group maps,
`btagging.efficiency_per_group: true`.

Quick local test on one NanoAOD file (about 30 s for 40k events):

```bash
python3 scripts/btag/btag_efficiency_slimmer.py --config configs/2024.yaml \
    --input /path/to/one_nanoaod.root --output /tmp/btageff_test.root --max-events 40000
python3 scripts/btag/btag_efficiency_maker.py --inputs /tmp/btageff_test.root --output /tmp/map_test.root
```

## Notes

- `CONFIG` is a job argument, so the same setup works for any era (2022/2023/2024).
- Bump `request_memory` / `request_cpus` / `+JobFlavour` in `submit.sub` if a
  batch is large/slow (default: 6000 MB, 4 cpus, `workday`).
- At the condor level, a failed job is held and re-run up to 3x (`periodic_release`).
