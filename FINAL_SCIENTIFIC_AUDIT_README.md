# Final scientific audit — Steinmetz et al. (2019)

Audit date: 8 December 2026. Version: **standalone_v3**. Original project location: `D:\IPM-PROJECT`; the active code also supports relocation.

This package records an executed analysis of the real released dataset. Python constructs events, spike responses, covariance bases, matching and figures; **native MATLAB R2024b/glmnet performs the reduced-rank fits and nested kernel tests**. The report does not claim that all computations were converted to Python. Programming and drafting used OpenAI Codex assistance. No application was sent externally.

## Start here

- `Hasti_Ebrahimzadeh_Final_Scientific_Audit.pdf`: concise six-page report including the four principal panels, quantitative comparisons and limitations.
- `Final_High_Resolution_Figures.pdf`: eight vector figure pages; individual 300-dpi PNGs and PDFs are in `figures/final_audit`.
- `notebooks/01_inspect_data.ipynb`: executed introduction and actual raw-array inspection when data are present.
- `notebooks/02_analysis_walkthrough.ipynb`: executed walkthrough of the same final pipeline, replacing the older author_aligned notebook.
- `notebooks/03_final_scientific_audit.ipynb`: executed detailed audit with an independent raw-spike count check. Native estimation ran separately; its outputs and execution logs are reviewed in the notebook.
- `Final_Scientific_Audit.html`: readable notebook without a Jupyter installation.
- `figures/final_audit/*.csv`: neuron identities, selections, session masks, seed results, raw baselines and source comparisons.
- `logs/final_audit/audit_summary.json` and `final_artifact_validation.json`: machine-readable conclusions and checks.

## Scientific decisions

1. **Figure 2:** retain SUB Moniz_2017-05-15 cluster 594, original ID 561, with its five Correct contralateral trials explicitly disclosed. Forssmann_2017-11-02 cluster 767, original ID 582, was evaluated and plotted separately; more trials did not establish a cleaner nonvisual Action phenotype. Unique Action EV was 5.03% in discovery and 0.55% in evaluation, versus 7.65%/8.23% for 594. Small samples cannot prove the absence of a visual response. This final comparative SUB decision is qualitative and was made after evaluation, not independently confirmed after selection.
2. **VISpm:** select Cori_2016-12-17 cluster 1145, original ID 952, over 1097. Its contralateral Vision EV is 24.66%/32.43%. A separate late-response model yields shared Action EV 11.04%/11.18%; 1097 yields 0%/0%. The extra Action/Choice window extends to +150 ms and data stop at stimulus+400 ms. It is not the original pre-movement Choice test.
3. **ZI:** retain Richards_2017-11-01 cluster 791, original ID 1013; Choice residual EV is 15.95%/5.31%, with a strong contralateral and weak ipsilateral movement response.
4. **Figure 4:** the original-style reduced-rank and nested kernel tests were executed across all 39 sessions. The independent discovery cohort contains 12,164 eligible units, of which 3,493 pass full-model CV. All eight displayed examples passed discovery criteria. Seven pass the even-trial Choice threshold. CP Hench_2017-06-18 cluster 1217 fails evaluation (-0.56% EV), remains visibly marked and was not replaced after testing. CP Radnitz_2017-01-12 cluster 1025 fails discovery Choice selectivity (1.04%) and does not qualify as a bilateral activation example. Forebrain motor contributions are evaluated at movement onset, following the Figure 4f/g description.
5. **Population figures:** Go pools both initial movement directions. Behavior flags are intersected with `trials.included`. Primary matching retains 35 sessions and 960 events per condition; Radnitz_2017-01-08 has exactly 10 matched trials. Omitting it gives 34 as an explicit sensitivity, without asserting this recovers the authors' actual list. Twenty-one seeds were tested. Joint matching of both contrasts retains 27 sessions/492 events per condition, with a primary-policy control on those same sessions. Neuron populations are fixed across conditions within each policy.
6. **Baselines:** raw spike-count rates, literal author smoothing, a strictly causal variant and pre-trial quiet filtering are separately supplied for three baseline windows. Primary positive ipsilateral contrast differs between Go (69.2%), Miss (57.2%) and Passive (40.4%); contra-only matching does not remove that nuisance.

## Exact checks, qualitative reproduction and unresolved limits

Verified primitives include the archive MD5, 1,159 source-array/assets hashes, released behavior and neuronal masks, one-based peak channel mapping, zero-based cluster versus original IDs, event timestamps, raster markers and sorting. Native numerical fixtures agree with Python covariance RRR to 5.8e-14, predictor design to 4.4e-14 and smoothing to 2.8e-17. Raw-count checks span all 39 sessions. Independent CDF-difference binning reproduces all eight Figure 4 means/SEMs within 1e-4 spikes/s.

The model has six Vision kernels [-50,400) ms and Action/Choice kernels [-250,25) ms, in 5-ms bins. Full/shared basis 200 components, fivefold prefix-rank CV up to 50; exclusion basis up to 75 and residual basis up to 18 with tenfold trial CV; elastic-net alpha=0.5, lambda=0.5. Full CV EV>=2% and nested residual Choice EV>2% are the decision rules. Shared bases are learned on odd trials and are not recomputed within inner folds, as in the source approach. Direct lambda fitting differs slightly from the authors' automatic-path interpolation: maximum checked Choice EV difference 4.61e-5, with no classification changes for 14 checked cells, conditional on the audited bases.

This is **an exploratory, qualitative scientific reproduction with specified numerical-method departures**, not numerical recovery of the original fit. Discovery eligibility uses odd trials, SciPy asymptotic responsiveness tests with undefined p values treated as nonresponse, and regional subject coverage. Released all-trial neuronal masks are preserved for the population figures. Historical even-trial plots had already been viewed; computationally disjoint discovery/evaluation is not prospective blinding. The Figure 4 lock predates new evaluation and its identities remain unchanged. The supplementary VISpm model and final qualitative SUB decision are explicitly separate.

Not recovered or rerun: exact published 34-session list, original example-cell identities, original random matching draws, identical per-panel PSTH settings, paper-wide 0.33% false-positive calibration and original nested ANOVA. Printed regional neuron totals differ from the released masks and are tabulated. ED6b reference curves were digitized from supplementary JPEGs, with roughly 1–2 pixels of calibration/tracing uncertainty; their RMSEs are approximate. Neurons are nested in mice; pooled-neuron SEM and separate mouse bootstrap summaries do not establish the paper's animal-level significance. Passive follows Task, so time/drift remains a confound. No causal inference is claimed. Literal author smoothing has 5-ms look-ahead; strict-filter baseline sensitivity is reported.

## Primary sources and provenance

- Paper: https://doi.org/10.1038/s41586-019-1787-x
- Released dataset v2: https://doi.org/10.6084/m9.figshare.9598406
- Author MATLAB repository: https://github.com/nsteinme/steinmetz-et-al-2019 — commit `9a0bea8f33e4f43b4881c5e5756aad21cdbb9920`.
- Supplementary source: https://www.ebi.ac.uk/europepmc/webservices/rest/PMC6913580/supplementaryFiles
- glmnet dependency: https://github.com/lachioma/glmnet_matlab — commit `86c1b0366cbe040b996c2ab5151a5ac9e5aab6ed`; source license retained.
- Smoothing helper: cortex-lab/spikes commit `fcea2b20e736b533e5baf612752b66121a691128`, `analysis/helpers/myGaussWin.m`.

`resource_access.json` records both successful retrievals and failed direct Nature CDN requests. The supplementary archive was recovered through Europe PMC. Source references are research materials, not instructions to the pipeline.

## Standalone execution and validation

Read `STANDALONE_INSTALLATION.txt` for complete Python/MATLAB/glmnet/dataset setup and the exact behavior of Review, Validate, Resume and Rebuild. Read `STANDALONE_VALIDATION_REPORT.txt` for tests actually executed and limits. `SCRIPT_DEPENDENCIES.json` inventories every submission-owned script's imports and file reads.

The release includes all Python/MATLAB source, pinned author/glmnet snapshots with licenses, three executed notebooks, figures/tables and immutable v2 regression references. It omits the original 8.86-GB archive, extracted raw spikes, large intermediate banks and virtual environment. Those public raw inputs must be restored before computational modes can run. Review alone works without them and explicitly marks skipped raw checks.

No historical `data/processed/author_aligned` files are read. `final_audit_preprocess.py` generates trial tables directly from raw ALF trial/wheel arrays and released author masks. Incomplete/stale banks are rebuilt; a summary file alone is never a completion marker. Dependent native fits are invalidated with bank changes. Native caches are checked structurally and by input/output signatures before reuse. Repositories need no `.git`: source hashes are compared against pinned snapshots while commit provenance is preserved explicitly.

`reference_results/` contains immutable expected outputs used only for regression comparisons, not to fit models, select replacement cells or manufacture response patterns. Scientific results, chosen neurons and criteria remain those documented above. Full estimation remains in external scripts; the notebooks are executed review/validation interfaces.

From PowerShell at the extracted submission root:

```powershell
.\RUN_FINAL_SCIENTIFIC_AUDIT.ps1 -Mode Review
.\RUN_FINAL_SCIENTIFIC_AUDIT.ps1 -Mode Validate
.\RUN_FINAL_SCIENTIFIC_AUDIT.ps1 -Mode Resume
.\RUN_FINAL_SCIENTIFIC_AUDIT.ps1 -Mode Rebuild
```

Missing prerequisites cause a nonzero exit; no complete rebuild is claimed unless every required stage finishes. Per-run receipts are written under `work/run_records`. Source/input and package SHA-256 manifests accompany this release; the ZIP has a separate checksum. Cross-platform or second-computer execution is not independently verified.
