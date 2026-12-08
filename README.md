# Steinmetz 2019 — Neural Data Analysis

Reproducible analysis of stimulus-, movement- and choice-related activity in the released Steinmetz et al. (2019) mouse dataset.

Prepared by **Hasti Ebrahimzadeh Navabi**, Biomedical Engineering, Amirkabir University of Technology. Programming and drafting used OpenAI Codex assistance. This is a documented scientific reconstruction with new example cells and explicit limitations; exact recovery of the original published cohort is not claimed.

## Start here

- [Scientific report (six-page PDF)](Hasti_Ebrahimzadeh_Final_Scientific_Audit.pdf)
- [High-resolution figures](Final_High_Resolution_Figures.pdf)
- [Executed analysis notebooks](notebooks/)
- [Installation and execution modes](STANDALONE_INSTALLATION.txt)
- [Final reproducibility audit](STANDALONE_VALIDATION_REPORT.txt)
- [Detailed methods and scientific limitations](FINAL_SCIENTIFIC_AUDIT_README.md)

## Implementation

Python constructs trial tables directly from raw ALF arrays and released author masks, prepares predictors and covariance bases, performs contrast matching, and generates figures. **Native MATLAB/glmnet performs reduced-rank regression and nested Vision, Action and Choice tests.** The notebooks review executed computations and run checks; full model estimation is performed by the external scripts and runner.

The supported tested setup is Windows x64, PowerShell 7, Python 3.13.9 and MATLAB R2024b. MATLAB is required for fitting, while Review uses Python and bundled results.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-final-audit.txt -r requirements-final-audit-report.txt
.\RUN_FINAL_SCIENTIFIC_AUDIT.ps1 -Mode Review
```

After restoring the official dataset and installing/licensing MATLAB, use `-Mode Resume`, `-Mode Validate` or `-Mode Rebuild` as described in the installation guide. The original 8.86-GB archive, extracted raw spikes, virtual environment and large computational banks are deliberately excluded. Compact review files are not complete computational caches; Resume/Rebuild generates and validates them from raw data.

## Validation and interpretation

The clean computational rebuild completed all 39 sessions. Comparisons of 390 native outputs found a maximum numerical difference of zero against the previous project results. All 96 canonical scientific assets are preserved. Missing/corrupt caches, source hashes and prerequisites were tested; execution scopes and unperformed checks are reported in the audit.

Seven of eight frozen Figure 4 examples pass the even-trial Choice criterion; **CP 1217 remains visibly unconfirmed**. The **35-versus-34 session discrepancy is unresolved**. Inner-fold bases are not relearned, historical plots had been viewed, and the paper-wide false-positive calibration and original nested ANOVA were not rerun. Read the report before interpreting these figures as formal replication of the publication.

## Sources and attribution

- Paper: [Steinmetz et al., Nature (2019)](https://doi.org/10.1038/s41586-019-1787-x)
- Data: [released dataset](https://doi.org/10.6084/m9.figshare.9598406)
- Author code: [nsteinme/steinmetz-et-al-2019](https://github.com/nsteinme/steinmetz-et-al-2019)
- glmnet dependency: [lachioma/glmnet_matlab](https://github.com/lachioma/glmnet_matlab)

Upstream source and licenses are retained in `references/`; pinned commits and file hashes are recorded in `resources/reference_provenance.json`. See [third-party notices](THIRD_PARTY_NOTICES.md).

This GitHub edition preserves the audited scientific source and outputs. Machine-specific paths in execution metadata/notebook outputs are replaced with placeholders; numerical outputs and source cells are unchanged. The included final audit report describes the original standalone-v3 ZIP and its checksum. `REPOSITORY_SHA256.json` describes this GitHub edition; the separate original `PACKAGE_SHA256.json` describes the original submission payload before publication metadata redaction.
