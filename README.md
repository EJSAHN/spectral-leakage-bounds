# Quantifying Intra-Group Validation Leakage, Blind Duplicate Auditing Limits, and Specimen-versus-Scan Allocation in Plant and Agri-Food Spectroscopy

Reproducible analysis code, locally frozen SHA-256 pre-analysis protocols, expanded diagnostic stress tests, machine-readable results, and publication figure scripts for:

> **Quantifying intra-group validation leakage, blind duplicate auditing limits, and specimen-versus-scan allocation in plant and agri-food spectroscopy**
>
> Ezekiel Ahn, Insuck Baek, Moon S. Kim, and Lyndel W. Meinhardt

## Overview

This repository provides the core chemometric library, numerical unit tests (`UT1`-`UT4`), 4-dataset pilot calibration, 16-dataset external validation benchmark, expanded stress tests, and publication figure generators evaluating:

1. **Proposition 1 (Unlabeled Orthogonal-Block Ghost Benchmark & Baseline Comparisons):** Closed-form Sherman-Morrison ridge benchmark using unlabeled multivariate spectral intraclass correlation (ICC) and replicate multiplicity (reducing to Spearman-Brown reliability at `lambda = 0`), benchmarked against real-target CV inflation, group-permuted null-label Ghost performance across PLS-DA/PLS-R, Ridge, RBF-SVM, and Random Forest, single-factor baselines (`ICC`, `mean_r`, `q_bar`), grouping-unit taxonomy (`K = 8` specimen/batch vs. `K = 8` plot/species/site), and tissue-stratified Pine FT-IR analysis.
2. **Metadata-Free Blind Auditing vs. Duplicate QC:** Matched-space PC-permutation TSCI and TWO-NN (`TSCI_d2`) auditing across unmatched full-vs-1-scan designs (including the naive row-count `N` confounding baseline and empirical nominal control FPR), 10-repeat size-matched (`M` vs. `M`) biological replicate tests at `r = 2` and `r = 3` with out-of-sample leave-one-dataset-out (LODO) thresholds, and controlled size-matched exact and 1%-jitter near-duplicate stress tests.
3. **Cost-Regime Specimen-versus-Scan Frontier & Isolated Preprocessing Leakage:** Out-of-group evaluation of pooled (primary) and averaged (secondary) Ridge and PLS learners across four cost regimes (`kappa in {0, 5, 10, 20}`), plus isolated group-blocked CV decomposition of unsupervised scaling+PCA, nested/fixed-LV univariate `SelectKBest(25)` screening, outer-CV PLS latent-variable tuning, and combined screening + tuning.

## Pre-Analysis Protocol Transparency

- **Split lock (`protocol/dataset_split_lock.json`, LF SHA-256):** `319f3d9d40747233a7cae742f0e0b4529bab4ce58d22e0e2f2d391af53a12adb`
- **Initial pre-analysis protocol (`protocol/preanalysis_protocol.json`, LF SHA-256):** `d8163cf6d05880eabaebbacb78a2368c0f4c50a32c69d1577f96d84de3eddd09`
- **Post-freeze protocol amendment (`protocol/protocol_amendment_v2.json`, LF SHA-256):** `a46b1db2d6020db56e9fb3d6dfc2449d54cec28281494dd2cb3e0d727ac17c38`
- **Disclosure:** The split lock and initial protocol were cryptographically frozen locally via SHA-256 (LF line endings enforced via `.gitattributes`) after 4-dataset pilot calibration and preserved byte-for-byte; they were **not** externally registered on OSF. `protocol_amendment_v2.json` documents post-freeze parser corrections (`eco_sierra_fresh` 363 individual leaf-clip replicates and `zen_pea_forage` VNIR-SWIR modality label), read-only harmonized array SHA-256 verification (`data/processed/expected_harmonized_sha256.json`), and the distinction between locked confirmatory analyses and post-freeze exploratory diagnostics (`scripts/expanded_diagnostics.py`).

## Quick Start

```bash
pip install -r requirements.txt

# 1. Verify numerical unit tests (UT1-UT4) with no external downloads
python run_all.py --mode unit-tests

# 2. Regenerate Figures 1-4 from archived machine-readable results
python run_all.py --mode figures

# 3. Full end-to-end reproduction (fetches & SHA-256-verifies 20 public archives, runs pilot, held-out, diagnostics, and figures)
python run_all.py --mode full
```

## Repository Layout

- `config.json` — Dataset manifest, canonical source URLs, and cross-validation parameters.
- `run_all.py` — Unified CLI entrypoint (`--mode unit-tests | figures | full`).
- `scripts/fetch_sources.py` — Third-party archive downloader, read-only SHA-256 verifier against `data/raw/expected_sha256.json`, and tabular harmonizer.
- `scripts/spectral_leakage_lib.py` — Core library implementing Proposition 1, QR/SVD/nested-PLS solvers, matched-space TSCI/TWO-NN audits, multi-cost budget frontiers, isolated preprocessing leakage contrasts, and exact sign-flip inference.
- `scripts/unit_tests_and_pilot.py` — Numerical unit tests (`UT1`-`UT4`), 4-dataset pilot calibration, and read-only protocol SHA-256 verification.
- `scripts/locked_external_validation.py` — External 16-dataset primary validation runner.
- `scripts/expanded_diagnostics.py` — Single-factor Proposition 1 baselines, tissue-stratified Pine FT-IR verification, size-matched multi-`r` LODO & duplicate-injection audits, multi-cost (`kappa = 0, 5, 10, 20`) pooled/averaged Ridge & PLS frontiers, and scaling-isolated nested/fixed-LV screening decomposition.
- `scripts/sklearn18_sensitivity.py` — Post-freeze `scikit-learn >= 1.8.0` `StratifiedGroupKFold(shuffle=True)` primary PLS splitter sensitivity and 19-sheet `Supplementary_Data_S1_Spectral_Leakage_Audit.xlsx` builder.
- `scripts/generate_figures.py` — Publication figure generator (`300 DPI PNG` + TrueType vector `PDF`) with PyMuPDF font/geometry audit.
- `protocol/` — Locally frozen LF JSON split lock, pre-analysis protocol, and `.sha256` digests.
- `data/` — Checksum manifest (`data/raw/expected_sha256.json`), excluded candidate log, and harmonized dataset catalog (third-party raw files are excluded via `.gitignore` and retrieved directly from primary repositories).
- `results/` — Machine-readable CSV/JSON outputs and 19-sheet `Supplementary_Data_S1_Spectral_Leakage_Audit.xlsx`.
- `figures/` — Publication figures (`Figure1`-`Figure4`, PDF and PNG) and `FIGURE_PDF_AUDIT.json`.

## Third-Party Open Dataset Provenance (20 Independent Archives)

Third-party spectral archives are not redistributed in this repository; `scripts/fetch_sources.py` downloads each file directly from its primary repository and validates its SHA-256 digest read-only against `data/raw/expected_sha256.json`.

| Dataset | Split | Modality | Grouping unit | Task | N | p | G | Canonical DOI / EcoSIS ID | License |
|---|---|---|---|---|---:|---:|---:|---|---|
| Pollen ATR-FTIR | pilot | ATR-FTIR | Specimen replicate (Spec.) | CLF | 417 | 571 | 175 | `10.5061/dryad.f4v0s` | CC0-1.0 |
| Wood Pulp NIR | pilot | NIR | Specimen replicate (Spec.) | REG | 431 | 146 | 54 | `10.5281/zenodo.21789850` | CC-BY-4.0 |
| Potato PVY | pilot | VNIR-SWIR | Individual plant (Spec.) | CLF | 474 | 2,151 | 80 | `ecosis:3c34826f-b264-473a-83aa-aa729bcd91db` | Public Domain |
| LOPEX93 Leaves | pilot | VNIR-SWIR | Leaf sample lot (Spec.) | REG | 320 | 2,101 | 64 | `ecosis:13aef0ce-dd6f-4b35-91d9-28932e506c41` | Open |
| Pine FT-IR | heldout | FT-IR | Individual tree (2 tissues) (Spec.) | CLF | 500 | 899 | 100 | `10.5281/zenodo.17708464` | CC-BY-4.0 |
| Edible Oils Raman | heldout | Raman | Oil x batch replicate (Spec.) | CLF | 560 | 916 | 56 | `10.5281/zenodo.15279321` | CC-BY-4.0 |
| Bacteria NIR | heldout | NIR | Strain x culture replicate (Spec.) | CLF | 2,707 | 257 | 42 | `10.5281/zenodo.10523185` | CC-BY-4.0 |
| Squash Stress | heldout | VNIR-SWIR | Field plot (multi-leaf) (Plot/Sp.) | CLF | 517 | 2,151 | 18 | `10.21232/RLmYbmE3` | CC-BY-4.0 |
| Maize Varieties | heldout | VNIR-SWIR | Field plot (2 scans) (Plot/Sp.) | CLF | 288 | 2,151 | 144 | `ecosis:c0e238ea-5b23-452c-bc40-f0cfe2c6f032` | Open |
| Hardwood Seedlings | heldout | VNIR-SWIR | Individual seedling (Spec.) | CLF | 987 | 2,151 | 235 | `10.21232/bCRYo6R2` | Open |
| UK Grassland | heldout | VNIR-SWIR | Date x species cluster (Plot/Sp.) | CLF | 1,100 | 2,151 | 221 | `ecosis:c2d8ef33-6b47-4b8d-8ee1-d608901a9308` | Open |
| Knotweed Species | heldout | VNIR-SWIR | Individual cane stem (Spec.) | CLF | 483 | 2,001 | 81 | `ecosis:006a9bb7-ee4a-4335-b1bf-43dbe3cf6b32` | ODC-Open |
| Timber MicroNIR | heldout | MicroNIR | Timber lamella specimen (Spec.) | REG | 1,035 | 125 | 108 | `10.5281/zenodo.4736103` | CC-BY-4.0 |
| Pea Forage | heldout | VNIR-SWIR | Field plot (3 leaves) (Plot/Sp.) | REG | 216 | 994 | 72 | `10.5281/zenodo.7809305` | CC-BY-4.0 |
| Paddy Rice N | heldout | VNIR-SWIR | Field plot (N treatment) (Plot/Sp.) | REG | 567 | 1,451 | 96 | `ecosis:cc09d078-ff74-4a1a-a79f-3e1655abdbf8` | Open |
| ANGERS Leaves | heldout | VNIR-SWIR | Taxonomic species (Plot/Sp.) | REG | 276 | 2,051 | 43 | `ecosis:2231d4f6-981e-4408-bf23-1b2b303f475e` | Open |
| Sierra Leaves | heldout | VNIR-SWIR | Plant specimen (sample_id) (Spec.) | REG | 363 | 2,151 | 35 | `ecosis:0c23c6f5-6fdc-48a7-8977-40354c9f948d` | ODC-Open |
| Dune Grassland | heldout | VNIR-SWIR | Field plot (multi-species) (Plot/Sp.) | REG | 256 | 2,151 | 50 | `10.21232/9nr6-sq54` | Open |
| Talladega Trees | heldout | VNIR-SWIR | Individual canopy tree (Spec.) | REG | 156 | 992 | 59 | `10.21232/kRB5Gjgi` | Public Domain |
| Andean Flora | heldout | VNIR-SWIR | Geographic elevation site (Plot/Sp.) | REG | 858 | 895 | 40 | `10.5061/dryad.2ngf1vhtt` | CC0-1.0 |

## License

Code and documentation in this repository are released under the **MIT License** (`LICENSE`). Third-party datasets retain their respective upstream licenses listed above.
