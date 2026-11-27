import os
import sys
from pathlib import Path

_ENV_ROOT = Path(sys.executable).resolve().parent
for _sub in ("Library\\bin", "Library\\mingw-w64\\bin", "DLLs"):
    _p = _ENV_ROOT / _sub
    if _p.exists():
        os.environ["PATH"] = str(_p) + os.pathsep + os.environ.get("PATH", "")
        if hasattr(os, "add_dll_directory"):
            os.add_dll_directory(str(_p))
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import importlib
import json
from collections import defaultdict
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.utils import check_random_state
from sklearn.utils.validation import column_or_1d

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
ing = importlib.import_module("fetch_sources")
lib = importlib.import_module("spectral_leakage_lib")
ev5 = importlib.import_module("locked_external_validation")

CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
RES = ROOT / "results"


class StratifiedGroupKFoldFixed18(StratifiedGroupKFold):
    """Exact scikit-learn >= 1.8.0 StratifiedGroupKFold(shuffle=True) group-index shuffling fix."""

    def _iter_test_indices(self, X, y, groups):
        rng = check_random_state(self.random_state)
        y = column_or_1d(np.asarray(y))
        _, y_inv, y_cnt = np.unique(y, return_inverse=True, return_counts=True)
        n_classes = len(y_cnt)
        _, groups_inv, groups_cnt = np.unique(groups, return_inverse=True, return_counts=True)
        y_counts_per_group = np.zeros((len(groups_cnt), n_classes))
        for class_idx, group_idx in zip(y_inv, groups_inv):
            y_counts_per_group[group_idx, class_idx] += 1
        y_counts_per_fold = np.zeros((self.n_splits, n_classes))
        groups_per_fold = defaultdict(set)
        group_ids = np.arange(len(groups_cnt))
        if self.shuffle:
            rng.shuffle(group_ids)
        sorted_groups_idx = group_ids[
            np.argsort(-np.std(y_counts_per_group[group_ids], axis=1), kind="mergesort")
        ]
        for group_idx in sorted_groups_idx:
            group_y_counts = y_counts_per_group[group_idx]
            best_fold = self._find_best_fold(
                y_counts_per_fold=y_counts_per_fold,
                y_cnt=y_cnt,
                group_y_counts=group_y_counts,
            )
            y_counts_per_fold[best_fold] += group_y_counts
            groups_per_fold[best_fold].add(group_idx)
        for i in range(self.n_splits):
            yield [idx for idx, g_idx in enumerate(groups_inv) if g_idx in groups_per_fold[i]]


def classify_confirmatory_status(key: str) -> str:
    locked_exact = {
        "H1a_real_delta_PLS", "H1a_real_delta_PLS_clf", "H1a_real_delta_PLS_reg",
        "H1a_real_delta_Ridge", "H1a_real_delta_SVM", "H1a_real_delta_RF",
        "H1b_ghost_random_PLS", "H1b_ghost_group_PLS", "H1b_ghost_diff_PLS",
        "H1b_ghost_random_Ridge", "H1b_ghost_group_Ridge", "H1b_ghost_diff_Ridge",
        "H1b_ghost_random_SVM", "H1b_ghost_group_SVM", "H1b_ghost_diff_SVM",
        "H1b_ghost_random_RF", "H1b_ghost_group_RF", "H1b_ghost_diff_RF",
        "H2_prop1_PLS", "H2_prop1_Ridge", "H2_prop1_SVM", "H2_prop1_RF",
        "H4_Ridge_kappa0_pool_r1_vs_r3", "H4_Ridge_kappa0_avg_r1_vs_r3",
        "H5_preproc_unsup_pca", "H5_preproc_global_tune", "H5_preproc_sup_selectk_combined",
    }
    if key in locked_exact:
        return "Locked"
    return "Post-freeze"


def main():
    # 1. Re-run harmonization metadata (enforces read-only expected_harmonized_sha256.json!)
    print("=== 1. UPDATE CATALOG METADATA (SIERRA Plant specimen (sample_id)) ===", flush=True)
    ing.main()

    # 2. Remove stale legacy H3 CSV if present
    legacy_h3 = RES / "heldout_theorem2_tsci_per_dataset.csv"
    if legacy_h3.exists():
        legacy_h3.unlink()
        print("  [CLEAN] Removed stale legacy heldout_theorem2_tsci_per_dataset.csv", flush=True)

    # 3. Independently compute scikit-learn >= 1.8.0 StratifiedGroupKFold(shuffle=True) sensitivity on primary PLS
    print("\n=== 2. COMPUTE SCIKIT-LEARN 1.8.0 SPLITTER SENSITIVITY (PRIMARY PLS, K=16) ===", flush=True)
    orig_sgkf = lib.StratifiedGroupKFold
    df_real = pd.read_csv(RES / "heldout_theorem1_real_cv.csv")
    pls_172 = df_real[df_real["model"] == "PLS"].set_index("slug")

    sens_rows = []
    try:
        lib.StratifiedGroupKFold = StratifiedGroupKFoldFixed18
        for idx, slug in enumerate(CFG["heldout_datasets"]):
            ds = ing.load_dataset(slug)
            X, groups, y, task, audit = ds["X"], ds["groups"], ds["y"], ds["task"], ds["audit"]
            r172 = pls_172.loc[slug]
            if task == "clf":
                seed = CFG["random_seed"] + 5000 + idx * 1000
                r_sc, g_sc = [], []
                for rep in range(CFG["n_repeats_real"]):
                    res_r = lib.run_cv_once(X, groups, y, task, "PLS", "random", CFG["n_folds"], seed + rep * 31, len(ds["classes"]))
                    res_g = lib.run_cv_once(X, groups, y, task, "PLS", "group", CFG["n_folds"], seed + rep * 31, len(ds["classes"]))
                    r_sc.append(res_r["primary"])
                    g_sc.append(res_g["primary"])
                rand_18 = round(float(np.mean(r_sc)), 6)
                grp_18 = round(float(np.mean(g_sc)), 6)
                d_18 = round(float(np.mean(np.array(r_sc) - np.array(g_sc))), 6)
            else:
                # Regression uses GroupKFold (unaffected by StratifiedGroupKFold fix)
                rand_18 = float(r172["random_score_mean"])
                grp_18 = float(r172["group_score_mean"])
                d_18 = float(r172["delta_real_mean"])
            sens_rows.append({
                "slug": slug,
                "short_name": audit["short_name"],
                "modality": audit["modality"],
                "task": task,
                "random_score_172": float(r172["random_score_mean"]),
                "group_score_172": float(r172["group_score_mean"]),
                "delta_real_172": float(r172["delta_real_mean"]),
                "random_score_180": rand_18,
                "group_score_180": grp_18,
                "delta_real_180": d_18,
                "delta_shift_180_minus_172": round(d_18 - float(r172["delta_real_mean"]), 6),
            })
            print(
                f"  {slug:20s} ({task.upper()}) | 1.7.2 delta={float(r172['delta_real_mean']):+.6f} | "
                f"1.8.0 delta={d_18:+.6f}",
                flush=True,
            )
    finally:
        lib.StratifiedGroupKFold = orig_sgkf

    df_s18 = pd.DataFrame(sens_rows)
    df_s18.to_csv(RES / "heldout_h1_sklearn18_sensitivity.csv", index=False)

    # 4. Update heldout_confirmatory_hypotheses.json/.csv with sklearn 1.8.0 sensitivity + Status column
    conf = json.loads((RES / "heldout_confirmatory_hypotheses.json").read_text(encoding="utf-8"))
    for key_s, sub_df in [
        ("H1a_real_delta_PLS_sklearn18_all", df_s18),
        ("H1a_real_delta_PLS_sklearn18_clf", df_s18[df_s18["task"] == "clf"]),
        ("H1a_real_delta_PLS_sklearn18_reg", df_s18[df_s18["task"] == "reg"]),
    ]:
        st = lib.exact_sign_flip_pvalue(sub_df["delta_real_180"])
        st["random_mean"] = float(sub_df["random_score_180"].mean())
        st["group_mean"] = float(sub_df["group_score_180"].mean())
        conf[key_s] = st

    (RES / "heldout_confirmatory_hypotheses.json").write_text(
        json.dumps(conf, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    df_conf = pd.DataFrame([
        {"hypothesis_metric": k, "status": classify_confirmatory_status(k), **v}
        for k, v in conf.items()
    ])
    df_conf.to_csv(RES / "heldout_confirmatory_hypotheses.csv", index=False)

    print(
        f"\n  [SUMMARY 1.8.0] CLF={conf['H1a_real_delta_PLS_sklearn18_clf']['mean']:+.6f} "
        f"({conf['H1a_real_delta_PLS_sklearn18_clf']['wins']}/8) | "
        f"REG={conf['H1a_real_delta_PLS_sklearn18_reg']['mean']:+.6f} "
        f"({conf['H1a_real_delta_PLS_sklearn18_reg']['wins']}/8) | "
        f"ALL={conf['H1a_real_delta_PLS_sklearn18_all']['mean']:+.6f} "
        f"({conf['H1a_real_delta_PLS_sklearn18_all']['wins']}/16, P={conf['H1a_real_delta_PLS_sklearn18_all']['p_signflip']:.6e})",
        flush=True,
    )

    # 5. Rebuild complete 19-sheet Supplementary Data S1 Excel (4 authors, Status column, H1_Sklearn18_Sensitivity)
    cat = pd.read_csv(DATA_PROC / "dataset_catalog.csv")
    raw_ck = json.loads((DATA_RAW / "expected_sha256.json").read_text(encoding="utf-8"))
    df_raw_ck = pd.DataFrame([{"filename": k, **v} for k, v in raw_ck.items()])
    df_excl = pd.read_csv(ROOT / "data" / "EXCLUDED_DATASETS_LOG.csv")
    df_pilot = pd.read_csv(RES / "pilot_calibration_results.csv")
    ut_j = json.loads((RES / "unit_tests_report.json").read_text(encoding="utf-8"))
    df_ut = pd.DataFrame([{"test": k, "status": v["status"], "details_json": json.dumps(v)} for k, v in ut_j.items()])

    wb = Workbook()
    ws0 = wb.active
    ws0.title = "README_Legend"
    readme_rows = [
        ["Supplementary Data S1: Intra-Group Spectral Validation Leakage Audit (05_spectral_leakage_bounds)"],
        ["Authors", "Ezekiel Ahn, Insuck Baek, Moon S. Kim, and Lyndel W. Meinhardt"],
        ["Execution Environment", "Primary analyses executed in Python 3.12 with scikit-learn 1.7.2; sheet H1_Sklearn18_Sensitivity adds post-freeze sensitivity using the revised scikit-learn >= 1.8.0 StratifiedGroupKFold(shuffle=True) group-index shuffling behavior."],
        ["Protocol & Revision Transparency", "Local SHA-256 pilot split lock & pre-analysis protocol (not externally registered on OSF), preserved byte-for-byte alongside SHA-256-verified protocol_amendment_v2.json and read-only expected_harmonized_sha256.json."],
        ["Sheet", "Contents"],
        ["Dataset_Catalog", "Metadata, grouping unit category, target description, canonical DOIs, licenses, and harmonized array SHA-256 across all 20 datasets."],
        ["Raw_File_Checksums", "File-level SHA-256 digests (disk and uncompressed for .gz) and canonical download URLs for every third-party raw archive."],
        ["Excluded_Candidates", "26 scouted candidate datasets excluded prior to analysis with explicit exclusion criteria."],
        ["Unit_Tests", "Verification metrics for UT1-UT4 (Proposition 1 Sherman-Morrison exactness, synthetic Gaussian TSCI null FPR, fold-invariance & QR/SVD equivalence, exact sign-flip)."],
        ["Pilot_Calibration", "Calibration diagnostics on the 4 pilot datasets conducted prior to protocol freeze."],
        ["Heldout_ICC_Summary", "Unlabeled spectral ICC (SNV, autoscaled, SG1), effective dimensionality, sibling leakage probability, and Proposition 1 orthogonal-block ridge benchmarks across K=16 held-out datasets."],
        ["Prop1_Real_vs_Group_CV", "Real-target 5-fold Random vs. Group-blocked CV across PLS, Ridge, RBF-SVM, and Random Forest (5 repeats each, primary scikit-learn 1.7.2)."],
        ["H1_Sklearn18_Sensitivity", "Post-freeze splitter sensitivity comparing primary PLS Random vs. Group-blocked CV under scikit-learn 1.7.2 vs. revised >= 1.8.0 StratifiedGroupKFold(shuffle=True)."],
        ["Prop1_Ghost_Accuracy", "Group-permuted null-label Ghost excess scores under Random vs. Group-blocked CV across all 4 model families."],
        ["Prop1_Baseline_Compare", "Spearman rank correlations comparing Equation (3) against simpler baselines (ICC alone, mean_r alone, q_bar alone) for both Ghost excess and real-target leakage."],
        ["Pine_Tissue_Stratified", "Within-tissue (Needle vs. Stem) stratified spectral ICC and Ghost diagnostics for Pine FT-IR."],
        ["H3_MatchedSpace_Full", "Matched-space PC-permutation TSCI audit across 4 preprocessings x 2 metrics comparing full matrices against 1-scan controls."],
        ["H3_SizeMatched_MultiR", "Size-matched (M vs M, 10 repeats) r=2 and r=3 blind TSCI audit showing realistic discrimination without sample-size confounding."],
        ["H3_Duplicate_Stress", "Controlled 100%-paired exact-duplicate and 1%-jitter near-duplicate detection stress test on 16 independent 1-scan controls."],
        ["H3_Blind_Audit_Summary", "Complete ROC-AUC, nominal P<=0.05 control FPR, out-of-sample LODO sensitivity/FPR, and sign-flip P-values including row-count baseline."],
        ["H4_Budget_Kappa_Models", "Fixed-cost specimen-vs-scan evaluation (pooled primary + averaged secondary on common r=1 baseline) for Ridge and PLS across kappa in {0, 5, 10, 20}."],
        ["H5_Clean_Preproc_Decomp", "Scaling-isolated preprocessing leakage inside GroupCV: outer-training-fold PCA, outer-CV LV tuning, scaling-isolated nested/fixed-LV SelectKBest(25), and combined."],
        ["Confirmatory_Summary", "Dataset-level exact two-sided sign-flip and Wilcoxon summary table with explicit Locked vs. Post-freeze status column."],
    ]
    for r in readme_rows:
        ws0.append(r)
    ws0["A1"].font = Font(name="Calibri", size=12, bold=True)

    for sname, df_s in [
        ("Dataset_Catalog", cat),
        ("Raw_File_Checksums", df_raw_ck),
        ("Excluded_Candidates", df_excl),
        ("Unit_Tests", df_ut),
        ("Pilot_Calibration", df_pilot),
        ("Heldout_ICC_Summary", pd.read_csv(RES / "heldout_dataset_icc_summary.csv")),
        ("Prop1_Real_vs_Group_CV", df_real),
        ("H1_Sklearn18_Sensitivity", df_s18),
        ("Prop1_Ghost_Accuracy", pd.read_csv(RES / "heldout_theorem1_ghost_cv.csv")),
        ("Prop1_Baseline_Compare", pd.read_csv(RES / "heldout_prop1_baseline_comparisons.csv")),
        ("Pine_Tissue_Stratified", pd.read_csv(RES / "heldout_pine_tissue_stratified.csv")),
        ("H3_MatchedSpace_Full", pd.read_csv(RES / "heldout_h3_matchedspace_full.csv")),
        ("H3_SizeMatched_MultiR", pd.read_csv(RES / "heldout_h3_sizematched_multir.csv")),
        ("H3_Duplicate_Stress", pd.read_csv(RES / "heldout_h3_duplicate_stress.csv")),
        ("H3_Blind_Audit_Summary", pd.read_csv(RES / "heldout_theorem2_roc_summary.csv")),
        ("H4_Budget_Kappa_Models", pd.read_csv(RES / "heldout_h4_budget_kappa_models.csv")),
        ("H5_Clean_Preproc_Decomp", pd.read_csv(RES / "heldout_theorem3_preproc_leakage.csv")),
        ("Confirmatory_Summary", df_conf),
    ]:
        ev5._write_df_sheet(wb, sname, df_s)

    wb.properties.creator = "Ezekiel Ahn"
    wb.properties.lastModifiedBy = "Ezekiel Ahn"
    wb.properties.title = "Supplementary Data S1: Intra-Group Spectral Validation Leakage Audit"
    wb.save(RES / "Supplementary_Data_S1_Spectral_Leakage_Audit.xlsx")
    print("  [OK] Rebuilt 19-sheet Supplementary_Data_S1_Spectral_Leakage_Audit.xlsx (4 authors, Status col, H1_Sklearn18_Sensitivity)", flush=True)


if __name__ == "__main__":
    main()
