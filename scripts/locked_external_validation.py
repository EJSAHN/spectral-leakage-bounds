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

from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import importlib
import json
import time
import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
ing = importlib.import_module("fetch_sources")
lib = importlib.import_module("spectral_leakage_lib")

CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
PROT = ROOT / "protocol"
RES = ROOT / "results"
RES.mkdir(parents=True, exist_ok=True)

MODELS = ("PLS", "Ridge", "SVM", "RF")
TSCI_COMBOS = [
    ("raw", "euclidean"),
    ("snv", "euclidean"),
    ("sg1", "euclidean"),
    ("sg2", "euclidean"),
    ("raw", "cosine"),
    ("snv", "cosine"),
    ("sg1", "cosine"),
    ("sg2", "cosine"),
]


def verify_protocol_locks():
    for name in ("dataset_split_lock.json", "preanalysis_protocol.json"):
        jp = PROT / name
        sp = PROT / name.replace(".json", ".sha256")
        assert jp.exists() and sp.exists(), f"Missing lock file {name}"
        expected = sp.read_text(encoding="utf-8").strip().split()[0]
        actual = hashlib.sha256(jp.read_bytes()).hexdigest()
        assert actual == expected, f"SHA-256 mismatch on {name}: {actual} != {expected}"
    prot = json.loads((PROT / "preanalysis_protocol.json").read_text(encoding="utf-8"))
    assert prot["heldout_datasets"] == CFG["heldout_datasets"]
    return prot


def sens_at_5pct_fpr(y_true, y_score) -> float:
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    neg = y_score[y_true == 0]
    pos = y_score[y_true == 1]
    thr = float(np.quantile(neg, 0.95))
    return float(np.mean(pos > thr))


def process_single_dataset(args):
    idx, slug = args
    ts = time.time()
    n_folds = CFG["n_folds"]
    n_rep_real = CFG["n_repeats_real"]
    n_null_perms = CFG["n_null_perms"]
    n_tsci_null = CFG["n_tsci_null_draws"]
    n_bud_rep = CFG["n_budget_repeats"]

    ds = ing.load_dataset(slug)
    X, groups, y, task = ds["X"], ds["groups"], ds["y"], ds["task"]
    audit = ds["audit"]
    n_classes = len(ds["classes"]) if task == "clf" else 0
    seed = CFG["random_seed"] + 5000 + idx * 1000

    icc_snv = lib.compute_spectral_icc(X, groups, preproc="snv")
    icc_sg1 = lib.compute_spectral_icc(X, groups, preproc="sg1")
    q_bar = lib.theoretical_sibling_leakage_prob(icc_snv["group_sizes"], n_folds=n_folds)
    ghost_r2_theo_snv = lib.theoretical_ghost_r2_ridge(icc_snv["icc_spec"], icc_snv["group_sizes"], n_folds=n_folds, ridge_lambda=0.05)
    ghost_r2_theo_auto = lib.theoretical_ghost_r2_ridge(icc_snv["icc_auto"], icc_snv["group_sizes"], n_folds=n_folds, ridge_lambda=0.05)
    ghost_r2_theo_sg1 = lib.theoretical_ghost_r2_ridge(icc_sg1["icc_spec"], icc_snv["group_sizes"], n_folds=n_folds, ridge_lambda=0.05)
    ghost_acc_ceil = lib.theoretical_ghost_acc_ceiling(icc_snv["group_sizes"], n_classes, n_folds=n_folds) if task == "clf" else np.nan

    meta_row = {
        "slug": slug,
        "short_name": audit["short_name"],
        "modality": audit["modality"],
        "task": task,
        "N": audit["harmonized_n"],
        "p": audit["n_wavelengths"],
        "G": audit["n_groups"],
        "G_ge2": audit["n_groups_ge2"],
        "G_ge3": audit["n_groups_ge3"],
        "mean_r": audit["mean_r"],
        "median_r": audit["median_r"],
        "n_classes": n_classes,
        "target_group_homogeneity": audit["target_group_homogeneity"],
        "icc_snv": round(icc_snv["icc_spec"], 6),
        "icc_auto": round(icc_snv["icc_auto"], 6),
        "icc_sg1": round(icc_sg1["icc_spec"], 6),
        "d_eff_snv": round(icc_snv["d_eff"], 4),
        "d_eff_auto": round(icc_snv["d_eff_auto"], 4),
        "q_bar_sibling_prob": round(q_bar, 6),
        "theo_ghost_r2_snv": round(ghost_r2_theo_snv, 6),
        "theo_ghost_r2_auto": round(ghost_r2_theo_auto, 6),
        "theo_ghost_r2_sg1": round(ghost_r2_theo_sg1, 6),
        "theo_ghost_acc_ceil": round(ghost_acc_ceil, 6) if np.isfinite(ghost_acc_ceil) else np.nan,
    }

    # Theorem 1a: Real-target Random vs Group 5-fold CV
    real_rows = []
    for m in MODELS:
        r_scores, g_scores, r_accs, g_accs, r_rmses, g_rmses = [], [], [], [], [], []
        for rep in range(n_rep_real):
            res_r = lib.run_cv_once(X, groups, y, task, m, "random", n_folds, seed + rep * 31, n_classes)
            res_g = lib.run_cv_once(X, groups, y, task, m, "group", n_folds, seed + rep * 31, n_classes)
            r_scores.append(res_r["primary"])
            g_scores.append(res_g["primary"])
            r_accs.append(res_r["accuracy"])
            g_accs.append(res_g["accuracy"])
            r_rmses.append(res_r["rmse"])
            g_rmses.append(res_g["rmse"])
        diffs = np.array(r_scores) - np.array(g_scores)
        real_rows.append({
            "slug": slug,
            "short_name": audit["short_name"],
            "modality": audit["modality"],
            "task": task,
            "model": m,
            "icc_auto": round(icc_snv["icc_auto"], 6),
            "mean_r": audit["mean_r"],
            "q_bar": round(q_bar, 6),
            "random_score_mean": round(float(np.mean(r_scores)), 6),
            "random_score_sd": round(float(np.std(r_scores, ddof=1)), 6),
            "group_score_mean": round(float(np.mean(g_scores)), 6),
            "group_score_sd": round(float(np.std(g_scores, ddof=1)), 6),
            "delta_real_mean": round(float(np.mean(diffs)), 6),
            "delta_real_mcse": round(float(np.std(diffs, ddof=1) / np.sqrt(n_rep_real)), 6),
            "random_acc_mean": round(float(np.nanmean(r_accs)), 6) if task == "clf" else np.nan,
            "group_acc_mean": round(float(np.nanmean(g_accs)), 6) if task == "clf" else np.nan,
            "random_rmse_mean": round(float(np.nanmean(r_rmses)), 6) if task == "reg" else np.nan,
            "group_rmse_mean": round(float(np.nanmean(g_rmses)), 6) if task == "reg" else np.nan,
            "rmse_inflation_ratio": round(float(np.nanmean(g_rmses) / max(np.nanmean(r_rmses), 1e-12)), 6) if task == "reg" else np.nan,
        })

    # Theorem 1b: Null-label Ghost Accuracy / Ghost R^2 (exact fold-cached batch solver!)
    rng_g = np.random.default_rng(seed + 777)
    null_ys = [lib.permute_group_labels(groups, y, task, rng_g) for _ in range(n_null_perms)]
    batch_r = lib.run_ghost_cv_batch(X, groups, null_ys, task, "random", n_folds, seed + 200, n_classes)
    batch_g = lib.run_ghost_cv_batch(X, groups, null_ys, task, "group", n_folds, seed + 200, n_classes)
    ghost_rows = []
    for m in MODELS:
        n_p = len(batch_r[m])
        r_raw = [d["primary"] for d in batch_r[m]]
        g_raw = [d["primary"] for d in batch_g[m]]
        r_exc = [d["norm_excess"] for d in batch_r[m]]
        g_exc = [d["norm_excess"] for d in batch_g[m]]
        d_exc = np.array(r_exc) - np.array(g_exc)
        ghost_rows.append({
            "slug": slug,
            "short_name": audit["short_name"],
            "modality": audit["modality"],
            "task": task,
            "model": m,
            "n_perms": int(n_p),
            "chance_level": round(1.0 / n_classes, 6) if task == "clf" else 0.0,
            "icc_snv": round(icc_snv["icc_spec"], 6),
            "icc_auto": round(icc_snv["icc_auto"], 6),
            "q_bar": round(q_bar, 6),
            "theo_ghost_r2_auto": round(ghost_r2_theo_auto, 6),
            "theo_ghost_r2_snv": round(ghost_r2_theo_snv, 6),
            "ghost_random_raw_mean": round(float(np.mean(r_raw)), 6),
            "ghost_group_raw_mean": round(float(np.mean(g_raw)), 6),
            "ghost_random_excess_mean": round(float(np.mean(r_exc)), 6),
            "ghost_random_excess_mcse": round(float(np.std(r_exc, ddof=1) / np.sqrt(n_p)), 6),
            "ghost_group_excess_mean": round(float(np.mean(g_exc)), 6),
            "ghost_group_excess_mcse": round(float(np.std(g_exc, ddof=1) / np.sqrt(n_p)), 6),
            "ghost_diff_excess_mean": round(float(np.mean(d_exc)), 6),
            "ghost_diff_excess_mcse": round(float(np.std(d_exc, ddof=1) / np.sqrt(n_p)), 6),
        })

    # Theorem 2: Label-Free Blind TSCI Audit
    t2_rows = []
    X_ind_m, X_tw_m, M_sz = lib.build_matched_m_twin_vs_indep(X, groups, seed=seed + 300)
    X_dedup = lib.build_full_dedup_control(X, groups, seed=seed + 301)
    for prep_m, dist_m in TSCI_COMBOS:
        nn_use = n_tsci_null if (prep_m == "snv" and dist_m == "euclidean") else 30
        autosc = (dist_m == "euclidean")
        res_tw_m = lib.compute_tsci_audit(X_tw_m, preproc=prep_m, metric=dist_m, autoscale=autosc, n_null=nn_use, seed=seed + 400)
        res_in_m = lib.compute_tsci_audit(X_ind_m, preproc=prep_m, metric=dist_m, autoscale=autosc, n_null=nn_use, seed=seed + 401)
        res_full = lib.compute_tsci_audit(X, preproc=prep_m, metric=dist_m, autoscale=autosc, n_null=nn_use, seed=seed + 402)
        res_ded = lib.compute_tsci_audit(X_dedup, preproc=prep_m, metric=dist_m, autoscale=autosc, n_null=nn_use, seed=seed + 403)
        t2_rows.append({
            "slug": slug,
            "short_name": audit["short_name"],
            "modality": audit["modality"],
            "preproc": prep_m,
            "metric": dist_m,
            "matched_M": int(M_sz),
            "icc_auto": round(icc_snv["icc_auto"], 6),
            "matched_twin_tsci_med": round(res_tw_m["tsci_obs"], 6),
            "matched_indep_tsci_med": round(res_in_m["tsci_obs"], 6),
            "matched_twin_tsci_d2": round(res_tw_m["tsci_d2"], 6),
            "matched_indep_tsci_d2": round(res_in_m["tsci_d2"], 6),
            "matched_twin_tsci_delta": round(res_tw_m["tsci_delta"], 6),
            "matched_indep_tsci_delta": round(res_in_m["tsci_delta"], 6),
            "full_tsci_obs": round(res_full["tsci_obs"], 6),
            "full_tsci_d2": round(res_full["tsci_d2"], 6),
            "full_tsci_delta": round(res_full["tsci_delta"], 6),
            "full_tsci_z": round(res_full["tsci_z"], 6),
            "full_tsci_p": round(res_full["tsci_p"], 6),
            "dedup_tsci_obs": round(res_ded["tsci_obs"], 6),
            "dedup_tsci_d2": round(res_ded["tsci_d2"], 6),
            "dedup_tsci_delta": round(res_ded["tsci_delta"], 6),
            "dedup_tsci_z": round(res_ded["tsci_z"], 6),
            "dedup_tsci_p": round(res_ded["tsci_p"], 6),
        })

    # Theorem 3a: Fixed-Budget B = N_unit * r_scan
    bud = lib.evaluate_budget_frontier(X, groups, y, task, n_classes, n_repeats=n_bud_rep, seed=seed + 600)
    brow = {
        "slug": slug,
        "short_name": audit["short_name"],
        "modality": audit["modality"],
        "task": task,
        "icc_snv": round(icc_snv["icc_spec"], 6),
        "icc_auto": round(icc_snv["icc_auto"], 6),
        "eligible": bool(bud.get("eligible", False)),
        "has_r3": bool(3 in bud.get("r_levels", [])),
        "budget_B": int(bud.get("budget_B", 0)),
        "n_test_groups": int(bud.get("n_test_groups", 0)),
        "n_valid_repeats": int(bud.get("n_valid_repeats", 0)),
        "avg_r1_mean": round(bud.get("avg_r1_mean", np.nan), 6),
        "avg_r1_mcse": round(bud.get("avg_r1_mcse", np.nan), 6),
        "avg_r2_mean": round(bud.get("avg_r2_mean", np.nan), 6),
        "avg_r2_mcse": round(bud.get("avg_r2_mcse", np.nan), 6),
        "avg_r3_mean": round(bud.get("avg_r3_mean", np.nan), 6),
        "avg_r3_mcse": round(bud.get("avg_r3_mcse", np.nan), 6),
        "pool_r1_mean": round(bud.get("pool_r1_mean", np.nan), 6),
        "pool_r3_mean": round(bud.get("pool_r3_mean", np.nan), 6),
        "gain_r1_vs_r2_avg": round(bud.get("gain_r1_vs_r2_avg", np.nan), 6),
        "gain_r1_vs_r2_mcse": round(bud.get("gain_r1_vs_r2_mcse", np.nan), 6),
        "gain_r1_vs_r3_avg": round(bud.get("gain_r1_vs_r3_avg", np.nan), 6),
        "gain_r1_vs_r3_mcse": round(bud.get("gain_r1_vs_r3_mcse", np.nan), 6),
        "gain_r1_vs_r3_pool": round(bud.get("gain_r1_vs_r3_pool", np.nan), 6),
        "rmse_ratio_r1_to_r3": round(bud.get("rmse_ratio_r1_to_r3", np.nan), 6),
        "r_star_kappa1": round(lib.theoretical_optimal_r(icc_snv["icc_auto"], 1.0), 4),
        "r_star_kappa5": round(lib.theoretical_optimal_r(icc_snv["icc_auto"], 5.0), 4),
        "r_star_kappa10": round(lib.theoretical_optimal_r(icc_snv["icc_auto"], 10.0), 4),
        "r_star_kappa20": round(lib.theoretical_optimal_r(icc_snv["icc_auto"], 20.0), 4),
    }

    # Theorem 3b: Global vs Fold-Internal Preprocessing Leakage
    pre = lib.evaluate_preprocessing_leakage(
        X, groups, y, task, n_classes, n_folds=n_folds, top_k=CFG["preproc_top_k_features"], seed=seed + 800
    )
    prow = {
        "slug": slug,
        "short_name": audit["short_name"],
        "modality": audit["modality"],
        "task": task,
        "N": audit["harmonized_n"],
        "p": audit["n_wavelengths"],
        "G": audit["n_groups"],
        "strict_full_pls": round(pre["strict_full_pls"], 6),
        "global_tune_full_pls": round(pre["global_tune_full_pls"], 6),
        "delta_global_tune": round(pre["delta_global_tune"], 6),
        "fold_unsup_pca": round(pre["fold_unsup_pca"], 6),
        "global_unsup_pca": round(pre["global_unsup_pca"], 6),
        "delta_unsup_pca": round(pre["delta_unsup_pca"], 6),
        "fold_sup_selectk": round(pre["fold_sup_selectk"], 6),
        "global_sup_selectk": round(pre["global_sup_selectk"], 6),
        "delta_sup_selectk": round(pre["delta_sup_selectk"], 6),
    }

    return {
        "idx": idx,
        "slug": slug,
        "elapsed": round(time.time() - ts, 1),
        "meta": meta_row,
        "real": real_rows,
        "ghost": ghost_rows,
        "t2": t2_rows,
        "bud": brow,
        "pre": prow,
    }


def _write_df_sheet(wb: Workbook, title: str, df: pd.DataFrame):
    ws = wb.create_sheet(title=title[:31])
    ws.append(list(df.columns))
    for cell in ws[1]:
        cell.font = Font(name="Calibri", size=10, bold=True)
        cell.alignment = Alignment(horizontal="center")
    for row in df.itertuples(index=False, name=None):
        clean_row = []
        for val in row:
            if isinstance(val, (np.bool_, bool)):
                clean_row.append(bool(val))
            elif isinstance(val, (np.integer, int)):
                clean_row.append(int(val))
            elif isinstance(val, (np.floating, float)):
                clean_row.append(None if not np.isfinite(val) else float(val))
            elif pd.isna(val):
                clean_row.append(None)
            else:
                clean_row.append(str(val))
        ws.append(clean_row)
    ws.freeze_panes = "A2"


def build_supplementary_excel(df_meta, df_real, df_ghost, df_t2, df_roc, df_bud, df_pre, df_conf):
    wb = Workbook()
    ws0 = wb.active
    ws0.title = "README_Legend"
    readme_rows = [
        ["Supplementary Data S1: Spectral Intra-Group Leakage Bounds Audit (05_spectral_leakage_bounds)"],
        ["Authors", "Ezekiel Ahn, Insuck Baek, Moon S. Kim, and Lyndel W. Meinhardt"],
        ["Protocol Freeze", "Local SHA-256 pre-analysis freeze (protocol/preanalysis_protocol.json; not externally registered on OSF)"],
        ["Sheet", "Contents"],
        ["Dataset_Catalog", "Metadata, canonical DOIs, licenses, sample sizes, group counts, and target homogeneity for all 20 independent datasets (4 pilot + 16 held-out)."],
        ["Excluded_Candidates", "26 scouted candidate datasets excluded prior to analysis with explicit exclusion criteria."],
        ["Unit_Tests", "Verification metrics for UT1-UT4 (Theorem 1 Sherman-Morrison exactness, TSCI null FPR & power, fold-invariance & QR equivalence, exact sign-flip)."],
        ["Pilot_Calibration", "Calibration diagnostics on the 4 pilot datasets conducted prior to protocol freeze."],
        ["Heldout_ICC_Summary", "Unlabeled spectral ICC (SNV, autoscaled, SG1), effective spectral dimensionality, sibling leakage probability, and Theorem 1 bounds across K=16 held-out datasets."],
        ["T1_Real_vs_Group_CV", "Theorem 1a real-target 5-fold Random vs. Group-blocked CV across PLS, Ridge, RBF-SVM, and Random Forest (5 repeats each)."],
        ["T1_Ghost_Accuracy", "Theorem 1b group-permuted null-label Ghost Accuracy / Ghost R^2 under Random vs. Group-blocked CV across all 4 model families."],
        ["T2_TSCI_PerDataset", "Theorem 2 label-free Twin-Spectrum Concentration Index across 4 preprocessings (Raw, SNV, SG1, SG2) x 2 distance metrics (Euclidean, Cosine)."],
        ["T2_TSCI_ROC_Summary", "Theorem 2 ROC-AUC, sensitivity at 5% FPR, and dataset-level exact sign-flip P-values across all 8 preprocessing x metric combinations."],
        ["T3_Budget_Frontier", "Theorem 3a fixed-budget B = N_unit x r_scan out-of-group evaluation (r=1,2,3) and closed-form cost-optimal r*(kappa, ICC)."],
        ["T3_Preproc_Leakage", "Theorem 3b apples-to-apples decomposition of global unsupervised PCA, global LV selection, and global supervised wavelength screening inside GroupCV."],
        ["Confirmatory_H1_H5", "Dataset-level confirmatory inference (exact two-sided sign-flip permutation and Wilcoxon signed-rank tests) for H1a-H5."],
    ]
    for r in readme_rows:
        ws0.append(r)
    ws0["A1"].font = Font(name="Calibri", size=12, bold=True)

    df_cat = pd.read_csv(ROOT / "data" / "processed" / "dataset_catalog.csv")
    df_excl = pd.read_csv(ROOT / "data" / "EXCLUDED_DATASETS_LOG.csv")
    df_pilot = pd.read_csv(RES / "pilot_calibration_results.csv")
    ut_j = json.loads((RES / "unit_tests_report.json").read_text(encoding="utf-8"))
    df_ut = pd.DataFrame([{"test": k, "status": v["status"], "details_json": json.dumps(v)} for k, v in ut_j.items()])

    _write_df_sheet(wb, "Dataset_Catalog", df_cat)
    _write_df_sheet(wb, "Excluded_Candidates", df_excl)
    _write_df_sheet(wb, "Unit_Tests", df_ut)
    _write_df_sheet(wb, "Pilot_Calibration", df_pilot)
    _write_df_sheet(wb, "Heldout_ICC_Summary", df_meta)
    _write_df_sheet(wb, "T1_Real_vs_Group_CV", df_real)
    _write_df_sheet(wb, "T1_Ghost_Accuracy", df_ghost)
    _write_df_sheet(wb, "T2_TSCI_PerDataset", df_t2)
    _write_df_sheet(wb, "T2_TSCI_ROC_Summary", df_roc)
    _write_df_sheet(wb, "T3_Budget_Frontier", df_bud)
    _write_df_sheet(wb, "T3_Preproc_Leakage", df_pre)
    _write_df_sheet(wb, "Confirmatory_H1_H5", df_conf)

    wb.properties.creator = "Ezekiel Ahn"
    wb.properties.lastModifiedBy = "Ezekiel Ahn"
    wb.properties.title = "Supplementary Data S1: Spectral Intra-Group Leakage Bounds Audit"
    wb.save(RES / "Supplementary_Data_S1_Spectral_Leakage_Audit.xlsx")


def evaluate_all_heldout():
    t_start = time.time()
    prot = verify_protocol_locks()
    heldout = prot["heldout_datasets"]
    print(f"=== RUNNING LOCKED EXTERNAL VALIDATION ON K={len(heldout)} HELD-OUT DATASETS (6 WORKERS) ===", flush=True)

    results_by_idx = {}
    with ProcessPoolExecutor(max_workers=6) as ex:
        futs = {ex.submit(process_single_dataset, (idx, slug)): (idx, slug) for idx, slug in enumerate(heldout)}
        done_n = 0
        for fut in as_completed(futs):
            res = fut.result()
            done_n += 1
            results_by_idx[res["idx"]] = res
            pls_r = [r for r in res["real"] if r["model"] == "PLS"][0]
            rf_g = [r for r in res["ghost"] if r["model"] == "RF"][0]
            pls_g = [r for r in res["ghost"] if r["model"] == "PLS"][0]
            snv_t = [r for r in res["t2"] if r["preproc"] == "snv" and r["metric"] == "euclidean"][0]
            brow = res["bud"]
            pre = res["pre"]
            print(
                f"  [{done_n:2d}/16] {res['slug']:19s} ({res['elapsed']:5.1f}s) | ICCa={res['meta']['icc_auto']:.2f} | "
                f"Real(PLS) d={pls_r['delta_real_mean']:+.3f} | Ghost(PLS/RF)={pls_g['ghost_random_excess_mean']:.2f}/{rf_g['ghost_random_excess_mean']:.2f} (G={rf_g['ghost_group_excess_mean']:.2f}) | "
                f"TSCI_d2(tw/in)={snv_t['matched_twin_tsci_d2']:.2f}/{snv_t['matched_indep_tsci_d2']:.2f} | "
                f"Bud(1-3)={brow['gain_r1_vs_r3_avg']:+.3f} | Pre(u/t/s)={pre['delta_unsup_pca']:+.3f}/{pre['delta_global_tune']:+.3f}/{pre['delta_sup_selectk']:+.3f}",
                flush=True,
            )

    # Assemble strictly in canonical heldout order
    ds_meta_rows, t1_real_rows, t1_ghost_rows, t2_per_ds_rows, t3_budget_rows, t3_preproc_rows = [], [], [], [], [], []
    for idx in range(len(heldout)):
        r = results_by_idx[idx]
        ds_meta_rows.append(r["meta"])
        t1_real_rows.extend(r["real"])
        t1_ghost_rows.extend(r["ghost"])
        t2_per_ds_rows.extend(r["t2"])
        t3_budget_rows.append(r["bud"])
        t3_preproc_rows.append(r["pre"])

    df_meta = pd.DataFrame(ds_meta_rows)
    df_real = pd.DataFrame(t1_real_rows)
    df_ghost = pd.DataFrame(t1_ghost_rows)
    df_t2 = pd.DataFrame(t2_per_ds_rows)
    df_bud = pd.DataFrame(t3_budget_rows)
    df_pre = pd.DataFrame(t3_preproc_rows)

    df_meta.to_csv(RES / "heldout_dataset_icc_summary.csv", index=False)
    df_real.to_csv(RES / "heldout_theorem1_real_cv.csv", index=False)
    df_ghost.to_csv(RES / "heldout_theorem1_ghost_cv.csv", index=False)
    df_t2.to_csv(RES / "heldout_theorem2_tsci_per_dataset.csv", index=False)
    df_bud.to_csv(RES / "heldout_theorem3_budget_frontier.csv", index=False)
    df_pre.to_csv(RES / "heldout_theorem3_preproc_leakage.csv", index=False)

    # Theorem 2 ROC-AUC Summary
    roc_rows = []
    for prep_m, dist_m in TSCI_COMBOS:
        sub = df_t2[(df_t2["preproc"] == prep_m) & (df_t2["metric"] == dist_m)]
        K_sub = len(sub)
        y_bin = np.concatenate([np.ones(K_sub), np.zeros(K_sub)])
        for stat_label, col_pos, col_neg in [
            ("Matched_M_TSCI_d2", "matched_twin_tsci_d2", "matched_indep_tsci_d2"),
            ("Matched_M_TSCI_med", "matched_twin_tsci_med", "matched_indep_tsci_med"),
            ("Matched_M_TSCI_delta", "matched_twin_tsci_delta", "matched_indep_tsci_delta"),
            ("Full_vs_Dedup_TSCI_delta", "full_tsci_delta", "dedup_tsci_delta"),
            ("Full_vs_Dedup_TSCI_z", "full_tsci_z", "dedup_tsci_z"),
            ("Full_vs_Dedup_TSCI_obs", "full_tsci_obs", "dedup_tsci_obs"),
        ]:
            pos_v = sub[col_pos].to_numpy(dtype=np.float64)
            neg_v = sub[col_neg].to_numpy(dtype=np.float64)
            sc = np.concatenate([pos_v, neg_v])
            auc = float(roc_auc_score(y_bin, sc))
            s5 = sens_at_5pct_fpr(y_bin, sc)
            sf = lib.exact_sign_flip_pvalue(pos_v - neg_v)
            roc_rows.append({
                "preproc": prep_m,
                "metric": dist_m,
                "statistic": stat_label,
                "K": int(K_sub),
                "mean_leaked": round(float(np.mean(pos_v)), 6),
                "mean_control": round(float(np.mean(neg_v)), 6),
                "mean_diff": round(sf["mean"], 6),
                "wins": int(sf["wins"]),
                "roc_auc": round(auc, 6),
                "sens_at_5pct_fpr": round(s5, 6),
                "p_signflip": sf["p_signflip"],
                "p_wilcoxon": sf["p_wilcoxon"],
            })
    df_roc = pd.DataFrame(roc_rows)
    df_roc.to_csv(RES / "heldout_theorem2_roc_summary.csv", index=False)

    # Confirmatory Hypotheses H1-H5
    conf = {}
    for m in MODELS:
        sub = df_real[df_real["model"] == m]
        conf[f"H1a_real_delta_{m}"] = lib.exact_sign_flip_pvalue(sub["delta_real_mean"])
        conf[f"H1a_real_delta_{m}"]["random_mean"] = float(sub["random_score_mean"].mean())
        conf[f"H1a_real_delta_{m}"]["group_mean"] = float(sub["group_score_mean"].mean())
        for tk in ("clf", "reg"):
            s_tk = sub[sub["task"] == tk]
            conf[f"H1a_real_delta_{m}_{tk}"] = lib.exact_sign_flip_pvalue(s_tk["delta_real_mean"])
            conf[f"H1a_real_delta_{m}_{tk}"]["random_mean"] = float(s_tk["random_score_mean"].mean())
            conf[f"H1a_real_delta_{m}_{tk}"]["group_mean"] = float(s_tk["group_score_mean"].mean())

    for m in MODELS:
        sub = df_ghost[df_ghost["model"] == m]
        conf[f"H1b_ghost_diff_{m}"] = lib.exact_sign_flip_pvalue(sub["ghost_diff_excess_mean"])
        conf[f"H1b_ghost_random_{m}"] = lib.exact_sign_flip_pvalue(sub["ghost_random_excess_mean"])
        conf[f"H1b_ghost_group_{m}"] = lib.exact_sign_flip_pvalue(sub["ghost_group_excess_mean"])
        conf[f"H1b_ghost_diff_{m}"]["random_excess_mean"] = float(sub["ghost_random_excess_mean"].mean())
        conf[f"H1b_ghost_diff_{m}"]["group_excess_mean"] = float(sub["ghost_group_excess_mean"].mean())
        conf[f"H1b_ghost_diff_{m}"]["random_excess_median"] = float(sub["ghost_random_excess_mean"].median())
        for tk in ("clf", "reg"):
            s_tk = sub[sub["task"] == tk]
            conf[f"H1b_ghost_random_{m}_{tk}"] = {
                "K": int(len(s_tk)),
                "random_raw_mean": float(s_tk["ghost_random_raw_mean"].mean()),
                "group_raw_mean": float(s_tk["ghost_group_raw_mean"].mean()),
                "random_excess_mean": float(s_tk["ghost_random_excess_mean"].mean()),
                "group_excess_mean": float(s_tk["ghost_group_excess_mean"].mean()),
                "chance_mean": float(s_tk["chance_level"].mean()),
            }

    for m in MODELS:
        sub = df_ghost[df_ghost["model"] == m]
        rho_auto, p_auto = spearmanr(sub["theo_ghost_r2_auto"], sub["ghost_random_excess_mean"])
        rho_snv, p_snv = spearmanr(sub["theo_ghost_r2_snv"], sub["ghost_random_excess_mean"])
        rho_icc, p_icc = spearmanr(sub["icc_auto"], sub["ghost_random_excess_mean"])
        below_bound = int(np.sum(sub["ghost_random_excess_mean"] <= sub["theo_ghost_r2_auto"] + 0.05))
        conf[f"H2_theo_predict_{m}"] = {
            "K": int(len(sub)),
            "spearman_theo_auto": float(rho_auto),
            "p_theo_auto": float(p_auto),
            "spearman_theo_snv": float(rho_snv),
            "p_theo_snv": float(p_snv),
            "spearman_icc_auto": float(rho_icc),
            "p_icc_auto": float(p_icc),
            "n_within_upper_envelope": below_bound,
            "mean_theo_auto": float(sub["theo_ghost_r2_auto"].mean()),
            "mean_emp_ghost": float(sub["ghost_random_excess_mean"].mean()),
        }

    for prep_m in ("raw", "snv", "sg1", "sg2"):
        for stat_l in ("Matched_M_TSCI_d2", "Matched_M_TSCI_med", "Full_vs_Dedup_TSCI_delta", "Full_vs_Dedup_TSCI_z"):
            r_row = df_roc[(df_roc["preproc"] == prep_m) & (df_roc["metric"] == "euclidean") & (df_roc["statistic"] == stat_l)].iloc[0]
            conf[f"H3_{prep_m}_euc_{stat_l}"] = {
                "roc_auc": float(r_row["roc_auc"]),
                "sens_at_5pct_fpr": float(r_row["sens_at_5pct_fpr"]),
                "wins": int(r_row["wins"]),
                "K": int(r_row["K"]),
                "p_signflip": float(r_row["p_signflip"]),
                "p_wilcoxon": float(r_row["p_wilcoxon"]) if pd.notna(r_row["p_wilcoxon"]) else None,
            }

    b_r3 = df_bud[df_bud["has_r3"]].copy()
    b_r2 = df_bud[df_bud["eligible"]].copy()
    conf["H4_budget_r1_vs_r3_avg"] = lib.exact_sign_flip_pvalue(b_r3["gain_r1_vs_r3_avg"])
    conf["H4_budget_r1_vs_r3_pool"] = lib.exact_sign_flip_pvalue(b_r3["gain_r1_vs_r3_pool"])
    conf["H4_budget_r1_vs_r2_avg"] = lib.exact_sign_flip_pvalue(b_r2["gain_r1_vs_r2_avg"])
    conf["H4_budget_r1_vs_r3_avg"]["r1_mean"] = float(b_r3["avg_r1_mean"].mean())
    conf["H4_budget_r1_vs_r3_avg"]["r2_mean"] = float(b_r3["avg_r2_mean"].mean())
    conf["H4_budget_r1_vs_r3_avg"]["r3_mean"] = float(b_r3["avg_r3_mean"].mean())
    for tk in ("clf", "reg"):
        st = b_r3[b_r3["task"] == tk]
        conf[f"H4_budget_r1_vs_r3_avg_{tk}"] = lib.exact_sign_flip_pvalue(st["gain_r1_vs_r3_avg"])
        conf[f"H4_budget_r1_vs_r3_avg_{tk}"]["r1_mean"] = float(st["avg_r1_mean"].mean())
        conf[f"H4_budget_r1_vs_r3_avg_{tk}"]["r3_mean"] = float(st["avg_r3_mean"].mean())

    conf["H5_preproc_unsup_pca"] = lib.exact_sign_flip_pvalue(df_pre["delta_unsup_pca"])
    conf["H5_preproc_global_tune"] = lib.exact_sign_flip_pvalue(df_pre["delta_global_tune"])
    conf["H5_preproc_sup_selectk"] = lib.exact_sign_flip_pvalue(df_pre["delta_sup_selectk"])
    for tk in ("clf", "reg"):
        st = df_pre[df_pre["task"] == tk]
        conf[f"H5_preproc_sup_selectk_{tk}"] = lib.exact_sign_flip_pvalue(st["delta_sup_selectk"])
        conf[f"H5_preproc_global_tune_{tk}"] = lib.exact_sign_flip_pvalue(st["delta_global_tune"])
        conf[f"H5_preproc_unsup_pca_{tk}"] = lib.exact_sign_flip_pvalue(st["delta_unsup_pca"])

    (RES / "heldout_confirmatory_hypotheses.json").write_text(
        json.dumps(conf, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    df_conf = pd.DataFrame([{"hypothesis_metric": k, **v} for k, v in conf.items()])
    df_conf.to_csv(RES / "heldout_confirmatory_hypotheses.csv", index=False)

    build_supplementary_excel(df_meta, df_real, df_ghost, df_t2, df_roc, df_bud, df_pre, df_conf)

    elapsed = time.time() - t_start
    print(f"\n=== LOCKED EXTERNAL VALIDATION COMPLETE IN {elapsed:.1f}s ===", flush=True)
    print("\n--- CONFIRMATORY SUMMARY (K=16 LOCKED HELD-OUT) ---", flush=True)
    for m in MODELS:
        h1a = conf[f"H1a_real_delta_{m}"]
        h1b = conf[f"H1b_ghost_diff_{m}"]
        h2 = conf[f"H2_theo_predict_{m}"]
        print(
            f"  Model={m:5s} | H1a Real d={h1a['mean']:+.4f} ({h1a['wins']}/{h1a['K']}, P={h1a['p_signflip']:.2e}) | "
            f"H1b Ghost R={h1b['random_excess_mean']:+.4f} vs G={h1b['group_excess_mean']:+.4f} (d={h1b['mean']:+.4f}, {h1b['wins']}/{h1b['K']}, P={h1b['p_signflip']:.2e}) | "
            f"H2 rho_theo={h2['spearman_theo_auto']:+.3f} (P={h2['p_theo_auto']:.4f})",
            flush=True,
        )
    for prep_m in ("raw", "snv", "sg1", "sg2"):
        r1 = conf[f"H3_{prep_m}_euc_Matched_M_TSCI_d2"]
        r2 = conf[f"H3_{prep_m}_euc_Full_vs_Dedup_TSCI_delta"]
        r3 = conf[f"H3_{prep_m}_euc_Full_vs_Dedup_TSCI_z"]
        print(
            f"  H3 TSCI [{prep_m:3s}] | Matched_d2 AUC={r1['roc_auc']:.3f} (wins={r1['wins']}/16, P={r1['p_signflip']:.2e}) | "
            f"Full_delta AUC={r2['roc_auc']:.3f} (P={r2['p_signflip']:.2e}) | Full_z AUC={r3['roc_auc']:.3f} (P={r3['p_signflip']:.2e})",
            flush=True,
        )
    h4 = conf["H4_budget_r1_vs_r3_avg"]
    h4p = conf["H4_budget_r1_vs_r3_pool"]
    print(f"  H4 Budget r=1 vs r=3 (avg):  d={h4['mean']:+.4f} ({h4['wins']}/{h4['K']}, P={h4['p_signflip']:.4f}) | (pool): d={h4p['mean']:+.4f} ({h4p['wins']}/{h4p['K']}, P={h4p['p_signflip']:.4f})", flush=True)
    for nm, key in [("Unsup PCA", "H5_preproc_unsup_pca"), ("Global LV Tune", "H5_preproc_global_tune"), ("Global SelectK", "H5_preproc_sup_selectk")]:
        hv = conf[key]
        print(f"  H5 Preproc [{nm:14s}]: d={hv['mean']:+.4f} (med={hv['median']:+.4f}, {hv['wins']}/{hv['K']}, P={hv['p_signflip']:.4f})", flush=True)


if __name__ == "__main__":
    evaluate_all_heldout()
