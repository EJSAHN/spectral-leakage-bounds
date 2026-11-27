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

import hashlib
import importlib
import json
import time
import numpy as np
import pandas as pd
from sklearn.cross_decomposition import PLSRegression
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
ing = importlib.import_module("fetch_sources")
lib = importlib.import_module("spectral_leakage_lib")

CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
RES = ROOT / "results"
PROT = ROOT / "protocol"
RES.mkdir(parents=True, exist_ok=True)
PROT.mkdir(parents=True, exist_ok=True)


def run_unit_tests():
    print("=== RUNNING UNIT TESTS UT1-UT4 ===", flush=True)
    ut_report = {}

    # UT1: Theorem 1 — Synthetic Gaussian spectra Sherman-Morrison Ghost R^2 + GroupKFold <= 0
    rng = np.random.default_rng(20261126)
    ut1_rows = []
    p_dim, G_syn, K_folds, lam = 2000, 40, 5, 0.05
    for rho_true in (0.30, 0.60, 0.85):
        for r_syn in (2, 5):
            mu_g = rng.normal(0.0, np.sqrt(rho_true / p_dim), size=(G_syn, p_dim))
            X_syn = np.vstack([mu_g[g] + rng.normal(0.0, np.sqrt((1.0 - rho_true) / p_dim), size=(r_syn, p_dim)) for g in range(G_syn)])
            g_syn = np.repeat(np.arange(G_syn), r_syn)
            icc_est = lib.compute_spectral_icc(X_syn, g_syn, preproc="raw")["icc_spec"]
            r2_theo = lib.theoretical_ghost_r2_ridge(rho_true, np.full(G_syn, r_syn), n_folds=K_folds, ridge_lambda=lam)

            r2_r, r2_g = [], []
            for rep in range(25):
                y_g = rng.normal(0.0, 1.0, size=G_syn)
                y_g = (y_g - np.mean(y_g)) / np.std(y_g)
                y_null = y_g[g_syn]
                for mode, acc_l in (("random", r2_r), ("group", r2_g)):
                    sp = lib.make_splits(X_syn, g_syn, y_null, "reg", mode, K_folds, seed=100 + rep + (0 if mode == "random" else 500))
                    yp = np.empty_like(y_null)
                    for tr, te in sp:
                        est = Ridge(alpha=lam, fit_intercept=False).fit(X_syn[tr], y_null[tr])
                        yp[te] = est.predict(X_syn[te])
                    acc_l.append(r2_score(y_null, yp))
            emp_r, emp_g = float(np.mean(r2_r)), float(np.mean(r2_g))
            err = abs(emp_r - r2_theo)
            ut1_rows.append({
                "rho_true": rho_true, "r_syn": r_syn, "icc_est": round(icc_est, 4),
                "r2_theoretical": round(r2_theo, 4), "r2_random_empirical": round(emp_r, 4),
                "abs_err": round(err, 4), "r2_group_empirical": round(emp_g, 4),
            })
            assert abs(icc_est - rho_true) < 0.05
            assert err < 0.05
            assert emp_g <= 0.02

    ut_report["UT1_theorem1_ghost_r2"] = {
        "status": "PASS",
        "max_abs_err": max(r["abs_err"] for r in ut1_rows),
        "max_group_r2": max(r["r2_group_empirical"] for r in ut1_rows),
        "grid": ut1_rows,
    }
    print(f"  UT1 PASS: max |emp - theo| = {ut_report['UT1_theorem1_ghost_r2']['max_abs_err']:.4f}, max GroupCV R2 = {ut_report['UT1_theorem1_ghost_r2']['max_group_r2']:.4f}", flush=True)

    # UT2: Theorem 2 — TSCI Type I error control + monotonic twin-injection power
    n_null_trials, p_syn, N_syn = 40, 150, 120
    false_pos = 0
    for t in range(n_null_trials):
        Z = rng.normal(0.0, 1.0, size=(N_syn, 12))
        B_load = rng.normal(0.0, 1.0, size=(12, p_syn))
        X_indep = Z @ B_load + rng.normal(0.0, 0.25, size=(N_syn, p_syn))
        res_t = lib.compute_tsci_audit(X_indep, preproc="snv", metric="euclidean", autoscale=True, n_null=49, seed=1000 + t)
        if res_t["tsci_p"] <= 0.05:
            false_pos += 1
    fpr = false_pos / n_null_trials

    tsci_curve = []
    for tf in (0.0, 0.25, 0.50, 1.0):
        vals = []
        for t in range(15):
            n_pairs = int(round((N_syn // 2) * tf))
            n_single = N_syn - 2 * n_pairs
            B_load = rng.normal(0.0, 1.0, size=(12, p_syn))
            rows = []
            for _ in range(n_pairs):
                base = rng.normal(0.0, 1.0, size=(1, 12)) @ B_load
                rows.append(base + rng.normal(0.0, 0.15, size=(1, p_syn)))
                rows.append(base + rng.normal(0.0, 0.15, size=(1, p_syn)))
            if n_single > 0:
                rows.append(rng.normal(0.0, 1.0, size=(n_single, 12)) @ B_load + rng.normal(0.0, 0.15, size=(n_single, p_syn)))
            res_m = lib.compute_tsci_audit(np.vstack(rows), preproc="snv", metric="euclidean", autoscale=True, n_null=29, seed=2000 + t)
            vals.append(res_m["tsci_delta"])
        tsci_curve.append({"twin_frac": tf, "mean_tsci_delta": round(float(np.mean(vals)), 4)})

    assert fpr <= 0.125
    deltas_only = [c["mean_tsci_delta"] for c in tsci_curve]
    assert deltas_only[0] < deltas_only[1] < deltas_only[2] < deltas_only[3]
    ut_report["UT2_theorem2_tsci_audit"] = {
        "status": "PASS", "null_fpr_at_0p05": round(fpr, 4), "n_null_trials": n_null_trials, "monotonic_curve": tsci_curve
    }
    print(f"  UT2 PASS: Null FPR(@0.05) = {fpr:.3f}, monotonic delta = {deltas_only}", flush=True)

    # UT3: Strict Fold-Invariance + Exact QR / Nested-PLS / SVD-Ridge equivalence (<1e-10) + MSE & r*
    X_u3 = rng.normal(0.5, 0.1, size=(80, 400))
    g_u3 = np.repeat(np.arange(16), 5)
    y_u3_reg = rng.normal(0.0, 1.0, size=16)[g_u3]
    y_u3_clf = (y_u3_reg > 0).astype(int)
    tr_idx, te_idx = np.where(g_u3 < 12)[0], np.where(g_u3 >= 12)[0]
    X_te_corrupt = np.full_like(X_u3[te_idx], 1e9)

    max_inv_diff = 0.0
    for model_name in ("PLS", "Ridge", "SVM"):
        for task, yv in (("reg", y_u3_reg), ("clf", y_u3_clf)):
            _, pipe_c, hp_c = lib.fit_predict_fold_internal(X_u3[tr_idx], yv[tr_idx], g_u3[tr_idx], X_u3[te_idx], task, model_name, "group", 77)
            _, pipe_x, hp_x = lib.fit_predict_fold_internal(X_u3[tr_idx], yv[tr_idx], g_u3[tr_idx], X_te_corrupt, task, model_name, "group", 77)
            assert hp_c == hp_x
            p1 = pipe_c.predict(lib.apply_snv(X_u3[te_idx])).ravel().astype(np.float64)
            p2 = pipe_x.predict(lib.apply_snv(X_u3[te_idx])).ravel().astype(np.float64)
            max_inv_diff = max(max_inv_diff, float(np.max(np.abs(p1 - p2))))
    assert max_inv_diff <= 1e-12

    sc_q = StandardScaler()
    Xtr_s = sc_q.fit_transform(lib.apply_snv(X_u3[tr_idx]))
    Xte_s = sc_q.transform(lib.apply_snv(X_u3[te_idx]))
    qr = lib.OrthogonalRowSpaceProjector().fit(Xtr_s)
    Xtr_q, Xte_q = qr.transform(Xtr_s), qr.transform(Xte_s)
    pls_full = PLSRegression(n_components=6, scale=False).fit(Xtr_s, y_u3_reg[tr_idx]).predict(Xte_s).ravel()
    pls_nest = lib._nested_pls_predict_grid(Xtr_q, y_u3_reg[tr_idx][:, None], Xte_q, [2, 6, 12], "reg", None)[6]
    qr_pls_diff = float(np.max(np.abs(pls_full - pls_nest)))
    xm = np.mean(Xtr_q, axis=0, keepdims=True)
    U, s, Vt = np.linalg.svd(Xtr_q - xm, full_matrices=False)
    rdg_full = Ridge(alpha=10.0).fit(Xtr_s, y_u3_reg[tr_idx]).predict(Xte_s).ravel()
    rdg_svd = lib._svd_ridge_predict_grid(U, s, Vt, xm, y_u3_reg[tr_idx][:, None], Xte_q, [0.1, 10.0], "reg", None)[10.0]
    qr_rdg_diff = float(np.max(np.abs(rdg_full - rdg_svd)))
    assert qr_pls_diff <= 1e-10 and qr_rdg_diff <= 1e-10

    sigma_b2, sigma_t2, kappa = 0.80, 0.20, 9.0
    r_star_f = lib.theoretical_optimal_r(sigma_b2 / (sigma_b2 + sigma_t2), kappa)
    grid_r = np.linspace(0.5, 5.0, 9001)
    r_star_num = float(grid_r[np.argmin((sigma_b2 + sigma_t2 / grid_r) * (kappa + grid_r))])
    assert abs(r_star_f - r_star_num) < 1e-3

    mc_errs = {}
    for r_mc in (1, 2, 3):
        N_u = 60 // r_mc
        ests = [float(np.mean(rng.normal(0.0, np.sqrt(sigma_b2), (N_u, 1)) + rng.normal(0.0, np.sqrt(sigma_t2), (N_u, r_mc)))) for _ in range(4000)]
        ev = float(np.var(ests, ddof=1))
        tv = sigma_b2 / N_u + sigma_t2 / (N_u * r_mc)
        re = abs(ev - tv) / tv
        mc_errs[f"r{r_mc}"] = {"emp_var": round(ev, 5), "theo_var": round(tv, 5), "rel_err": round(re, 4)}
        assert re < 0.08

    ut_report["UT3_fold_invariance_qr_and_budget"] = {
        "status": "PASS",
        "max_fold_invariance_diff": max_inv_diff,
        "qr_nested_pls_diff": qr_pls_diff,
        "qr_svd_ridge_diff": qr_rdg_diff,
        "r_star_formula": round(r_star_f, 5),
        "r_star_numerical": round(r_star_num, 5),
        "mse_decomposition": mc_errs,
    }
    print(f"  UT3 PASS: fold_inv={max_inv_diff:.2e}, qr_nested_pls={qr_pls_diff:.2e}, qr_svd_ridge={qr_rdg_diff:.2e}, r*={r_star_f:.4f}", flush=True)

    # UT4: Exact Sign-Flip Permutation Inference
    sf_pos = lib.exact_sign_flip_pvalue(np.ones(16))
    sf_zero = lib.exact_sign_flip_pvalue(np.array([1, -1, 1, -1, 1, -1, 1, -1], dtype=float))
    assert abs(sf_pos["p_signflip"] - 2.0 / (2 ** 16)) < 1e-12 and sf_zero["p_signflip"] == 1.0
    ut_report["UT4_exact_inference"] = {"status": "PASS", "k16_all_pos_p": sf_pos["p_signflip"], "balanced_zero_p": sf_zero["p_signflip"]}
    print(f"  UT4 PASS: K=16 min_p = {sf_pos['p_signflip']:.6e}", flush=True)

    (RES / "unit_tests_report.json").write_text(json.dumps(ut_report, indent=2) + "\n", encoding="utf-8", newline="\n")
    return ut_report


def run_pilot_calibration():
    print("\n=== RUNNING 4-DATASET PILOT CALIBRATION (STRICTLY PILOT ONLY) ===", flush=True)
    pilot_rows = []
    t0 = time.time()
    for idx, slug in enumerate(CFG["pilot_datasets"]):
        ds = ing.load_dataset(slug)
        X, groups, y, task = ds["X"], ds["groups"], ds["y"], ds["task"]
        n_classes = len(ds["classes"]) if task == "clf" else 0
        seed = CFG["random_seed"] + idx * 100

        icc_snv = lib.compute_spectral_icc(X, groups, preproc="snv")
        icc_sg1 = lib.compute_spectral_icc(X, groups, preproc="sg1")
        q_bar = lib.theoretical_sibling_leakage_prob(icc_snv["group_sizes"], n_folds=CFG["n_folds"])
        ghost_r2_theo = lib.theoretical_ghost_r2_ridge(icc_snv["icc_auto"], icc_snv["group_sizes"], n_folds=CFG["n_folds"], ridge_lambda=0.05)

        r_real = [lib.run_cv_once(X, groups, y, task, "PLS", "random", CFG["n_folds"], seed + r, n_classes)["primary"] for r in range(3)]
        g_real = [lib.run_cv_once(X, groups, y, task, "PLS", "group", CFG["n_folds"], seed + r, n_classes)["primary"] for r in range(3)]

        rng = np.random.default_rng(seed + 777)
        null_ys = [lib.permute_group_labels(groups, y, task, rng) for _ in range(10)]
        ghost_r = lib.run_ghost_cv_batch(X, groups, null_ys, task, "random", CFG["n_folds"], seed + 50, n_classes)
        ghost_g = lib.run_ghost_cv_batch(X, groups, null_ys, task, "group", CFG["n_folds"], seed + 50, n_classes)

        X_ind, X_tw, _ = lib.build_matched_m_twin_vs_indep(X, groups, seed=seed)
        tsci_snv_in = lib.compute_tsci_audit(X_ind, preproc="snv", metric="euclidean", autoscale=True, n_null=30, seed=seed)
        tsci_snv_tw = lib.compute_tsci_audit(X_tw, preproc="snv", metric="euclidean", autoscale=True, n_null=30, seed=seed + 1)
        tsci_sg1_in = lib.compute_tsci_audit(X_ind, preproc="sg1", metric="euclidean", autoscale=True, n_null=30, seed=seed + 2)
        tsci_sg1_tw = lib.compute_tsci_audit(X_tw, preproc="sg1", metric="euclidean", autoscale=True, n_null=30, seed=seed + 3)

        bud = lib.evaluate_budget_frontier(X, groups, y, task, n_classes, n_repeats=15, seed=seed)
        pre = lib.evaluate_preprocessing_leakage(X, groups, y, task, n_classes, n_folds=CFG["n_folds"], top_k=CFG["preproc_top_k_features"], seed=seed)

        row = {
            "slug": slug,
            "modality": CFG["datasets"][slug]["modality"],
            "task": task,
            "N": int(X.shape[0]),
            "p": int(X.shape[1]),
            "G": int(len(icc_snv["group_sizes"])),
            "mean_r": round(icc_snv["mean_r"], 3),
            "icc_snv": round(icc_snv["icc_spec"], 4),
            "icc_auto": round(icc_snv["icc_auto"], 4),
            "icc_sg1": round(icc_sg1["icc_spec"], 4),
            "d_eff_snv": round(icc_snv["d_eff"], 2),
            "d_eff_auto": round(icc_snv["d_eff_auto"], 2),
            "q_bar": round(q_bar, 4),
            "ghost_r2_theo": round(ghost_r2_theo, 4),
            "pls_random_real": round(float(np.mean(r_real)), 4),
            "pls_group_real": round(float(np.mean(g_real)), 4),
            "delta_real_pls": round(float(np.mean(r_real) - np.mean(g_real)), 4),
            "ghost_pls_rand": round(float(np.mean([d["norm_excess"] for d in ghost_r["PLS"]])), 4),
            "ghost_pls_grp": round(float(np.mean([d["norm_excess"] for d in ghost_g["PLS"]])), 4),
            "ghost_ridge_rand": round(float(np.mean([d["norm_excess"] for d in ghost_r["Ridge"]])), 4),
            "ghost_svm_rand": round(float(np.mean([d["norm_excess"] for d in ghost_r["SVM"]])), 4),
            "ghost_rf_rand": round(float(np.mean([d["norm_excess"] for d in ghost_r["RF"]])), 4),
            "tsci_snv_tw": round(tsci_snv_tw["tsci_obs"], 4),
            "tsci_snv_in": round(tsci_snv_in["tsci_obs"], 4),
            "tsci_d2_tw": round(tsci_snv_tw["tsci_d2"], 4),
            "tsci_d2_in": round(tsci_snv_in["tsci_d2"], 4),
            "tsci_sg1_tw": round(tsci_sg1_tw["tsci_obs"], 4),
            "tsci_sg1_in": round(tsci_sg1_in["tsci_obs"], 4),
            "bud_r1_vs_r3_avg": round(bud.get("gain_r1_vs_r3_avg", np.nan), 4),
            "pre_delta_unsup_pca": round(pre["delta_unsup_pca"], 4),
            "pre_delta_global_tune": round(pre["delta_global_tune"], 4),
            "pre_delta_sup_selectk": round(pre["delta_sup_selectk"], 4),
        }
        pilot_rows.append(row)
        print(
            f"  [PILOT] {slug:19s} | ICCa={row['icc_auto']:.2f} | Real d={row['delta_real_pls']:+.3f} | "
            f"Ghost(PLS/Rdg/SVM/RF)={row['ghost_pls_rand']:.2f}/{row['ghost_ridge_rand']:.2f}/{row['ghost_svm_rand']:.2f}/{row['ghost_rf_rand']:.2f} (G={row['ghost_pls_grp']:.2f}) | "
            f"TSCI_d2={row['tsci_d2_tw']:.2f}/{row['tsci_d2_in']:.2f} | Bud(1-3)={row['bud_r1_vs_r3_avg']:+.3f} | Pre(u/t/s)={row['pre_delta_unsup_pca']:+.3f}/{row['pre_delta_global_tune']:+.3f}/{row['pre_delta_sup_selectk']:+.3f}",
            flush=True,
        )

    pd.DataFrame(pilot_rows).to_csv(RES / "pilot_calibration_results.csv", index=False)
    print(f"Pilot calibration finished in {time.time() - t0:.1f}s", flush=True)
    return pilot_rows


def freeze_preanalysis_protocol(ut_report, pilot_rows):
    prot_path = PROT / "preanalysis_protocol.json"
    sha_path = PROT / "preanalysis_protocol.sha256"
    if prot_path.exists() and sha_path.exists():
        exp_h = sha_path.read_text(encoding="utf-8").strip().split()[0]
        act_h = hashlib.sha256(prot_path.read_bytes()).hexdigest()
        if act_h != exp_h:
            raise RuntimeError(f"Frozen preanalysis_protocol.json SHA-256 mismatch: {act_h} != {exp_h}")
        print(f"\n[VERIFIED] Existing frozen preanalysis_protocol.json (read-only) -> SHA-256: {act_h}", flush=True)
        return
    split_sha = (PROT / "dataset_split_lock.sha256").read_text(encoding="utf-8").strip().split()[0]
    protocol = {
        "schema_version": "1.0",
        "title": "Spectral intra-group leakage bounds, label-free twin-spectrum auditing, and optimal specimen-versus-scan budgeting in plant and agri-food spectroscopy machine learning",
        "freeze_disclosure": "Local SHA-256 pre-analysis protocol frozen after 4-dataset pilot calibration and strictly prior to executing the 16-dataset locked held-out external validation (not externally registered on OSF).",
        "dataset_split_lock_sha256": split_sha,
        "random_seed": CFG["random_seed"],
        "n_pilot_datasets": len(CFG["pilot_datasets"]),
        "n_heldout_datasets": len(CFG["heldout_datasets"]),
        "pilot_datasets": CFG["pilot_datasets"],
        "heldout_datasets": CFG["heldout_datasets"],
        "unit_tests_passed": {k: v["status"] for k, v in ut_report.items()},
        "primary_learner": "Fold-internal SNV -> StandardScaler -> OrthogonalRowSpaceProjector -> PLS-DA / PLS-R (inner 3-fold CV over {2,4,6,8,10,12,15})",
        "sensitivity_learners": ["Ridge (SVD inner 3-fold CV)", "RBF-SVM (fold-internal PCA-50)", "RandomForest (60 trees, max_depth=12)"],
        "tsci_primary_statistic": {
            "matched_m_twin_detector": "Local adjacent-neighbor Twin-Spectrum Concentration Index TSCI_d2 = median_i(1 - d_{i,(1)}/d_{i,(2)}) and global-median autoscaled TSCI_med = median_i(1 - d_{i,(1)}/d_{i,med}) evaluated across Raw, SNV, SG1, and SG2 preprocessing and Euclidean vs. Cosine distances",
            "full_matrix_auditor": "Covariance-preserving PC-permutation excess delta-TSCI = TSCI_obs - E[TSCI_null] (50 permutations)",
        },
        "cv_settings": {
            "n_folds": CFG["n_folds"],
            "n_repeats_real": CFG["n_repeats_real"],
            "n_null_perms_primary": CFG["n_null_perms"],
            "n_tsci_null_draws": CFG["n_tsci_null_draws"],
            "n_budget_repeats": CFG["n_budget_repeats"],
            "preproc_top_k_features": CFG["preproc_top_k_features"],
            "sg_window": CFG["sg_window"],
            "sg_polyorder": CFG["sg_polyorder"],
        },
        "confirmatory_hypotheses": {
            "H1a": "Across K=16 held-out datasets, Random 5-fold CV inflates real-target predictive performance vs. Group-blocked 5-fold CV across PLS, Ridge, RBF-SVM, and RF (exact two-sided sign-flip permutation test).",
            "H1b": "Under group-permuted null labels (true biological signal = 0), Random 5-fold CV produces positive Ghost performance exceeding Group-blocked 5-fold CV across K=16 held-out datasets and increases with model capacity (PLS < Ridge/RF/RBF-SVM).",
            "H2": "Closed-form theoretical Ghost R^2 from Theorem 1 (computed solely from unlabeled spectral ICC_spec and group multiplicity r_g) correlates positively with empirical Ghost performance across K=16 held-out datasets and bounds linear/PLS Ghost inflation from above.",
            "H3": "Label-free Twin-Spectrum Concentration Indices (TSCI_med, TSCI_d2, and PC-permutation delta-TSCI) discriminate replicated spectral matrices from real 1-scan-per-group independent controls across Raw, SNV, SG1, and SG2 preprocessing.",
            "H4": "At fixed total acquisition budget B = N_unit * r_scan across eligible held-out datasets (G_ge3 >= 16), allocating scans to more distinct biological units (r=1) outperforms concentrating scans (r=3) on unseen test groups under inner-CV regularized modeling.",
            "H5": "Inside Group-blocked 5-fold CV across K=16 held-out datasets, apples-to-apples global supervised wavelength screening and global PLS component selection inflate apparent Group-CV performance relative to fold-internal pipelines, whereas global unsupervised scaling+PCA produces negligible bias.",
        },
        "inference_plan": "Independent dataset-level exact two-sided sign-flip permutation test (all 2^K flips; min achievable P = 2/2^16 = 3.05e-5 for K=16) plus two-sided Wilcoxon signed-rank test; honest reporting of all boundary, null, or negative cases.",
        "pilot_summary_anchor": pilot_rows,
    }
    prot_path = PROT / "preanalysis_protocol.json"
    raw_bytes = (json.dumps(protocol, indent=2) + "\n").encode("utf-8")
    prot_path.write_bytes(raw_bytes)
    h = hashlib.sha256(raw_bytes).hexdigest()
    (PROT / "preanalysis_protocol.sha256").write_text(f"{h}  preanalysis_protocol.json\n", encoding="utf-8", newline="\n")
    print(f"\nFROZEN preanalysis_protocol.json (LF) -> SHA-256: {h}", flush=True)


def main():
    ut = run_unit_tests()
    pilot_rows = run_pilot_calibration()
    freeze_preanalysis_protocol(ut, pilot_rows)


if __name__ == "__main__":
    main()
