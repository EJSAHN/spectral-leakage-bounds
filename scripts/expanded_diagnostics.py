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
import argparse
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
ev5 = importlib.import_module("locked_external_validation")

CFG = json.loads((ROOT / "config.json").read_text(encoding="utf-8"))
PROT = ROOT / "protocol"
RES = ROOT / "results"
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
MODELS = ("PLS", "Ridge", "SVM", "RF")


def run_v3_scientific_controls() -> dict:
    """Verify (1) H5 pure-selection negative control at top_k=p yields exact 0.0 and
    (2) TSCI_d2 vs direct duplicate fraction behavior across multiplicities 1, 2, 3."""
    rng = np.random.default_rng(90210)
    G, p, r = 30, 25, 3
    groups = np.repeat(np.arange(G), r)
    latent = rng.normal(size=(G, 5))
    X = (latent @ rng.normal(size=(5, p)))[groups]
    X += rng.normal(size=(G * r, p)) * np.exp(rng.normal(size=(G * r, 1)))
    y = (latent[:, 0] + 0.4 * rng.normal(size=G))[groups] + 0.05 * rng.normal(size=G * r)
    h5_neg = lib.evaluate_preprocessing_leakage(X, groups, y, "reg", 0, top_k=p, seed=20261127)
    assert abs(h5_neg["delta_sup_selectk_pure"]) <= 1e-12, f"H5 top_k=p pure contrast non-zero: {h5_neg['delta_sup_selectk_pure']}"
    assert abs(h5_neg["delta_sup_selectk_fixlv"]) <= 1e-12, f"H5 top_k=p fixlv contrast non-zero: {h5_neg['delta_sup_selectk_fixlv']}"

    rng2 = np.random.default_rng(314159)
    base = rng2.normal(size=(20, 60))
    mult_check = {}
    for mult in (1, 2, 3):
        st = lib.compute_tsci_audit(np.repeat(base, mult, axis=0), n_null=5, match_space=True, seed=314159)
        mult_check[f"mult_{mult}"] = {
            "tsci_d2": round(float(st["tsci_d2"]), 6),
            "frac_exact_dup": round(float(st["frac_exact_dup"]), 6),
            "frac_near_dup_05": round(float(st["frac_near_dup_05"]), 6),
        }
    assert mult_check["mult_2"]["tsci_d2"] >= 0.999
    assert mult_check["mult_3"]["tsci_d2"] == 0.0
    assert mult_check["mult_3"]["frac_exact_dup"] == 1.0
    assert mult_check["mult_3"]["frac_near_dup_05"] == 1.0

    ctrl_out = {
        "H5_top_k_eq_p_negative_control": {
            "status": "PASS",
            "delta_sup_selectk_pure": float(h5_neg["delta_sup_selectk_pure"]),
            "delta_sup_selectk_fixlv": float(h5_neg["delta_sup_selectk_fixlv"]),
        },
        "H3_multiplicity_1_2_3_behavior": {
            "status": "PASS",
            **mult_check,
        },
    }
    (RES / "v3_scientific_controls.json").write_text(json.dumps(ctrl_out, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(
        f"  [CTRL PASS] H5 top_k=p: pure={h5_neg['delta_sup_selectk_pure']:.2e}, fixLV={h5_neg['delta_sup_selectk_fixlv']:.2e} | "
        f"Dup mult=3: d2={mult_check['mult_3']['tsci_d2']:.1f}, exact={mult_check['mult_3']['frac_exact_dup']:.1f}",
        flush=True,
    )
    return ctrl_out


def write_or_verify_protocol_amendment():
    """Preserve original frozen protocol locks byte-for-byte and record a signed LF amendment
    linking the pre-freeze hashes to the corrected post-freeze harmonized dataset manifest."""
    am_path = PROT / "protocol_amendment_v2.json"
    am_sha_path = PROT / "protocol_amendment_v2.sha256"
    orig_split_sha = (PROT / "dataset_split_lock.sha256").read_text(encoding="utf-8").strip().split()[0]
    orig_prot_sha = (PROT / "preanalysis_protocol.sha256").read_text(encoding="utf-8").strip().split()[0]
    exp_harm = json.loads((DATA_PROC / "expected_harmonized_sha256.json").read_text(encoding="utf-8"))

    if am_path.exists() and am_sha_path.exists():
        exp_h = am_sha_path.read_text(encoding="utf-8").strip().split()[0]
        act_h = hashlib.sha256(am_path.read_bytes()).hexdigest()
        assert act_h == exp_h, f"protocol_amendment_v2.json SHA-256 mismatch: {act_h} != {exp_h}"
        am_doc = json.loads(am_path.read_text(encoding="utf-8"))
        assert am_doc["expected_harmonized_sha256"] == exp_harm, "Amendment harmonized SHA-256 map mismatch!"
        print(f"  [VERIFIED] Existing protocol_amendment_v2.json (read-only) -> SHA-256: {act_h[:16]}...", flush=True)
        return

    amendment = {
        "schema_version": "2.0",
        "amendment_date": "2026-11-27",
        "original_dataset_split_lock_sha256": orig_split_sha,
        "original_preanalysis_protocol_sha256": orig_prot_sha,
        "note": "Original frozen protocol files remain preserved byte-for-byte; this amendment records post-freeze parser corrections and expanded diagnostic analyses on the identical 16-dataset held-out split.",
        "data_corrections": [
            {
                "slug": "eco_sierra_fresh",
                "raw_file": "ecosis_sierra_fresh.csv.gz",
                "raw_uncompressed_sha256": "cd60ba536da656326fb3af5bba3e594e9274f837f395be2d2a11af66db10a7ac",
                "old_harmonized_sha256": "1a773932ed2997d0d4ae5eabd3af0d6e3106aa4726b02828f55161ab364e42c8",
                "new_harmonized_sha256": exp_harm["eco_sierra_fresh"],
                "reason": "EcoSIS export places one first-scan specimen reflectance block in columns 350..2500 and all 363 individual leaf-clip reflectance replicates in columns 350.1..2500.1 (verified by exact 6-decimal equality of the first replicate per sample_id between both blocks and part_of_plant='Leaf' across all 363 rows). Parser switched from un-suffixed to .1 block.",
                "affected_analyses": ["H1a", "H1b", "H2", "H3", "H4", "H5"],
            },
            {
                "slug": "zen_pea_forage",
                "old_modality_label": "VNIR-NIR HSI",
                "new_modality_label": "VNIR-SWIR",
                "harmonized_sha256_unchanged": exp_harm["zen_pea_forage"],
                "reason": "Corrected instrument modality label to match SVC HR-1024i leaf-clip point spectroradiometer (3 leaves per plot; Sangjan et al. 2023). Numeric spectral arrays unchanged.",
                "affected_analyses": ["Modality metadata and figure/table labels only"],
            },
        ],
        "locked_vs_postfreeze_registry": {
            "locked_confirmatory": [
                "H1a: Random vs. Group-blocked 5-fold CV (PLS primary; Ridge, RBF-SVM, RF sensitivity)",
                "H1b: Group-shuffled zero-signal Ghost excess (Random vs. Group-blocked CV across 4 learners)",
                "H2: Proposition 1 unlabeled Eq. (3) Spearman correlation with empirical Ghost excess",
                "H3_full: Full-matrix vs. 1-scan control TSCI evaluation (matched-space audit added post-freeze)",
                "H4_k0: Fixed scan count (kappa = 0) Ridge r = 1 vs. r = 3 (averaged & pooled)",
                "H5_base: Global unsup. PCA, global outer-CV PLS LV tuning, and combined SelectKBest+LV",
            ],
            "postfreeze_exploratory_diagnostics": [
                "Proposition 1 single-factor baseline comparisons (ICC alone, mean_r alone, q_bar alone; real-target delta correlations)",
                "Grouping-unit subgroup splits (Specimen/batch K=8 vs. Plot/species/site K=8; High-homogeneity K=14) and Pine FT-IR tissue stratification",
                "H3 unmatched row-count N confounding baseline, nominal control FPR audit, 10-repeat size-matched (M vs. M) r=2 and r=3 LODO benchmarks, and controlled pair-duplication stress test",
                "H4 positive cost-ratio exploration (kappa in {5, 10, 20}), PLS budget frontier, common-baseline pooled vs. averaged r=3 direct contrast, and ICC-vs-gain correlation",
                "H5 scaling-isolated pure SelectKBest(25) (nested LV and fixed LV=6) plus top_k=p negative control",
            ],
        },
        "expected_harmonized_sha256": exp_harm,
    }
    raw_b = (json.dumps(amendment, indent=2) + "\n").encode("utf-8")
    h = hashlib.sha256(raw_b).hexdigest()
    am_path.write_bytes(raw_b)
    am_sha_path.write_text(f"{h}  protocol_amendment_v2.json\n", encoding="utf-8", newline="\n")
    print(f"  [OK] Signed protocol_amendment_v2.json (LF SHA-256: {h[:16]}...)", flush=True)


def run_worker_h4_h5_only(args):
    """Fast worker re-running ONLY the corrected H4 (common r=1 baseline + shared inner splits)
    and corrected H5 (fold-internal scaling isolated SelectKBest)."""
    idx, slug = args
    ts = time.time()
    ds = ing.load_dataset(slug)
    X, groups, y, task, audit = ds["X"], ds["groups"], ds["y"], ds["task"], ds["audit"]
    n_classes = len(ds["classes"]) if task == "clf" else 0
    seed = CFG["random_seed"] + 5000 + idx * 1000
    n_folds = CFG["n_folds"]
    n_bud_rep = CFG["n_budget_repeats"]

    h4_rows = []
    for model_m in ("Ridge", "PLS"):
        for kap in (0.0, 5.0, 10.0, 20.0):
            bud = lib.evaluate_budget_frontier(
                X, groups, y, task, n_classes, n_repeats=n_bud_rep, seed=seed + 600, model_name=model_m, kappa=kap
            )
            if bud.get("eligible"):
                h4_rows.append({
                    "slug": slug, "short_name": audit["short_name"], "modality": audit["modality"], "task": task,
                    "is_specimen_replicate": audit["is_specimen_replicate"],
                    "model": model_m, "kappa": float(kap), "has_r3": bool(3 in bud["r_levels"]),
                    "budget_B": int(bud["budget_B"]), "nu_r1": int(bud["nu_r1"]), "nu_r3": int(bud["nu_r3"]),
                    "n_valid_repeats": int(bud["n_valid_repeats"]),
                    "pool_r1_mean": round(bud["pool_r1_mean"], 6), "pool_r1_mcse": round(bud["pool_r1_mcse"], 6),
                    "pool_r2_mean": round(bud.get("pool_r2_mean", np.nan), 6),
                    "pool_r3_mean": round(bud.get("pool_r3_mean", np.nan), 6),
                    "pool_r3_mcse": round(bud.get("pool_r3_mcse", np.nan), 6),
                    "gain_r1_vs_r2_pool": round(bud.get("gain_r1_vs_r2_pool", np.nan), 6),
                    "gain_r1_vs_r2_pool_mcse": round(bud.get("gain_r1_vs_r2_pool_mcse", np.nan), 6),
                    "gain_r1_vs_r3_pool": round(bud.get("gain_r1_vs_r3_pool", np.nan), 6),
                    "gain_r1_vs_r3_pool_mcse": round(bud.get("gain_r1_vs_r3_pool_mcse", np.nan), 6),
                    "avg_r1_mean": round(bud["avg_r1_mean"], 6), "avg_r3_mean": round(bud.get("avg_r3_mean", np.nan), 6),
                    "gain_r1_vs_r2_avg": round(bud.get("gain_r1_vs_r2_avg", np.nan), 6),
                    "gain_r1_vs_r3_avg": round(bud.get("gain_r1_vs_r3_avg", np.nan), 6),
                    "gain_r1_vs_r3_avg_mcse": round(bud.get("gain_r1_vs_r3_mcse", np.nan), 6),
                    "diff_pool_minus_avg_r3": round(bud.get("diff_pool_minus_avg_r3", np.nan), 6),
                    "diff_pool_minus_avg_r3_mcse": round(bud.get("diff_pool_minus_avg_r3_mcse", np.nan), 6),
                })

    pre = lib.evaluate_preprocessing_leakage(
        X, groups, y, task, n_classes, n_folds=n_folds, top_k=CFG["preproc_top_k_features"], seed=seed + 800
    )
    h5_row = {
        "slug": slug, "short_name": audit["short_name"], "modality": audit["modality"], "task": task,
        "N": audit["harmonized_n"], "p": audit["n_wavelengths"], "G": audit["n_groups"],
        **{k: round(v, 6) for k, v in pre.items()},
    }
    return {"idx": idx, "slug": slug, "elapsed": round(time.time() - ts, 1), "h4_rows": h4_rows, "h5_row": h5_row}


def lodo_threshold_metrics(pos_scores, neg_scores, q=0.95):
    """Out-of-sample Leave-One-Dataset-Out (LODO) threshold calibrated strictly on the other K-1 controls."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    K = len(pos)
    tp = 0
    fp = 0
    for i in range(K):
        neg_train = np.delete(neg, i)
        thr = float(np.quantile(neg_train, q))
        if pos[i] > thr:
            tp += 1
        if neg[i] > thr:
            fp += 1
    return {
        "lodo_sens": float(tp / K),
        "lodo_fpr": float(fp / K),
        "lodo_tp": int(tp),
        "lodo_fp": int(fp),
        "K": int(K),
    }


def run_worker_revision(args):
    """Execute clean H3 (matched-space + size-matched multi-r + dup stress), H4 (pooled/avg Ridge+PLS + kappa), and clean nested H5 for 1 dataset."""
    idx, slug = args
    ts = time.time()
    n_folds = CFG["n_folds"]
    n_bud_rep = CFG["n_budget_repeats"]
    ds = ing.load_dataset(slug)
    X, groups, y, task = ds["X"], ds["groups"], ds["y"], ds["task"]
    audit = ds["audit"]
    n_classes = len(ds["classes"]) if task == "clf" else 0
    seed = CFG["random_seed"] + 5000 + idx * 1000

    # --- 1. If eco_sierra_fresh, re-run full Proposition 1 (ICC + Real CV + Ghost CV) on the FIXED 363 individual leaf spectra ---
    sierra_update = None
    if slug == "eco_sierra_fresh":
        sierra_update = ev5.process_single_dataset((idx, slug))

    # --- 2. Clean H3: Matched-space Full vs 1-scan + Size-matched (M vs M, 10 repeats) r=2 & r=3 + Exact/Near-Dup stress ---
    X_dedup = lib.build_full_dedup_control(X, groups, seed=seed + 301)
    h3_full_rows = []
    for prep_m in ("raw", "snv", "sg1", "sg2"):
        for dist_m in ("euclidean", "cosine"):
            autosc = (dist_m == "euclidean")
            nn_use = 50 if (prep_m == "snv" and dist_m == "euclidean") else 30
            r_full = lib.compute_tsci_audit(X, preproc=prep_m, metric=dist_m, autoscale=autosc, n_null=nn_use, seed=seed + 402, match_space=True)
            r_ded = lib.compute_tsci_audit(X_dedup, preproc=prep_m, metric=dist_m, autoscale=autosc, n_null=nn_use, seed=seed + 403, match_space=True)
            h3_full_rows.append({
                "slug": slug, "short_name": audit["short_name"], "modality": audit["modality"],
                "preproc": prep_m, "metric": dist_m, "N_full": int(X.shape[0]), "N_dedup": int(X_dedup.shape[0]),
                "full_tsci_obs": round(r_full["tsci_obs"], 6), "dedup_tsci_obs": round(r_ded["tsci_obs"], 6),
                "full_tsci_d2": round(r_full["tsci_d2"], 6), "dedup_tsci_d2": round(r_ded["tsci_d2"], 6),
                "full_tsci_delta": round(r_full["tsci_delta"], 6), "dedup_tsci_delta": round(r_ded["tsci_delta"], 6),
                "full_tsci_z": round(r_full["tsci_z"], 6), "dedup_tsci_z": round(r_ded["tsci_z"], 6),
                "full_tsci_p": round(r_full["tsci_p"], 6), "dedup_tsci_p": round(r_ded["tsci_p"], 6),
                "full_frac_exact_dup": round(r_full["frac_exact_dup"], 6),
                "full_frac_near_dup_05": round(r_full["frac_near_dup_05"], 6),
                "dedup_frac_near_dup_05": round(r_ded["frac_near_dup_05"], 6),
            })

    # Size-matched (M vs M) across 10 subsampling repeats for r=2 (all 16) and r=3 (eligible 14), matched-space!
    h3_matched_rows = []
    for r_targ in (2, 3):
        for prep_m in ("snv", "sg1"):
            tw_z, in_z, tw_dl, in_dl, tw_d2, in_d2, tw_med, in_med, tw_p, in_p, m_list = ([] for _ in range(11))
            for rep_m in range(10):
                Xi, Xr, M_sz = lib.build_matched_m_multi_r(X, groups, r_target=r_targ, seed=seed + 900 + r_targ * 100 + rep_m * 17)
                if Xi is None:
                    break
                m_list.append(M_sz)
                ri = lib.compute_tsci_audit(Xi, preproc=prep_m, metric="euclidean", autoscale=True, n_null=30, seed=seed + 1200 + rep_m, match_space=True)
                rr = lib.compute_tsci_audit(Xr, preproc=prep_m, metric="euclidean", autoscale=True, n_null=30, seed=seed + 1300 + rep_m, match_space=True)
                tw_z.append(rr["tsci_z"]); in_z.append(ri["tsci_z"])
                tw_dl.append(rr["tsci_delta"]); in_dl.append(ri["tsci_delta"])
                tw_d2.append(rr["tsci_d2"]); in_d2.append(ri["tsci_d2"])
                tw_med.append(rr["tsci_obs"]); in_med.append(ri["tsci_obs"])
                tw_p.append(rr["tsci_p"]); in_p.append(ri["tsci_p"])
            if m_list:
                h3_matched_rows.append({
                    "slug": slug, "short_name": audit["short_name"], "modality": audit["modality"],
                    "r_target": int(r_targ), "preproc": prep_m, "matched_M": int(m_list[0]), "n_repeats": len(m_list),
                    "rep_tsci_z": round(float(np.mean(tw_z)), 6), "indep_tsci_z": round(float(np.mean(in_z)), 6),
                    "diff_tsci_z": round(float(np.mean(np.array(tw_z) - np.array(in_z))), 6),
                    "rep_tsci_delta": round(float(np.mean(tw_dl)), 6), "indep_tsci_delta": round(float(np.mean(in_dl)), 6),
                    "diff_tsci_delta": round(float(np.mean(np.array(tw_dl) - np.array(in_dl))), 6),
                    "rep_tsci_d2": round(float(np.mean(tw_d2)), 6), "indep_tsci_d2": round(float(np.mean(in_d2)), 6),
                    "diff_tsci_d2": round(float(np.mean(np.array(tw_d2) - np.array(in_d2))), 6),
                    "rep_tsci_med": round(float(np.mean(tw_med)), 6), "indep_tsci_med": round(float(np.mean(in_med)), 6),
                    "rep_fpr_p05": round(float(np.mean(np.array(tw_p) <= 0.05)), 4),
                    "indep_fpr_p05": round(float(np.mean(np.array(in_p) <= 0.05)), 4),
                })

    # Controlled exact & 1%-jitter near-duplicate stress test on independent 1-scan control (matched M vs M)
    rng_dup = np.random.default_rng(seed + 1777)
    G_d = X_dedup.shape[0]
    M_dup = (G_d // 2) * 2
    idx_ctrl = rng_dup.choice(G_d, size=M_dup, replace=False)
    X_ctrl_dup = X_dedup[idx_ctrl]
    half_idx = rng_dup.choice(G_d, size=M_dup // 2, replace=False)
    X_exact_dup = np.vstack([X_dedup[half_idx], X_dedup[half_idx]])
    ch_sd = np.std(X_dedup, axis=0, keepdims=True)
    X_near_dup = np.vstack([X_dedup[half_idx], X_dedup[half_idx] + rng_dup.normal(0.0, 0.01 * ch_sd, size=(M_dup // 2, X_dedup.shape[1]))])
    st_ctrl = lib.compute_tsci_audit(X_ctrl_dup, preproc="snv", metric="euclidean", autoscale=True, n_null=20, seed=seed + 1801, match_space=True)
    st_ex = lib.compute_tsci_audit(X_exact_dup, preproc="snv", metric="euclidean", autoscale=True, n_null=20, seed=seed + 1802, match_space=True)
    st_nr = lib.compute_tsci_audit(X_near_dup, preproc="snv", metric="euclidean", autoscale=True, n_null=20, seed=seed + 1803, match_space=True)
    h3_dup_row = {
        "slug": slug, "short_name": audit["short_name"], "M_dup": int(M_dup),
        "ctrl_near_dup_05": round(st_ctrl["frac_near_dup_05"], 6),
        "exact_dup_near_dup_05": round(st_ex["frac_near_dup_05"], 6),
        "near1pct_near_dup_05": round(st_nr["frac_near_dup_05"], 6),
        "ctrl_tsci_d2": round(st_ctrl["tsci_d2"], 6),
        "exact_dup_tsci_d2": round(st_ex["tsci_d2"], 6),
        "near1pct_tsci_d2": round(st_nr["tsci_d2"], 6),
        "ctrl_min_rel_d1": round(st_ctrl["min_rel_d1"], 6),
        "near1pct_min_rel_d1": round(st_nr["min_rel_d1"], 6),
    }

    # --- 3. Clean H4: Pooled-primary & Averaged-secondary for Ridge + PLS across kappa in {0, 5, 10, 20} ---
    h4_rows = []
    for model_m in ("Ridge", "PLS"):
        for kap in (0.0, 5.0, 10.0, 20.0):
            bud = lib.evaluate_budget_frontier(
                X, groups, y, task, n_classes, n_repeats=n_bud_rep, seed=seed + 600, model_name=model_m, kappa=kap
            )
            if bud.get("eligible"):
                h4_rows.append({
                    "slug": slug, "short_name": audit["short_name"], "modality": audit["modality"], "task": task,
                    "is_specimen_replicate": audit["is_specimen_replicate"],
                    "model": model_m, "kappa": float(kap), "has_r3": bool(3 in bud["r_levels"]),
                    "budget_B": int(bud["budget_B"]), "nu_r1": int(bud["nu_r1"]), "nu_r3": int(bud["nu_r3"]),
                    "n_valid_repeats": int(bud["n_valid_repeats"]),
                    "pool_r1_mean": round(bud["pool_r1_mean"], 6), "pool_r1_mcse": round(bud["pool_r1_mcse"], 6),
                    "pool_r2_mean": round(bud.get("pool_r2_mean", np.nan), 6),
                    "pool_r3_mean": round(bud.get("pool_r3_mean", np.nan), 6),
                    "pool_r3_mcse": round(bud.get("pool_r3_mcse", np.nan), 6),
                    "gain_r1_vs_r2_pool": round(bud.get("gain_r1_vs_r2_pool", np.nan), 6),
                    "gain_r1_vs_r2_pool_mcse": round(bud.get("gain_r1_vs_r2_pool_mcse", np.nan), 6),
                    "gain_r1_vs_r3_pool": round(bud.get("gain_r1_vs_r3_pool", np.nan), 6),
                    "gain_r1_vs_r3_pool_mcse": round(bud.get("gain_r1_vs_r3_pool_mcse", np.nan), 6),
                    "avg_r1_mean": round(bud["avg_r1_mean"], 6), "avg_r3_mean": round(bud.get("avg_r3_mean", np.nan), 6),
                    "gain_r1_vs_r2_avg": round(bud.get("gain_r1_vs_r2_avg", np.nan), 6),
                    "gain_r1_vs_r3_avg": round(bud.get("gain_r1_vs_r3_avg", np.nan), 6),
                    "gain_r1_vs_r3_avg_mcse": round(bud.get("gain_r1_vs_r3_mcse", np.nan), 6),
                    "diff_pool_minus_avg_r3": round(bud.get("diff_pool_minus_avg_r3", np.nan), 6),
                    "diff_pool_minus_avg_r3_mcse": round(bud.get("diff_pool_minus_avg_r3_mcse", np.nan), 6),
                })

    # --- 4. Clean Truly-Nested H5 Preprocessing Decomposition ---
    pre = lib.evaluate_preprocessing_leakage(
        X, groups, y, task, n_classes, n_folds=n_folds, top_k=CFG["preproc_top_k_features"], seed=seed + 800
    )
    h5_row = {
        "slug": slug, "short_name": audit["short_name"], "modality": audit["modality"], "task": task,
        "N": audit["harmonized_n"], "p": audit["n_wavelengths"], "G": audit["n_groups"],
        **{k: round(v, 6) for k, v in pre.items()},
    }

    return {
        "idx": idx, "slug": slug, "elapsed": round(time.time() - ts, 1),
        "sierra_update": sierra_update,
        "h3_full": h3_full_rows, "h3_matched": h3_matched_rows, "h3_dup": h3_dup_row,
        "h4_rows": h4_rows, "h5_row": h5_row,
    }


def run_pine_tissue_stratified():
    df_p = pd.read_csv(DATA_RAW / "pine_ftir.csv.gz", low_memory=False)
    wl_p = [c for c in df_p.columns if str(c).startswith("X") and str(c)[1:].isdigit()]
    rows = []
    for tis in sorted(df_p["Tissue"].unique()):
        sub = df_p[df_p["Tissue"] == tis]
        Xp = sub[wl_p].to_numpy(dtype=np.float64)
        gp = sub["Tree"].astype(str).to_numpy()
        y_raw = sub["Inoculation2"].astype(str).to_numpy()
        cls = sorted(list(set(y_raw)))
        yp = np.array([cls.index(v) for v in y_raw], dtype=np.int32)
        icc = lib.compute_spectral_icc(Xp, gp, preproc="snv")
        theo = lib.theoretical_ghost_r2_ridge(icc["icc_auto"], icc["group_sizes"], n_folds=5, ridge_lambda=0.05)
        r_pls = np.mean([lib.run_cv_once(Xp, gp, yp, "clf", "PLS", "random", 5, 2026 + k * 31, 2)["primary"] for k in range(5)])
        g_pls = np.mean([lib.run_cv_once(Xp, gp, yp, "clf", "PLS", "group", 5, 2026 + k * 31, 2)["primary"] for k in range(5)])
        rng = np.random.default_rng(20261126 + (1 if tis == "Needle" else 2))
        nys = [lib.permute_group_labels(gp, yp, "clf", rng) for _ in range(20)]
        br = lib.run_ghost_cv_batch(Xp, gp, nys, "clf", "random", 5, 2026 + 200, 2)
        bg = lib.run_ghost_cv_batch(Xp, gp, nys, "clf", "group", 5, 2026 + 200, 2)
        rows.append({
            "tissue": tis, "N": int(len(Xp)), "G": int(len(np.unique(gp))), "mean_r": round(icc["mean_r"], 2),
            "icc_snv": round(icc["icc_spec"], 4), "icc_auto": round(icc["icc_auto"], 4),
            "theo_ghost_r2_auto": round(theo, 4),
            "real_pls_random": round(float(r_pls), 4), "real_pls_group": round(float(g_pls), 4),
            "real_pls_delta": round(float(r_pls - g_pls), 4),
            "ghost_pls_rand": round(float(np.mean([d["norm_excess"] for d in br["PLS"]])), 4),
            "ghost_rf_rand": round(float(np.mean([d["norm_excess"] for d in br["RF"]])), 4),
            "ghost_rf_group": round(float(np.mean([d["norm_excess"] for d in bg["RF"]])), 4),
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--v3-fast", action="store_true", help="Recompute only corrected H4 and H5 while preserving verified H1/H3/Pine CSVs.")
    args, _ = parser.parse_known_args()

    t0 = time.time()
    print("=== STEP A: RE-HARMONIZE CATALOG & ENFORCE READ-ONLY RAW + HARMONIZED HASHES ===", flush=True)
    ing.main()
    write_or_verify_protocol_amendment()
    print("\n=== STEP A2: RUN SCIENTIFIC NEGATIVE CONTROLS (H5 top_k=p & DUP MULTIPLICITY) ===", flush=True)
    run_v3_scientific_controls()

    heldout = CFG["heldout_datasets"]
    if args.v3_fast:
        print(f"\n=== STEP B (FAST V3): RE-RUNNING CORRECTED H4 & H5 ACROSS K={len(heldout)} DATASETS (6 WORKERS) ===", flush=True)
        res_map = {}
        with ProcessPoolExecutor(max_workers=6) as ex:
            futs = {ex.submit(run_worker_h4_h5_only, (i, sl)): sl for i, sl in enumerate(heldout)}
            done = 0
            for fut in as_completed(futs):
                r = fut.result()
                done += 1
                res_map[r["idx"]] = r
                h5 = r["h5_row"]
                print(
                    f"  [{done:2d}/16] {r['slug']:19s} ({r['elapsed']:5.1f}s) | "
                    f"H5 pure_sel={h5['delta_sup_selectk_pure']:+.4f} (fixLV={h5['delta_sup_selectk_fixlv']:+.4f}, tune={h5['delta_global_tune']:+.4f}, pca={h5['delta_unsup_pca']:+.4f})",
                    flush=True,
                )
        df_meta = pd.read_csv(RES / "heldout_dataset_icc_summary.csv")
        df_real = pd.read_csv(RES / "heldout_theorem1_real_cv.csv")
        df_ghost = pd.read_csv(RES / "heldout_theorem1_ghost_cv.csv")
        df_h3_full = pd.read_csv(RES / "heldout_h3_matchedspace_full.csv")
        df_h3_matched = pd.read_csv(RES / "heldout_h3_sizematched_multir.csv")
        df_h3_dup = pd.read_csv(RES / "heldout_h3_duplicate_stress.csv")
        df_h3_roc = pd.read_csv(RES / "heldout_theorem2_roc_summary.csv")
        df_pine_strat = pd.read_csv(RES / "heldout_pine_tissue_stratified.csv")
        df_base_comp = pd.read_csv(RES / "heldout_prop1_baseline_comparisons.csv")
        pine_strat = df_pine_strat.to_dict(orient="records")

        h4_all, h5_all = [], []
        for i in range(len(heldout)):
            h4_all.extend(res_map[i]["h4_rows"])
            h5_all.append(res_map[i]["h5_row"])
        df_h4_all = pd.DataFrame(h4_all)
        df_h5_clean = pd.DataFrame(h5_all)
        icc_lut = df_meta.set_index("slug")["icc_auto"].to_dict()
        df_h4_all.to_csv(RES / "heldout_h4_budget_kappa_models.csv", index=False)
        df_h5_clean.to_csv(RES / "heldout_theorem3_preproc_leakage.csv", index=False)
        df_bud_k0 = df_h4_all[(df_h4_all["model"] == "Ridge") & (df_h4_all["kappa"] == 0.0)].copy()
        df_bud_k0["icc_auto"] = df_bud_k0["slug"].map(icc_lut)
        for kap in (1, 5, 10, 20):
            df_bud_k0[f"r_star_kappa{kap}"] = [round(lib.theoretical_optimal_r(v, float(kap)), 4) for v in df_bud_k0["icc_auto"]]
        df_bud_k0.to_csv(RES / "heldout_theorem3_budget_frontier.csv", index=False)
    else:
        print(f"\n=== STEP B: RUNNING CLEAN REVISION RE-ANALYSES ACROSS K={len(heldout)} HELD-OUT DATASETS (6 WORKERS) ===", flush=True)
        res_map = {}
        with ProcessPoolExecutor(max_workers=6) as ex:
            futs = {ex.submit(run_worker_revision, (i, sl)): sl for i, sl in enumerate(heldout)}
            done = 0
            for fut in as_completed(futs):
                r = fut.result()
                done += 1
                res_map[r["idx"]] = r
                h5 = r["h5_row"]
                print(
                    f"  [{done:2d}/16] {r['slug']:19s} ({r['elapsed']:5.1f}s) | "
                    f"H5 pure_sel={h5['delta_sup_selectk_pure']:+.3f} (fixLV={h5['delta_sup_selectk_fixlv']:+.3f}, tune={h5['delta_global_tune']:+.3f}, pca={h5['delta_unsup_pca']:+.3f})",
                    flush=True,
                )

        # 1. Update Proposition 1 tables with FIXED eco_sierra_fresh (true 363 individual leaf spectra) + zen_pea_forage modality label
        df_meta = pd.read_csv(RES / "heldout_dataset_icc_summary.csv")
        df_real = pd.read_csv(RES / "heldout_theorem1_real_cv.csv")
        df_ghost = pd.read_csv(RES / "heldout_theorem1_ghost_cv.csv")

        for df_x in (df_meta, df_real, df_ghost):
            df_x.loc[df_x["slug"] == "zen_pea_forage", "short_name"] = "Pea Forage"
            df_x.loc[df_x["slug"] == "zen_pea_forage", "modality"] = "VNIR-SWIR"

        sierra_idx = heldout.index("eco_sierra_fresh")
        s_up = res_map[sierra_idx]["sierra_update"]
        assert s_up is not None
        df_meta = pd.concat([df_meta[df_meta["slug"] != "eco_sierra_fresh"], pd.DataFrame([s_up["meta"]])], ignore_index=True)
        df_real = pd.concat([df_real[df_real["slug"] != "eco_sierra_fresh"], pd.DataFrame(s_up["real"])], ignore_index=True)
        df_ghost = pd.concat([df_ghost[df_ghost["slug"] != "eco_sierra_fresh"], pd.DataFrame(s_up["ghost"])], ignore_index=True)

        ord_map = {sl: i for i, sl in enumerate(heldout)}
        df_meta["__o"] = df_meta["slug"].map(ord_map); df_meta = df_meta.sort_values("__o").drop(columns="__o").reset_index(drop=True)
        df_real["__o"] = df_real["slug"].map(ord_map); df_real["__m"] = df_real["model"].map({m: i for i, m in enumerate(MODELS)})
        df_real = df_real.sort_values(["__o", "__m"]).drop(columns=["__o", "__m"]).reset_index(drop=True)
        df_ghost["__o"] = df_ghost["slug"].map(ord_map); df_ghost["__m"] = df_ghost["model"].map({m: i for i, m in enumerate(MODELS)})
        df_ghost = df_ghost.sort_values(["__o", "__m"]).drop(columns=["__o", "__m"]).reset_index(drop=True)

        df_meta.to_csv(RES / "heldout_dataset_icc_summary.csv", index=False)
        df_real.to_csv(RES / "heldout_theorem1_real_cv.csv", index=False)
        df_ghost.to_csv(RES / "heldout_theorem1_ghost_cv.csv", index=False)

        h3_full_all, h3_matched_all, h3_dup_all, h4_all, h5_all = [], [], [], [], []
        for i in range(len(heldout)):
            r = res_map[i]
            h3_full_all.extend(r["h3_full"])
            h3_matched_all.extend(r["h3_matched"])
            h3_dup_all.append(r["h3_dup"])
            h4_all.extend(r["h4_rows"])
            h5_all.append(r["h5_row"])

        df_h3_full = pd.DataFrame(h3_full_all)
        df_h3_matched = pd.DataFrame(h3_matched_all)
        df_h3_dup = pd.DataFrame(h3_dup_all)
        df_h4_all = pd.DataFrame(h4_all)
        df_h5_clean = pd.DataFrame(h5_all)

        icc_lut = df_meta.set_index("slug")["icc_auto"].to_dict()
        df_h3_full["icc_auto"] = df_h3_full["slug"].map(icc_lut)
        df_h3_matched["icc_auto"] = df_h3_matched["slug"].map(icc_lut)

        df_h3_full.to_csv(RES / "heldout_h3_matchedspace_full.csv", index=False)
        df_h3_matched.to_csv(RES / "heldout_h3_sizematched_multir.csv", index=False)
        df_h3_dup.to_csv(RES / "heldout_h3_duplicate_stress.csv", index=False)
        df_h4_all.to_csv(RES / "heldout_h4_budget_kappa_models.csv", index=False)
        df_h5_clean.to_csv(RES / "heldout_theorem3_preproc_leakage.csv", index=False)

        df_bud_k0 = df_h4_all[(df_h4_all["model"] == "Ridge") & (df_h4_all["kappa"] == 0.0)].copy()
        df_bud_k0["icc_auto"] = df_bud_k0["slug"].map(icc_lut)
        for kap in (1, 5, 10, 20):
            df_bud_k0[f"r_star_kappa{kap}"] = [round(lib.theoretical_optimal_r(v, float(kap)), 4) for v in df_bud_k0["icc_auto"]]
        df_bud_k0.to_csv(RES / "heldout_theorem3_budget_frontier.csv", index=False)

        pine_strat = run_pine_tissue_stratified()
        df_pine_strat = pd.DataFrame(pine_strat)
        df_pine_strat.to_csv(RES / "heldout_pine_tissue_stratified.csv", index=False)

        base_comp_rows = []
        for m in MODELS:
            sg = df_ghost[df_ghost["model"] == m].merge(df_meta[["slug", "mean_r"]], on="slug")
            sr = df_real[df_real["model"] == m]
            for pred_name, col_vals in [
                ("Eq3_theo_ghost_r2_auto", sg["theo_ghost_r2_auto"]),
                ("Eq3_theo_ghost_r2_snv", sg["theo_ghost_r2_snv"]),
                ("ICC_auto_alone", sg["icc_auto"]),
                ("mean_r_alone", sg["mean_r"]),
                ("q_bar_alone", sg["q_bar"]),
            ]:
                rg, pg = spearmanr(col_vals, sg["ghost_random_excess_mean"])
                rr, pr = spearmanr(col_vals, sr["delta_real_mean"])
                base_comp_rows.append({
                    "model": m, "predictor": pred_name,
                    "ghost_spearman_rho": round(float(rg), 4), "ghost_p": float(pg),
                    "real_spearman_rho": round(float(rr), 4), "real_p": float(pr),
                })
        df_base_comp = pd.DataFrame(base_comp_rows)
        df_base_comp.to_csv(RES / "heldout_prop1_baseline_comparisons.csv", index=False)

        h3_roc_rows = []
        snv_f = df_h3_full[(df_h3_full["preproc"] == "snv") & (df_h3_full["metric"] == "euclidean")]
        yb16 = np.concatenate([np.ones(16), np.zeros(16)])
        auc_rowcount = float(roc_auc_score(yb16, np.concatenate([snv_f["N_full"], snv_f["N_dedup"]])))
        h3_roc_rows.append({
            "design": "Full_vs_1scan_unmatched", "preproc": "NONE", "metric": "row_count_N",
            "statistic": "Row_count_N_baseline", "K": 16,
            "mean_pos": round(float(snv_f["N_full"].mean()), 2), "mean_neg": round(float(snv_f["N_dedup"].mean()), 2),
            "wins": 16, "roc_auc": round(auc_rowcount, 6),
            "nominal_p05_pos_rate": np.nan, "nominal_p05_ctrl_fpr": np.nan,
            "lodo_sens": lodo_threshold_metrics(snv_f["N_full"], snv_f["N_dedup"])["lodo_sens"],
            "lodo_fpr": lodo_threshold_metrics(snv_f["N_full"], snv_f["N_dedup"])["lodo_fpr"],
            "p_signflip": 3.0517578125e-05, "p_wilcoxon": 3.0517578125e-05,
        })
        for prep_m in ("raw", "snv", "sg1", "sg2"):
            for dist_m in ("euclidean", "cosine"):
                sub = df_h3_full[(df_h3_full["preproc"] == prep_m) & (df_h3_full["metric"] == dist_m)]
                for st_lbl, cp, cn in [
                    ("TSCI_z", "full_tsci_z", "dedup_tsci_z"),
                    ("TSCI_delta", "full_tsci_delta", "dedup_tsci_delta"),
                    ("TSCI_obs", "full_tsci_obs", "dedup_tsci_obs"),
                    ("TSCI_d2", "full_tsci_d2", "dedup_tsci_d2"),
                ]:
                    pv, nv = sub[cp].to_numpy(), sub[cn].to_numpy()
                    sf = lib.exact_sign_flip_pvalue(pv - nv)
                    lodo = lodo_threshold_metrics(pv, nv)
                    h3_roc_rows.append({
                        "design": "Full_vs_1scan_matchedspace", "preproc": prep_m, "metric": dist_m,
                        "statistic": st_lbl, "K": 16,
                        "mean_pos": round(float(np.mean(pv)), 4), "mean_neg": round(float(np.mean(nv)), 4),
                        "wins": int(sf["wins"]), "roc_auc": round(float(roc_auc_score(yb16, np.concatenate([pv, nv]))), 6),
                        "nominal_p05_pos_rate": round(float(np.mean(sub["full_tsci_p"] <= 0.05)), 4) if st_lbl in ("TSCI_z", "TSCI_delta") else np.nan,
                        "nominal_p05_ctrl_fpr": round(float(np.mean(sub["dedup_tsci_p"] <= 0.05)), 4) if st_lbl in ("TSCI_z", "TSCI_delta") else np.nan,
                        "lodo_sens": round(lodo["lodo_sens"], 4), "lodo_fpr": round(lodo["lodo_fpr"], 4),
                        "p_signflip": sf["p_signflip"], "p_wilcoxon": sf["p_wilcoxon"],
                    })
        for r_t in (2, 3):
            for prep_m in ("snv", "sg1"):
                sub = df_h3_matched[(df_h3_matched["r_target"] == r_t) & (df_h3_matched["preproc"] == prep_m)]
                K_s = len(sub)
                yb_s = np.concatenate([np.ones(K_s), np.zeros(K_s)])
                for st_lbl, cp, cn in [
                    ("TSCI_z", "rep_tsci_z", "indep_tsci_z"),
                    ("TSCI_delta", "rep_tsci_delta", "indep_tsci_delta"),
                    ("TSCI_d2", "rep_tsci_d2", "indep_tsci_d2"),
                    ("TSCI_med", "rep_tsci_med", "indep_tsci_med"),
                ]:
                    pv, nv = sub[cp].to_numpy(), sub[cn].to_numpy()
                    sf = lib.exact_sign_flip_pvalue(pv - nv)
                    lodo = lodo_threshold_metrics(pv, nv)
                    h3_roc_rows.append({
                        "design": f"SizeMatched_M_r{r_t}_vs_r1", "preproc": prep_m, "metric": "euclidean",
                        "statistic": st_lbl, "K": int(K_s),
                        "mean_pos": round(float(np.mean(pv)), 4), "mean_neg": round(float(np.mean(nv)), 4),
                        "wins": int(sf["wins"]), "roc_auc": round(float(roc_auc_score(yb_s, np.concatenate([pv, nv]))), 6),
                        "nominal_p05_pos_rate": round(float(sub["rep_fpr_p05"].mean()), 4) if st_lbl in ("TSCI_z", "TSCI_delta") else np.nan,
                        "nominal_p05_ctrl_fpr": round(float(sub["indep_fpr_p05"].mean()), 4) if st_lbl in ("TSCI_z", "TSCI_delta") else np.nan,
                        "lodo_sens": round(lodo["lodo_sens"], 4), "lodo_fpr": round(lodo["lodo_fpr"], 4),
                        "p_signflip": sf["p_signflip"], "p_wilcoxon": sf["p_wilcoxon"],
                    })
        for dup_lbl, col_p, col_n in [
            ("ExactDup_near_dup_frac05", "exact_dup_near_dup_05", "ctrl_near_dup_05"),
            ("Near1pct_near_dup_frac05", "near1pct_near_dup_05", "ctrl_near_dup_05"),
            ("ExactDup_TSCI_d2", "exact_dup_tsci_d2", "ctrl_tsci_d2"),
            ("Near1pct_TSCI_d2", "near1pct_tsci_d2", "ctrl_tsci_d2"),
        ]:
            pv, nv = df_h3_dup[col_p].to_numpy(), df_h3_dup[col_n].to_numpy()
            sf = lib.exact_sign_flip_pvalue(pv - nv)
            lodo = lodo_threshold_metrics(pv, nv)
            h3_roc_rows.append({
                "design": "Duplicate_StressTest_M_vs_M", "preproc": "snv", "metric": "euclidean",
                "statistic": dup_lbl, "K": 16,
                "mean_pos": round(float(np.mean(pv)), 4), "mean_neg": round(float(np.mean(nv)), 4),
                "wins": int(sf["wins"]), "roc_auc": round(float(roc_auc_score(yb16, np.concatenate([pv, nv]))), 6),
                "nominal_p05_pos_rate": np.nan, "nominal_p05_ctrl_fpr": np.nan,
                "lodo_sens": round(lodo["lodo_sens"], 4), "lodo_fpr": round(lodo["lodo_fpr"], 4),
                "p_signflip": sf["p_signflip"], "p_wilcoxon": sf["p_wilcoxon"],
            })
        df_h3_roc = pd.DataFrame(h3_roc_rows)
        df_h3_roc.to_csv(RES / "heldout_theorem2_roc_summary.csv", index=False)

    # 6. Assemble comprehensive confirmatory & revision summary JSON
    cat = pd.read_csv(DATA_PROC / "dataset_catalog.csv")
    spec_lut = cat.set_index("slug")["is_specimen_replicate"].to_dict()
    conf = {}
    for m in MODELS:
        sr = df_real[df_real["model"] == m]
        sg = df_ghost[df_ghost["model"] == m]
        conf[f"H1a_real_delta_{m}"] = lib.exact_sign_flip_pvalue(sr["delta_real_mean"])
        conf[f"H1a_real_delta_{m}"]["random_mean"] = float(sr["random_score_mean"].mean())
        conf[f"H1a_real_delta_{m}"]["group_mean"] = float(sr["group_score_mean"].mean())
        for tk in ("clf", "reg"):
            st = sr[sr["task"] == tk]
            conf[f"H1a_real_delta_{m}_{tk}"] = lib.exact_sign_flip_pvalue(st["delta_real_mean"])
            conf[f"H1a_real_delta_{m}_{tk}"]["random_mean"] = float(st["random_score_mean"].mean())
            conf[f"H1a_real_delta_{m}_{tk}"]["group_mean"] = float(st["group_score_mean"].mean())

        # Subgroup sensitivity: Specimen replicates only vs non-specimen; excluding low-homogeneity ANGERS/Dune
        sr_spec = sr[sr["slug"].map(spec_lut)]
        sr_non = sr[~sr["slug"].map(spec_lut)]
        sr_hom = sr[~sr["slug"].isin(["eco_angers", "eco_rosa_rugosa"])]
        conf[f"H1a_real_delta_{m}_specimen_only"] = lib.exact_sign_flip_pvalue(sr_spec["delta_real_mean"])
        conf[f"H1a_real_delta_{m}_plot_site_only"] = lib.exact_sign_flip_pvalue(sr_non["delta_real_mean"])
        conf[f"H1a_real_delta_{m}_high_homog_K14"] = lib.exact_sign_flip_pvalue(sr_hom["delta_real_mean"])

        conf[f"H1b_ghost_random_{m}"] = lib.exact_sign_flip_pvalue(sg["ghost_random_excess_mean"])
        conf[f"H1b_ghost_group_{m}"] = lib.exact_sign_flip_pvalue(sg["ghost_group_excess_mean"])
        conf[f"H1b_ghost_diff_{m}"] = lib.exact_sign_flip_pvalue(sg["ghost_diff_excess_mean"])
        conf[f"H1b_ghost_diff_{m}"]["random_excess_mean"] = float(sg["ghost_random_excess_mean"].mean())
        conf[f"H1b_ghost_diff_{m}"]["group_excess_mean"] = float(sg["ghost_group_excess_mean"].mean())
        conf[f"H1b_ghost_diff_{m}"]["random_excess_median"] = float(sg["ghost_random_excess_mean"].median())

        rho_auto, p_auto = spearmanr(sg["theo_ghost_r2_auto"], sg["ghost_random_excess_mean"])
        rho_snv, p_snv = spearmanr(sg["theo_ghost_r2_snv"], sg["ghost_random_excess_mean"])
        rho_icc, p_icc = spearmanr(sg["icc_auto"], sg["ghost_random_excess_mean"])
        sg_m = sg.merge(df_meta[["slug", "mean_r"]], on="slug")
        rho_r, p_r = spearmanr(sg_m["mean_r"], sg_m["ghost_random_excess_mean"])
        rho_real, p_real = spearmanr(sg["theo_ghost_r2_auto"], sr["delta_real_mean"])
        conf[f"H2_prop1_{m}"] = {
            "K": 16,
            "spearman_eq3_auto": float(rho_auto), "p_eq3_auto": float(p_auto),
            "spearman_eq3_snv": float(rho_snv), "p_eq3_snv": float(p_snv),
            "spearman_icc_alone": float(rho_icc), "p_icc_alone": float(p_icc),
            "spearman_mean_r_alone": float(rho_r), "p_mean_r_alone": float(p_r),
            "spearman_eq3_vs_real_delta": float(rho_real), "p_eq3_vs_real_delta": float(p_real),
            "n_below_eq3_plus_0p05": int(np.sum(sg["ghost_random_excess_mean"] <= sg["theo_ghost_r2_auto"] + 0.05)),
        }

    # H3 clean summary
    for _, row in df_h3_roc.iterrows():
        key = f"H3_{row['design']}_{row['preproc']}_{row['metric']}_{row['statistic']}"
        conf[key] = {k: (None if pd.isna(v) else (int(v) if isinstance(v, (np.integer, int)) else (float(v) if isinstance(v, (np.floating, float)) else str(v)))) for k, v in row.items()}

    # Size-matched r=2 & r=3 correlation with ICC_auto
    for r_t in (2, 3):
        sub_m = df_h3_matched[(df_h3_matched["r_target"] == r_t) & (df_h3_matched["preproc"] == "snv")]
        rh_d2, p_d2 = spearmanr(sub_m["icc_auto"], sub_m["diff_tsci_d2"])
        rh_z, p_z = spearmanr(sub_m["icc_auto"], sub_m["diff_tsci_z"])
        conf[f"H3_sizematched_r{r_t}_icc_corr"] = {
            "K": int(len(sub_m)),
            "spearman_icc_vs_d2_diff": float(rh_d2), "p_d2": float(p_d2),
            "spearman_icc_vs_z_diff": float(rh_z), "p_z": float(p_z),
        }

    # H4 pooled-primary & averaged-secondary across Ridge + PLS and kappa in {0, 5, 10, 20}
    # Plus direct paired Pooled-vs-Averaged r=3 contrast & correlation with ICC_auto!
    icc_lut = df_meta.set_index("slug")["icc_auto"].to_dict()
    for mod in ("Ridge", "PLS"):
        for kap in (0.0, 5.0, 10.0, 20.0):
            sub_h4 = df_h4_all[(df_h4_all["model"] == mod) & (df_h4_all["kappa"] == kap) & (df_h4_all["has_r3"])].copy()
            # Assert exact r=1 baseline identity between pooled and averaged!
            assert float(np.max(np.abs(sub_h4["pool_r1_mean"] - sub_h4["avg_r1_mean"]))) <= 1e-5, (
                f"r=1 pooled/averaged mean mismatch for {mod} kappa={kap}"
            )
            kp = f"H4_{mod}_kappa{int(kap)}_pool_r1_vs_r3"
            ka = f"H4_{mod}_kappa{int(kap)}_avg_r1_vs_r3"
            kd = f"H4_{mod}_kappa{int(kap)}_pool_minus_avg_r3"
            conf[kp] = lib.exact_sign_flip_pvalue(sub_h4["gain_r1_vs_r3_pool"])
            conf[kp]["r1_mean"] = float(sub_h4["pool_r1_mean"].mean())
            conf[kp]["r3_mean"] = float(sub_h4["pool_r3_mean"].mean())
            conf[kp]["mean_nu_frac_r3_to_r1"] = float((sub_h4["nu_r3"] / sub_h4["nu_r1"]).mean())
            conf[ka] = lib.exact_sign_flip_pvalue(sub_h4["gain_r1_vs_r3_avg"])
            conf[ka]["r1_mean"] = float(sub_h4["avg_r1_mean"].mean())
            conf[ka]["r3_mean"] = float(sub_h4["avg_r3_mean"].mean())
            conf[kd] = lib.exact_sign_flip_pvalue(sub_h4["diff_pool_minus_avg_r3"])
            rh_icc, p_icc_h4 = spearmanr(sub_h4["slug"].map(icc_lut), sub_h4["gain_r1_vs_r3_pool"])
            conf[f"H4_{mod}_kappa{int(kap)}_pool_gain_vs_icc"] = {
                "K": int(len(sub_h4)), "spearman_rho": float(rh_icc), "p_value": float(p_icc_h4)
            }
            if kap == 0.0:
                sub_r2 = df_h4_all[(df_h4_all["model"] == mod) & (df_h4_all["kappa"] == 0.0)]
                conf[f"H4_{mod}_kappa0_pool_r1_vs_r2"] = lib.exact_sign_flip_pvalue(sub_r2["gain_r1_vs_r2_pool"])
                for tk in ("clf", "reg"):
                    st = sub_h4[sub_h4["task"] == tk]
                    conf[f"H4_{mod}_kappa0_pool_r1_vs_r3_{tk}"] = lib.exact_sign_flip_pvalue(st["gain_r1_vs_r3_pool"])
                sp_only = sub_h4[sub_h4["is_specimen_replicate"]]
                conf[f"H4_{mod}_kappa0_pool_r1_vs_r3_specimen_only"] = lib.exact_sign_flip_pvalue(sp_only["gain_r1_vs_r3_pool"])

    # H5 clean isolated preprocessing leakage
    for key_out, col_in in [
        ("H5_preproc_unsup_pca", "delta_unsup_pca"),
        ("H5_preproc_global_tune", "delta_global_tune"),
        ("H5_preproc_sup_selectk_pure", "delta_sup_selectk_pure"),
        ("H5_preproc_sup_selectk_fixlv", "delta_sup_selectk_fixlv"),
        ("H5_preproc_sup_selectk_combined", "delta_sup_selectk"),
    ]:
        conf[key_out] = lib.exact_sign_flip_pvalue(df_h5_clean[col_in])

    (RES / "heldout_confirmatory_hypotheses.json").write_text(json.dumps(conf, indent=2) + "\n", encoding="utf-8", newline="\n")
    df_conf = pd.DataFrame([{"hypothesis_metric": k, **v} for k, v in conf.items()])
    df_conf.to_csv(RES / "heldout_confirmatory_hypotheses.csv", index=False)

    # 7. Rebuild complete Supplementary Data S1 Excel (strict native types + Raw_File_Checksums + all revision sheets!)
    wb = Workbook()
    ws0 = wb.active
    ws0.title = "README_Legend"
    readme_rows = [
        ["Supplementary Data S1: Intra-Group Spectral Validation Leakage Audit (05_spectral_leakage_bounds)"],
        ["Authors", "Ezekiel Ahn, Insuck Baek, Moon S. Kim, and Lyndel W. Meinhardt"],
        ["Protocol & Revision Transparency", "Local SHA-256 pilot split lock & pre-analysis protocol (not externally registered on OSF). Post-audit revisions fixed Sierra Leaves individual-scan block ingestion (363 unique leaf scans), Pea Forage leaf-clip metadata, matched-space/size-matched H3 re-audit, pooled Ridge+PLS & kappa={0,5,10,20} H4 experiment, and isolated nested H5 SelectKBest."],
        ["Sheet", "Contents"],
        ["Dataset_Catalog", "Metadata, grouping unit category, target description, canonical DOIs, licenses, and harmonized array SHA-256 across all 20 datasets."],
        ["Raw_File_Checksums", "File-level SHA-256 digests (disk and uncompressed for .gz) and canonical download URLs for every third-party raw archive."],
        ["Excluded_Candidates", "26 scouted candidate datasets excluded prior to analysis with explicit exclusion criteria."],
        ["Unit_Tests", "Verification metrics for UT1-UT4 (Proposition 1 Sherman-Morrison exactness, synthetic Gaussian TSCI null FPR, fold-invariance & QR/SVD equivalence, exact sign-flip)."],
        ["Pilot_Calibration", "Calibration diagnostics on the 4 pilot datasets conducted prior to protocol freeze."],
        ["Heldout_ICC_Summary", "Unlabeled spectral ICC (SNV, autoscaled, SG1), effective dimensionality, sibling leakage probability, and Proposition 1 orthogonal-block ridge benchmarks across K=16 held-out datasets."],
        ["Prop1_Real_vs_Group_CV", "Real-target 5-fold Random vs. Group-blocked CV across PLS, Ridge, RBF-SVM, and Random Forest (5 repeats each)."],
        ["Prop1_Ghost_Accuracy", "Group-permuted null-label Ghost excess scores under Random vs. Group-blocked CV across all 4 model families."],
        ["Prop1_Baseline_Compare", "Spearman rank correlations comparing Equation (3) against simpler baselines (ICC alone, mean_r alone, q_bar alone) for both Ghost excess and real-target leakage."],
        ["Pine_Tissue_Stratified", "Within-tissue (Needle vs. Stem) stratified spectral ICC and Ghost diagnostics for Pine FT-IR."],
        ["H3_MatchedSpace_Full", "Matched-space PC-permutation TSCI audit across 4 preprocessings x 2 metrics comparing full matrices against 1-scan controls."],
        ["H3_SizeMatched_MultiR", "Size-matched (M vs M, 10 repeats) r=2 and r=3 blind TSCI audit showing realistic discrimination without sample-size confounding."],
        ["H3_Duplicate_Stress", "Controlled exact-duplicate and 1%-jitter near-duplicate detection stress test on 16 independent 1-scan controls."],
        ["H3_Blind_Audit_Summary", "Complete ROC-AUC, nominal P<=0.05 control FPR, out-of-sample LODO sensitivity/FPR, and sign-flip P-values including row-count baseline."],
        ["H4_Budget_Kappa_Models", "Fixed-cost specimen-vs-scan evaluation (pooled primary + averaged secondary) for Ridge and PLS across kappa in {0, 5, 10, 20}."],
        ["H5_Clean_Preproc_Decomp", "Isolated preprocessing leakage inside GroupCV: pure unsupervised PCA, pure outer-CV LV tuning, pure nested SelectKBest(25), fixed-LV SelectKBest(25), and combined."],
        ["Confirmatory_Summary", "Dataset-level exact two-sided sign-flip and Wilcoxon summary table across all primary and sensitivity analyses."],
    ]
    for r in readme_rows:
        ws0.append(r)
    ws0["A1"].font = Font(name="Calibri", size=12, bold=True)

    raw_ck = json.loads((DATA_RAW / "expected_sha256.json").read_text(encoding="utf-8"))
    df_raw_ck = pd.DataFrame([{"filename": k, **v} for k, v in raw_ck.items()])
    df_excl = pd.read_csv(ROOT / "data" / "EXCLUDED_DATASETS_LOG.csv")
    df_pilot = pd.read_csv(RES / "pilot_calibration_results.csv")
    ut_j = json.loads((RES / "unit_tests_report.json").read_text(encoding="utf-8"))
    df_ut = pd.DataFrame([{"test": k, "status": v["status"], "details_json": json.dumps(v)} for k, v in ut_j.items()])

    for sname, df_s in [
        ("Dataset_Catalog", cat),
        ("Raw_File_Checksums", df_raw_ck),
        ("Excluded_Candidates", df_excl),
        ("Unit_Tests", df_ut),
        ("Pilot_Calibration", df_pilot),
        ("Heldout_ICC_Summary", df_meta),
        ("Prop1_Real_vs_Group_CV", df_real),
        ("Prop1_Ghost_Accuracy", df_ghost),
        ("Prop1_Baseline_Compare", df_base_comp),
        ("Pine_Tissue_Stratified", df_pine_strat),
        ("H3_MatchedSpace_Full", df_h3_full),
        ("H3_SizeMatched_MultiR", df_h3_matched),
        ("H3_Duplicate_Stress", df_h3_dup),
        ("H3_Blind_Audit_Summary", df_h3_roc),
        ("H4_Budget_Kappa_Models", df_h4_all),
        ("H5_Clean_Preproc_Decomp", df_h5_clean),
        ("Confirmatory_Summary", df_conf),
    ]:
        ev5._write_df_sheet(wb, sname, df_s)

    wb.properties.creator = "Ezekiel Ahn"
    wb.properties.lastModifiedBy = "Ezekiel Ahn"
    wb.properties.title = "Supplementary Data S1: Intra-Group Spectral Validation Leakage Audit"
    wb.save(RES / "Supplementary_Data_S1_Spectral_Leakage_Audit.xlsx")

    # Print full diagnostic summary
    print(f"\n=== ALL CLEAN REVISION RE-ANALYSES COMPLETE IN {time.time() - t0:.1f}s ===", flush=True)
    print("\n--- 1. FIXED SIERRA LEAVES (363 real individual leaf spectra) ---", flush=True)
    sm = df_meta[df_meta["slug"] == "eco_sierra_fresh"].iloc[0]
    sr_p = df_real[(df_real["slug"] == "eco_sierra_fresh") & (df_real["model"] == "PLS")].iloc[0]
    sg_rf = df_ghost[(df_ghost["slug"] == "eco_sierra_fresh") & (df_ghost["model"] == "RF")].iloc[0]
    print(f"  Sierra: ICC_snv={sm['icc_snv']:.3f}, ICC_auto={sm['icc_auto']:.3f} | Real PLS: Rand={sr_p['random_score_mean']:.3f} vs Grp={sr_p['group_score_mean']:.3f} (d={sr_p['delta_real_mean']:+.3f}) | Ghost RF: Rand={sg_rf['ghost_random_excess_mean']:+.3f} vs Grp={sg_rf['ghost_group_excess_mean']:+.3f}", flush=True)

    print("\n--- 2. PROPOSITION 1 (K=16, ALL TRUE REPLICATE ARCHIVES) ---", flush=True)
    for m in MODELS:
        h1a = conf[f"H1a_real_delta_{m}"]
        h1br = conf[f"H1b_ghost_random_{m}"]
        h1bd = conf[f"H1b_ghost_diff_{m}"]
        h2 = conf[f"H2_prop1_{m}"]
        print(
            f"  {m:5s} | Real d={h1a['mean']:+.3f} ({h1a['wins']}/16, P={h1a['p_signflip']:.2e}) | "
            f"Ghost Rand={h1br['mean']:+.3f} ({h1br['wins']}/16, P={h1br['p_signflip']:.4f}) vs Grp={h1bd['group_excess_mean']:+.3f} (diff {h1bd['wins']}/16) | "
            f"rho Eq3={h2['spearman_eq3_auto']:.3f} vs ICC={h2['spearman_icc_alone']:.3f} vs r={h2['spearman_mean_r_alone']:.3f} | real rho={h2['spearman_eq3_vs_real_delta']:.3f}",
            flush=True,
        )

    print("\n--- 3. CLEAN H3 BLIND AUDIT (MATCHED-SPACE, SIZE-MATCHED, LODO, DUP STRESS) ---", flush=True)
    for _, row in df_h3_roc[df_h3_roc["design"].isin(["Full_vs_1scan_unmatched", "SizeMatched_M_r2_vs_r1", "SizeMatched_M_r3_vs_r1", "Duplicate_StressTest_M_vs_M"]) | ((df_h3_roc["design"] == "Full_vs_1scan_matchedspace") & (df_h3_roc["preproc"] == "snv") & (df_h3_roc["metric"] == "euclidean"))].iterrows():
        print(f"  {row['design']:27s} | {row['preproc']:4s} | {row['statistic']:24s} | AUC={row['roc_auc']:.3f} | wins={int(row['wins']):2d}/{int(row['K']):2d} | LODO sens/FPR={row['lodo_sens']:.2f}/{row['lodo_fpr']:.2f} | ctrl_FPR@05={row['nominal_p05_ctrl_fpr']}", flush=True)

    print("\n--- 4. CLEAN H4 BUDGET (COMMON r=1 BASELINE, DIRECT POOLED-VS-AVG r=3, ICC CORR) ---", flush=True)
    for mod in ("Ridge", "PLS"):
        for kap in (0, 5, 10, 20):
            hp = conf[f"H4_{mod}_kappa{kap}_pool_r1_vs_r3"]
            ha = conf[f"H4_{mod}_kappa{kap}_avg_r1_vs_r3"]
            hd = conf[f"H4_{mod}_kappa{kap}_pool_minus_avg_r3"]
            hi = conf[f"H4_{mod}_kappa{kap}_pool_gain_vs_icc"]
            print(
                f"  {mod:5s} k={kap:2d} (nu_frac={hp['mean_nu_frac_r3_to_r1']:.2f}) | "
                f"POOL r1-r3={hp['mean']:+.4f} ({hp['wins']:2d}/{hp['K']}, P={hp['p_signflip']:.4f}) | "
                f"AVG r1-r3={ha['mean']:+.4f} ({ha['wins']:2d}/{ha['K']}, P={ha['p_signflip']:.4f}) | "
                f"POOL-AVG(r3)={hd['mean']:+.4f} ({hd['wins']:2d}/{hd['K']}, P={hd['p_signflip']:.4f}) | "
                f"rho(gain,ICC)={hi['spearman_rho']:+.3f} (P={hi['p_value']:.3f})",
                flush=True,
            )

    print("\n--- 5. CLEAN ISOLATED H5 PREPROCESSING DECOMPOSITION (K=16) ---", flush=True)
    for k_h5 in ("H5_preproc_unsup_pca", "H5_preproc_global_tune", "H5_preproc_sup_selectk_pure", "H5_preproc_sup_selectk_fixlv", "H5_preproc_sup_selectk_combined"):
        v = conf[k_h5]
        print(f"  {k_h5:34s} | mean={v['mean']:+.4f} | med={v['median']:+.4f} | wins={v['wins']:2d}/16 | P={v['p_signflip']:.4f}", flush=True)

    print("\n--- 6. PINE TISSUE-STRATIFIED ---", flush=True)
    for r in pine_strat:
        print(f"  {r}", flush=True)


if __name__ == "__main__":
    main()
