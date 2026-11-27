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

import itertools
import warnings
import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.distance import pdist, squareform
from scipy.stats import binom, wilcoxon
from sklearn.base import BaseEstimator, ClassifierMixin, TransformerMixin
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score, mean_squared_error, r2_score
from sklearn.model_selection import KFold, StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR
from sklearn.utils.extmath import randomized_svd

warnings.filterwarnings("ignore", category=UserWarning)


# ---------------------------------------------------------------------------
# Row-wise spectral preprocessing (stateless -> zero cross-sample leakage)
# ---------------------------------------------------------------------------
def apply_snv(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    mu = np.mean(X, axis=1, keepdims=True)
    sd = np.std(X, axis=1, keepdims=True)
    sd = np.where(sd < 1e-12, 1.0, sd)
    return (X - mu) / sd


def apply_savgol(X: np.ndarray, deriv: int = 1, window: int = 11, polyorder: int = 2) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    p = X.shape[1]
    w = min(window, p if p % 2 == 1 else p - 1)
    w = max(w, polyorder + 2 if (polyorder + 2) % 2 == 1 else polyorder + 3)
    if w > p:
        return X.copy()
    return savgol_filter(X, window_length=w, polyorder=polyorder, deriv=deriv, axis=1)


def preprocess_matrix(X: np.ndarray, mode: str = "snv", sg_window: int = 11, sg_poly: int = 2) -> np.ndarray:
    if mode == "raw":
        return np.asarray(X, dtype=np.float64)
    if mode == "snv":
        return apply_snv(X)
    if mode == "sg1":
        return apply_savgol(apply_snv(X), deriv=1, window=sg_window, polyorder=sg_poly)
    if mode == "sg2":
        return apply_savgol(apply_snv(X), deriv=2, window=sg_window, polyorder=sg_poly)
    raise ValueError(f"Unknown preprocessing mode: {mode}")


class OrthogonalRowSpaceProjector(BaseEstimator, TransformerMixin):
    """Exact lossless orthonormal row-space compression fitted strictly on X_train."""

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=np.float64)
        n, p = X.shape
        if p > n:
            Q, _ = np.linalg.qr(X.T, mode="reduced")
            self.Q_ = Q
        else:
            self.Q_ = None
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=np.float64)
        return X if self.Q_ is None else X @ self.Q_


class PLSDAClassifier(BaseEstimator, ClassifierMixin):
    """Multi-class PLS-DA using one-hot indicator coding and PLSRegression."""

    def __init__(self, n_components: int = 5):
        self.n_components = n_components

    def fit(self, X, y):
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        n_c = len(self.classes_)
        n_comp = max(1, min(self.n_components, X.shape[0] - 1, X.shape[1]))
        if n_c == 1:
            self.pls_ = None
            return self
        Y = np.zeros((len(y), n_c), dtype=np.float64)
        for idx, c in enumerate(self.classes_):
            Y[y == c, idx] = 1.0
        self.pls_ = PLSRegression(n_components=n_comp, scale=False)
        self.pls_.fit(X, Y)
        return self

    def predict(self, X):
        if self.pls_ is None:
            return np.full(X.shape[0], self.classes_[0])
        scores = self.pls_.predict(np.asarray(X, dtype=np.float64))
        if scores.ndim == 1:
            scores = scores[:, None]
        return self.classes_[np.argmax(scores, axis=1)]


# ---------------------------------------------------------------------------
# Fast exact linear algebra solvers (verified to < 1e-12 in UT3)
# ---------------------------------------------------------------------------
def _encode_target_matrix(y: np.ndarray, task: str):
    if task == "reg":
        return np.asarray(y, dtype=np.float64)[:, None], None
    classes = np.unique(y)
    Y = np.zeros((len(y), len(classes)), dtype=np.float64)
    for i, c in enumerate(classes):
        Y[y == c, i] = 1.0
    return Y, classes


def _svd_ridge_predict_grid(U, s, Vt, xm, Y_tr, X_te, alphas, task: str, classes):
    """Solve exact Ridge for ALL alphas simultaneously from one precomputed SVD of X_tr - xm."""
    ym = np.mean(Y_tr, axis=0, keepdims=True)
    Yc = Y_tr - ym
    UtY = U.T @ Yc
    Xte_c = X_te - xm
    XteV = Xte_c @ Vt.T  # m x r
    preds = {}
    for a in alphas:
        coef = (s / (s * s + a))[:, None] * UtY  # r x C
        raw = ym + XteV @ coef
        if task == "reg":
            preds[a] = raw.ravel()
        else:
            preds[a] = classes[np.argmax(raw, axis=1)]
    return preds


def _nested_pls_predict_grid(X_tr, Y_tr, X_te, cand_c, task: str, classes):
    """Fit PLSRegression ONCE at max(cand_c) and recover exact k-component predictions for all k in cand_c."""
    max_k = min(max(cand_c), X_tr.shape[0] - 1, X_tr.shape[1])
    if task == "clf" and len(classes) == 1:
        return {k: np.full(X_te.shape[0], classes[0]) for k in cand_c}
    pls = PLSRegression(n_components=max_k, scale=False)
    pls.fit(X_tr, Y_tr)
    xm = np.mean(X_tr, axis=0, keepdims=True)
    ym = np.mean(Y_tr, axis=0, keepdims=True)
    W = pls.x_weights_
    P = pls.x_loadings_
    Q = pls.y_loadings_
    Xte_c = X_te - xm
    preds = {}
    for k in cand_c:
        ke = min(k, max_k)
        R_k = W[:, :ke] @ np.linalg.pinv(P[:, :ke].T @ W[:, :ke])
        raw = ym + (Xte_c @ R_k) @ Q[:, :ke].T
        if task == "reg":
            preds[k] = raw.ravel()
        else:
            preds[k] = classes[np.argmax(raw, axis=1)]
    return preds


# ---------------------------------------------------------------------------
# Theorem 1: Spectral ICC, effective dimensionality, and Ghost Accuracy / R^2
# ---------------------------------------------------------------------------
def compute_spectral_icc(X: np.ndarray, groups: np.ndarray, preproc: str = "snv") -> dict:
    Z = preprocess_matrix(X, mode=preproc)
    grand_mean = np.mean(Z, axis=0)
    Zc = Z - grand_mean
    uniq_g, inv = np.unique(groups, return_inverse=True)
    N = Z.shape[0]
    G = len(uniq_g)
    counts = np.bincount(inv).astype(np.float64)

    ssb, ssw = 0.0, 0.0
    for gi in range(G):
        sub = Zc[inv == gi]
        gm = np.mean(sub, axis=0)
        ssb += counts[gi] * float(np.sum(gm * gm))
        diff = sub - gm
        ssw += float(np.sum(diff * diff))

    msb = ssb / max(G - 1, 1)
    msw = ssw / max(N - G, 1)
    r0 = (N - float(np.sum(counts * counts)) / N) / max(G - 1, 1)
    tau_b2 = max(0.0, (msb - msw) / max(r0, 1e-12))
    sigma_w2 = max(msw, 0.0)
    icc = tau_b2 / (tau_b2 + sigma_w2) if (tau_b2 + sigma_w2) > 0 else 0.0

    # Effective spectral dimensionality via Gram matrix eigenvalues (exact & fast even when p=2151)
    k_rank = min(N - 1, Zc.shape[1])
    if Zc.shape[0] <= Zc.shape[1]:
        eig = np.maximum(0.0, np.linalg.eigvalsh(Zc @ Zc.T) / max(N - 1, 1))
    else:
        eig = np.maximum(0.0, np.linalg.eigvalsh(Zc.T @ Zc) / max(N - 1, 1))
    s1, s2 = float(np.sum(eig)), float(np.sum(eig ** 2))
    d_eff = (s1 * s1 / s2) if s2 > 0 else 1.0

    col_sd = np.std(Zc, axis=0)
    col_sd = np.where(col_sd < 1e-12, 1.0, col_sd)
    Za = Zc / col_sd
    ssb_a, ssw_a = 0.0, 0.0
    for gi in range(G):
        sub = Za[inv == gi]
        gm = np.mean(sub, axis=0)
        ssb_a += counts[gi] * float(np.sum(gm * gm))
        diff = sub - gm
        ssw_a += float(np.sum(diff * diff))
    msb_a = ssb_a / max(G - 1, 1)
    msw_a = ssw_a / max(N - G, 1)
    tau_a = max(0.0, (msb_a - msw_a) / max(r0, 1e-12))
    icc_auto = tau_a / (tau_a + max(msw_a, 0.0)) if (tau_a + msw_a) > 0 else 0.0

    if Za.shape[0] <= Za.shape[1]:
        eig_a = np.maximum(0.0, np.linalg.eigvalsh(Za @ Za.T) / max(N - 1, 1))
    else:
        eig_a = np.maximum(0.0, np.linalg.eigvalsh(Za.T @ Za) / max(N - 1, 1))
    sa1, sa2 = float(np.sum(eig_a)), float(np.sum(eig_a ** 2))
    d_eff_auto = (sa1 * sa1 / sa2) if sa2 > 0 else 1.0

    return {
        "icc_spec": float(icc),
        "icc_auto": float(icc_auto),
        "tau_b2": float(tau_b2),
        "sigma_w2": float(sigma_w2),
        "r0": float(r0),
        "mean_r": float(np.mean(counts)),
        "median_r": float(np.median(counts)),
        "d_eff": float(d_eff),
        "d_eff_auto": float(d_eff_auto),
        "group_sizes": counts.astype(int),
    }


def theoretical_sibling_leakage_prob(group_sizes: np.ndarray, n_folds: int = 5) -> float:
    gs = np.asarray(group_sizes, dtype=np.int64)
    N = int(np.sum(gs))
    p_test = 1.0 / n_folds
    q_g = 1.0 - (p_test ** np.maximum(gs - 1, 0))
    return float(np.sum(gs * q_g) / N)


def theoretical_ghost_r2_ridge(
    icc: float, group_sizes: np.ndarray, n_folds: int = 5, ridge_lambda: float = 0.0
) -> float:
    rho = float(np.clip(icc, 0.0, 1.0))
    gs = np.asarray(group_sizes, dtype=np.int64)
    N = int(np.sum(gs))
    p_train = 1.0 - 1.0 / n_folds
    total = 0.0
    for r in gs:
        if r <= 1 or rho <= 0.0:
            continue
        m_vals = np.arange(0, r, dtype=np.float64)
        pmf = binom.pmf(m_vals, r - 1, p_train)
        denom = 1.0 + (m_vals - 1.0) * rho + ridge_lambda
        alpha = np.where(m_vals > 0, (m_vals * rho) / np.maximum(denom, 1e-12), 0.0)
        total += r * float(np.sum(pmf * alpha * (2.0 - alpha)))
    return float(total / N)


def theoretical_ghost_acc_ceiling(group_sizes: np.ndarray, n_classes: int, n_folds: int = 5) -> float:
    q_bar = theoretical_sibling_leakage_prob(group_sizes, n_folds=n_folds)
    return float((1.0 / n_classes) + (1.0 - 1.0 / n_classes) * q_bar)


# ---------------------------------------------------------------------------
# CV Splitters & Fold-Internal Model Evaluation (with exact SVD/Nested-PLS!)
# ---------------------------------------------------------------------------
def make_splits(X, groups, y, task: str, mode: str, n_folds: int, seed: int):
    if mode == "random":
        if task == "clf":
            min_cls = int(np.min(np.bincount(y)))
            if min_cls >= n_folds:
                sp = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
                return list(sp.split(X, y))
        sp = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
        return list(sp.split(X))
    elif mode == "group":
        uniq_g = np.unique(groups)
        k_eff = min(n_folds, len(uniq_g))
        if task == "clf":
            try:
                sp = StratifiedGroupKFold(n_splits=k_eff, shuffle=True, random_state=seed)
                splits = list(sp.split(X, y, groups))
                ok = all(
                    len(tr) > 0 and len(te) > 0 and len(set(groups[tr]) & set(groups[te])) == 0
                    for tr, te in splits
                )
                if ok:
                    return splits
            except Exception:
                pass
        rng = np.random.default_rng(seed)
        perm_g = rng.permutation(uniq_g)
        g_rank = {g: i for i, g in enumerate(perm_g)}
        g_int = np.array([g_rank[g] for g in groups], dtype=np.int64)
        fold_id = (np.arange(len(uniq_g)) % k_eff)[g_int]
        splits = []
        for f in range(k_eff):
            te = np.where(fold_id == f)[0]
            tr = np.where(fold_id != f)[0]
            assert len(set(groups[tr]) & set(groups[te])) == 0
            splits.append((tr, te))
        return splits
    raise ValueError(f"Unknown CV mode: {mode}")


def _score_pred(y_true, y_pred, task: str, n_classes: int = 2) -> dict:
    if task == "clf":
        acc = float(accuracy_score(y_true, y_pred))
        bacc = float(balanced_accuracy_score(y_true, y_pred))
        chance = 1.0 / max(n_classes, 2)
        norm_excess = (bacc - chance) / max(1.0 - chance, 1e-12)
        return {"primary": bacc, "accuracy": acc, "balanced_accuracy": bacc, "norm_excess": float(norm_excess), "rmse": np.nan}
    else:
        r2 = float(r2_score(y_true, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        return {"primary": r2, "accuracy": np.nan, "balanced_accuracy": np.nan, "norm_excess": r2, "rmse": rmse}


def fit_predict_fold_internal(
    X_tr, y_tr, g_tr, X_te, task: str, model_name: str, split_mode: str, seed: int, pls_max: int = 15, pre_snv: bool = False
):
    """
    Strictly fold-internal SNV -> StandardScaler -> exact QR/SVD/Nested-PLS -> tuned model.
    """
    X_tr_snv = np.asarray(X_tr, dtype=np.float64) if pre_snv else apply_snv(X_tr)
    X_te_snv = np.asarray(X_te, dtype=np.float64) if pre_snv else apply_snv(X_te)

    inner_k = min(3, len(np.unique(g_tr))) if split_mode == "group" else 3
    inner_splits = (
        make_splits(X_tr_snv, g_tr, y_tr, task, split_mode, n_folds=inner_k, seed=seed + 1009)
        if inner_k >= 2
        else []
    )

    if model_name == "PLS":
        max_c = min(pls_max, X_tr_snv.shape[0] - 2, X_tr_snv.shape[1])
        cand_c = [c for c in (2, 4, 6, 8, 10, 12, 15) if c <= max_c]
        if not cand_c:
            cand_c = [max(1, max_c)]
        best_c = cand_c[0]
        if len(cand_c) > 1 and inner_splits:
            sc_accum = {c: [] for c in cand_c}
            for itr, ite in inner_splits:
                if task == "clf" and len(np.unique(y_tr[itr])) < 2:
                    continue
                sc_i = StandardScaler()
                Xitr = sc_i.fit_transform(X_tr_snv[itr])
                Xite = sc_i.transform(X_tr_snv[ite])
                qr_i = OrthogonalRowSpaceProjector().fit(Xitr)
                Yitr, cl_i = _encode_target_matrix(y_tr[itr], task)
                preds_k = _nested_pls_predict_grid(qr_i.transform(Xitr), Yitr, qr_i.transform(Xite), cand_c, task, cl_i)
                for nc, pr in preds_k.items():
                    sc_accum[nc].append(balanced_accuracy_score(y_tr[ite], pr) if task == "clf" else r2_score(y_tr[ite], pr))
            best_sc = -np.inf
            for nc in cand_c:
                m_sc = float(np.mean(sc_accum[nc])) if sc_accum[nc] else -np.inf
                if m_sc > best_sc:
                    best_sc, best_c = m_sc, nc
        pipe = Pipeline([
            ("sc", StandardScaler()),
            ("qr", OrthogonalRowSpaceProjector()),
            ("est", PLSDAClassifier(n_components=best_c) if task == "clf" else PLSRegression(n_components=best_c, scale=False)),
        ])
        pipe.fit(X_tr_snv, y_tr)
        return pipe.predict(X_te_snv).ravel(), pipe, best_c

    elif model_name == "Ridge":
        cand_a = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
        best_a = 10.0
        if inner_splits:
            sc_accum = {a: [] for a in cand_a}
            for itr, ite in inner_splits:
                if task == "clf" and len(np.unique(y_tr[itr])) < 2:
                    continue
                sc_i = StandardScaler()
                Xitr = sc_i.fit_transform(X_tr_snv[itr])
                Xite = sc_i.transform(X_tr_snv[ite])
                xm = np.mean(Xitr, axis=0, keepdims=True)
                U, s, Vt = np.linalg.svd(Xitr - xm, full_matrices=False)
                Yitr, cl_i = _encode_target_matrix(y_tr[itr], task)
                preds_a = _svd_ridge_predict_grid(U, s, Vt, xm, Yitr, Xite, cand_a, task, cl_i)
                for a, pr in preds_a.items():
                    sc_accum[a].append(balanced_accuracy_score(y_tr[ite], pr) if task == "clf" else r2_score(y_tr[ite], pr))
            best_sc = -np.inf
            for a in cand_a:
                m_sc = float(np.mean(sc_accum[a])) if sc_accum[a] else -np.inf
                if m_sc > best_sc:
                    best_sc, best_a = m_sc, a
        pipe = Pipeline([
            ("sc", StandardScaler()),
            ("qr", OrthogonalRowSpaceProjector()),
            ("est", RidgeClassifier(alpha=best_a) if task == "clf" else Ridge(alpha=best_a)),
        ])
        pipe.fit(X_tr_snv, y_tr)
        return pipe.predict(X_te_snv).ravel(), pipe, best_a

    elif model_name == "SVM":
        n_pca = min(50, X_tr_snv.shape[0] - 2, X_tr_snv.shape[1])
        cand_c = [0.5, 5.0, 50.0]
        best_c = 5.0
        if inner_splits:
            in_proj = []
            for itr, ite in inner_splits:
                if task == "clf" and len(np.unique(y_tr[itr])) < 2:
                    continue
                np_in = min(n_pca, len(itr) - 1, X_tr_snv.shape[1])
                prep = Pipeline([
                    ("sc", StandardScaler()),
                    ("pca", PCA(n_components=np_in, svd_solver="randomized", random_state=seed)),
                ])
                in_proj.append((prep.fit_transform(X_tr_snv[itr]), y_tr[itr], prep.transform(X_tr_snv[ite]), y_tr[ite]))
            best_sc = -np.inf
            for cval in cand_c:
                scs = []
                for Xitr_p, yitr, Xite_p, yite in in_proj:
                    est = SVC(C=cval, kernel="rbf", gamma="scale") if task == "clf" else SVR(C=cval, kernel="rbf", gamma="scale")
                    est.fit(Xitr_p, yitr)
                    pr = est.predict(Xite_p).ravel()
                    scs.append(balanced_accuracy_score(yite, pr) if task == "clf" else r2_score(yite, pr))
                m_sc = float(np.mean(scs)) if scs else -np.inf
                if m_sc > best_sc:
                    best_sc, best_c = m_sc, cval
        pipe = Pipeline([
            ("sc", StandardScaler()),
            ("pca", PCA(n_components=n_pca, svd_solver="randomized", random_state=seed)),
            ("est", SVC(C=best_c, kernel="rbf", gamma="scale") if task == "clf" else SVR(C=best_c, kernel="rbf", gamma="scale")),
        ])
        pipe.fit(X_tr_snv, y_tr)
        return pipe.predict(X_te_snv).ravel(), pipe, best_c

    elif model_name == "RF":
        pipe = Pipeline([
            ("est", RandomForestClassifier(n_estimators=60, max_depth=12, max_features="sqrt", random_state=seed, n_jobs=1)
             if task == "clf"
             else RandomForestRegressor(n_estimators=60, max_depth=12, max_features="sqrt", random_state=seed, n_jobs=1)),
        ])
        pipe.fit(X_tr_snv, y_tr)
        return pipe.predict(X_te_snv).ravel(), pipe, 60

    raise ValueError(f"Unknown model_name: {model_name}")


def run_cv_once(X, groups, y, task: str, model_name: str, split_mode: str, n_folds: int, seed: int, n_classes: int, pls_max: int = 15):
    splits = make_splits(X, groups, y, task, split_mode, n_folds=n_folds, seed=seed)
    X_snv = apply_snv(X)
    y_pred_all = np.empty_like(y, dtype=np.float64 if task == "reg" else y.dtype)
    for fi, (tr, te) in enumerate(splits):
        if split_mode == "group":
            assert len(set(groups[tr]) & set(groups[te])) == 0, "Group leakage inside GroupCV!"
        pr, _, _ = fit_predict_fold_internal(
            X_snv[tr], y[tr], groups[tr], X_snv[te], task=task, model_name=model_name, split_mode=split_mode, seed=seed + fi * 17, pls_max=pls_max, pre_snv=True
        )
        y_pred_all[te] = pr
    return _score_pred(y, y_pred_all, task, n_classes=n_classes)


def run_ghost_cv_batch(X, groups, null_ys, task: str, split_mode: str, n_folds: int, seed: int, n_classes: int, pls_max: int = 15):
    """
    Fast, 100% fold-internal batch Ghost evaluation across all M null group-label permutations!
    Precomputes fold-internal StandardScaler + QR / SVD / PCA(50) ONCE per fold (since X does not
    depend on y_null!), accelerating 20-permutation Ghost CV by ~20x with zero approximation.
    Returns dict[model] -> list of score dicts across len(null_ys) permutations.
    """
    X_snv = apply_snv(X)
    # Build one fixed split independent of y_null (KFold for random, GroupKFold for group)
    # Using y_dummy=0 ensures split depends strictly on groups/indices, completely independent of y_null
    splits = make_splits(X_snv, groups, np.zeros(len(groups), dtype=int), "reg", split_mode, n_folds=n_folds, seed=seed)

    # Precompute fold-internal unsupervised transforms ONCE per outer fold (strictly on X_tr!)
    cand_c = [c for c in (2, 4, 6, 8, 10, 12, 15) if c <= min(pls_max, X_snv.shape[0] - 5, X_snv.shape[1])]
    if not cand_c:
        cand_c = [2]
    cand_a = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
    cand_svm = [0.5, 5.0, 50.0]

    fold_cache = []
    for fi, (tr, te) in enumerate(splits):
        if split_mode == "group":
            assert len(set(groups[tr]) & set(groups[te])) == 0
        sc = StandardScaler()
        Xtr_s = sc.fit_transform(X_snv[tr])
        Xte_s = sc.transform(X_snv[te])
        qr = OrthogonalRowSpaceProjector().fit(Xtr_s)
        Xtr_q, Xte_q = qr.transform(Xtr_s), qr.transform(Xte_s)
        xm = np.mean(Xtr_q, axis=0, keepdims=True)
        U, s, Vt = np.linalg.svd(Xtr_q - xm, full_matrices=False)
        n_pca = min(50, Xtr_s.shape[0] - 2, Xtr_s.shape[1])
        pca = PCA(n_components=n_pca, svd_solver="randomized", random_state=seed + fi * 17)
        Xtr_p = pca.fit_transform(Xtr_s)
        Xte_p = pca.transform(Xte_s)

        # Inner 3-fold splits on tr (also independent of y_null!)
        ik = min(3, len(np.unique(groups[tr]))) if split_mode == "group" else 3
        isp = make_splits(Xtr_s, groups[tr], np.zeros(len(tr), dtype=int), "reg", split_mode, ik, seed + fi * 17 + 1009) if ik >= 2 else []
        in_cache = []
        for itr, ite in isp:
            sci = StandardScaler()
            Xitr = sci.fit_transform(X_snv[tr][itr])
            Xite = sci.transform(X_snv[tr][ite])
            qri = OrthogonalRowSpaceProjector().fit(Xitr)
            Xitr_q, Xite_q = qri.transform(Xitr), qri.transform(Xite)
            xmi = np.mean(Xitr_q, axis=0, keepdims=True)
            Ui, si, Vti = np.linalg.svd(Xitr_q - xmi, full_matrices=False)
            np_i = min(n_pca, len(itr) - 1, Xitr.shape[1])
            pcai = PCA(n_components=np_i, svd_solver="randomized", random_state=seed + fi * 17)
            in_cache.append((itr, ite, Xitr_q, Xite_q, xmi, Ui, si, Vti, pcai.fit_transform(Xitr), pcai.transform(Xite)))

        fold_cache.append({
            "tr": tr, "te": te, "fi": fi,
            "Xtr_q": Xtr_q, "Xte_q": Xte_q, "xm": xm, "U": U, "s": s, "Vt": Vt,
            "Xtr_p": Xtr_p, "Xte_p": Xte_p, "in_cache": in_cache,
        })

    out = {m: [] for m in ("PLS", "Ridge", "SVM", "RF")}
    n_rf = len(null_ys) if (X.shape[0] <= 1200 and X.shape[1] <= 1500) else min(10, len(null_ys))

    for pi, yn in enumerate(null_ys):
        yp_pls = np.empty_like(yn, dtype=np.float64 if task == "reg" else yn.dtype)
        yp_rdg = np.empty_like(yn, dtype=np.float64 if task == "reg" else yn.dtype)
        yp_svm = np.empty_like(yn, dtype=np.float64 if task == "reg" else yn.dtype)
        yp_rf = np.empty_like(yn, dtype=np.float64 if task == "reg" else yn.dtype)

        for fc in fold_cache:
            tr, te, fi = fc["tr"], fc["te"], fc["fi"]
            ytr = yn[tr]
            Ytr, cl_tr = _encode_target_matrix(ytr, task)

            # 1. PLS (exact nested inner-CV)
            best_c = cand_c[0]
            if len(cand_c) > 1 and fc["in_cache"]:
                acc_c = {c: [] for c in cand_c}
                for itr, ite, Xitr_q, Xite_q, *_ in fc["in_cache"]:
                    if task == "clf" and len(np.unique(ytr[itr])) < 2:
                        continue
                    Yi, cli = _encode_target_matrix(ytr[itr], task)
                    pk = _nested_pls_predict_grid(Xitr_q, Yi, Xite_q, cand_c, task, cli)
                    for nc, pr in pk.items():
                        acc_c[nc].append(balanced_accuracy_score(ytr[ite], pr) if task == "clf" else r2_score(ytr[ite], pr))
                best_c = max(cand_c, key=lambda c: float(np.mean(acc_c[c])) if acc_c[c] else -np.inf)
            yp_pls[te] = _nested_pls_predict_grid(fc["Xtr_q"], Ytr, fc["Xte_q"], [best_c], task, cl_tr)[best_c]

            # 2. Ridge (exact SVD inner-CV)
            best_a = 10.0
            if fc["in_cache"]:
                acc_a = {a: [] for a in cand_a}
                for itr, ite, _, Xite_q, xmi, Ui, si, Vti, _, _ in fc["in_cache"]:
                    if task == "clf" and len(np.unique(ytr[itr])) < 2:
                        continue
                    Yi, cli = _encode_target_matrix(ytr[itr], task)
                    pa = _svd_ridge_predict_grid(Ui, si, Vti, xmi, Yi, Xite_q, cand_a, task, cli)
                    for a, pr in pa.items():
                        acc_a[a].append(balanced_accuracy_score(ytr[ite], pr) if task == "clf" else r2_score(ytr[ite], pr))
                best_a = max(cand_a, key=lambda a: float(np.mean(acc_a[a])) if acc_a[a] else -np.inf)
            yp_rdg[te] = _svd_ridge_predict_grid(fc["U"], fc["s"], fc["Vt"], fc["xm"], Ytr, fc["Xte_q"], [best_a], task, cl_tr)[best_a]

            # 3. RBF-SVM on cached fold-internal PCA-50
            best_sv = 5.0
            if fc["in_cache"]:
                acc_s = {cv: [] for cv in cand_svm}
                for itr, ite, *_, Xitr_p, Xite_p in fc["in_cache"]:
                    if task == "clf" and len(np.unique(ytr[itr])) < 2:
                        continue
                    for cv in cand_svm:
                        est = SVC(C=cv, kernel="rbf", gamma="scale") if task == "clf" else SVR(C=cv, kernel="rbf", gamma="scale")
                        est.fit(Xitr_p, ytr[itr])
                        pr = est.predict(Xite_p).ravel()
                        acc_s[cv].append(balanced_accuracy_score(ytr[ite], pr) if task == "clf" else r2_score(ytr[ite], pr))
                best_sv = max(cand_svm, key=lambda cv: float(np.mean(acc_s[cv])) if acc_s[cv] else -np.inf)
            if task == "clf" and len(np.unique(ytr)) < 2:
                yp_svm[te] = ytr[0]
            else:
                est_s = SVC(C=best_sv, kernel="rbf", gamma="scale") if task == "clf" else SVR(C=best_sv, kernel="rbf", gamma="scale")
                est_s.fit(fc["Xtr_p"], ytr)
                yp_svm[te] = est_s.predict(fc["Xte_p"]).ravel()

            # 4. Random Forest (first n_rf perms)
            if pi < n_rf:
                est_rf = (
                    RandomForestClassifier(n_estimators=60, max_depth=12, max_features="sqrt", random_state=seed + pi * 13 + fi, n_jobs=1)
                    if task == "clf"
                    else RandomForestRegressor(n_estimators=60, max_depth=12, max_features="sqrt", random_state=seed + pi * 13 + fi, n_jobs=1)
                )
                est_rf.fit(X_snv[tr], ytr)
                yp_rf[te] = est_rf.predict(X_snv[te]).ravel()

        out["PLS"].append(_score_pred(yn, yp_pls, task, n_classes=n_classes))
        out["Ridge"].append(_score_pred(yn, yp_rdg, task, n_classes=n_classes))
        out["SVM"].append(_score_pred(yn, yp_svm, task, n_classes=n_classes))
        if pi < n_rf:
            out["RF"].append(_score_pred(yn, yp_rf, task, n_classes=n_classes))

    return out


def permute_group_labels(groups: np.ndarray, y: np.ndarray, task: str, rng: np.random.Generator) -> np.ndarray:
    uniq_g, inv = np.unique(groups, return_inverse=True)
    G = len(uniq_g)
    if task == "clf":
        grp_labels = np.empty(G, dtype=y.dtype)
        for gi in range(G):
            vals, cnts = np.unique(y[inv == gi], return_counts=True)
            grp_labels[gi] = vals[np.argmax(cnts)]
        return rng.permutation(grp_labels)[inv]
    else:
        grp_means = np.array([float(np.mean(y[inv == gi])) for gi in range(G)], dtype=np.float64)
        return rng.permutation(grp_means)[inv]


# ---------------------------------------------------------------------------
# Theorem 2: Label-Free Twin-Spectrum Concentration Index (TSCI)
# ---------------------------------------------------------------------------
def _tsci_stats(Z: np.ndarray, metric: str = "euclidean", autoscale: bool = True) -> dict:
    Zm = np.asarray(Z, dtype=np.float64)
    if autoscale and metric == "euclidean":
        mu = np.mean(Zm, axis=0, keepdims=True)
        sd = np.std(Zm, axis=0, keepdims=True)
        sd = np.where(sd < 1e-12, 1.0, sd)
        Zm = (Zm - mu) / sd

    dists = squareform(pdist(Zm, metric=metric))
    np.fill_diagonal(dists, np.inf)
    s = np.sort(dists, axis=1)[:, :-1]
    d1 = s[:, 0]
    d2 = s[:, min(1, s.shape[1] - 1)]
    dmed = s[:, s.shape[1] // 2]
    k_loc = max(5, min(15, s.shape[1] // 4))
    dk = s[:, k_loc]

    r_med = np.where(dmed > 1e-12, 1.0 - d1 / dmed, 0.0)
    r_d2 = np.where(d2 > 1e-12, 1.0 - d1 / d2, 0.0)
    r_k = np.where(dk > 1e-12, 1.0 - d1 / dk, 0.0)
    return {
        "tsci_med": float(np.median(r_med)),
        "tsci_d2": float(np.median(r_d2)),
        "tsci_k": float(np.median(r_k)),
    }


def compute_tsci_audit(
    X: np.ndarray,
    preproc: str = "snv",
    metric: str = "euclidean",
    autoscale: bool = True,
    n_null: int = 50,
    seed: int = 42,
    sg_window: int = 11,
    sg_poly: int = 2,
    match_space: bool = False,
) -> dict:
    Z = preprocess_matrix(X, mode=preproc, sg_window=sg_window, sg_poly=sg_poly)
    N, p = Z.shape

    Zm = Z.copy()
    if autoscale and metric == "euclidean":
        sd = np.std(Zm, axis=0, keepdims=True)
        sd = np.where(sd < 1e-12, 1.0, sd)
        Zm = (Zm - np.mean(Zm, axis=0, keepdims=True)) / sd
    mu = np.mean(Zm, axis=0, keepdims=True)
    Zc = Zm - mu
    k_svd = min(N - 1, p, 50)
    U_k, S_k, Vt_k = randomized_svd(Zc, n_components=k_svd, n_iter=4, random_state=seed)

    if match_space:
        # Compute observed and null distances in the IDENTICAL rank-k PCA subspace
        if metric == "euclidean":
            Z_obs_eval = U_k * S_k[None, :]
            obs = _tsci_stats(Z_obs_eval, metric="euclidean", autoscale=False)
        else:
            Z_obs_eval = mu + (U_k * S_k[None, :]) @ Vt_k
            obs = _tsci_stats(Z_obs_eval, metric=metric, autoscale=False)
    else:
        obs = _tsci_stats(Z, metric=metric, autoscale=autoscale)

    # Exact/near-duplicate diagnostic in full preprocessed space
    dists_full = squareform(pdist(Zm, metric=metric))
    np.fill_diagonal(dists_full, np.inf)
    s_full = np.sort(dists_full, axis=1)[:, :-1]
    d1_f = s_full[:, 0]
    dmed_f = s_full[:, s_full.shape[1] // 2]
    rel_d1 = np.where(dmed_f > 1e-12, d1_f / dmed_f, 0.0)
    frac_exact_dup = float(np.mean(d1_f <= 1e-10))
    frac_near_dup_05 = float(np.mean(rel_d1 < 0.05))
    min_rel_d1 = float(np.min(rel_d1))

    rng = np.random.default_rng(seed)
    null_med = np.empty(n_null, dtype=np.float64)
    null_d2 = np.empty(n_null, dtype=np.float64)
    for b in range(n_null):
        U_perm = np.empty_like(U_k)
        for j in range(k_svd):
            U_perm[:, j] = U_k[rng.permutation(N), j]
        if metric == "euclidean":
            Z_null = U_perm * S_k[None, :]
            st_n = _tsci_stats(Z_null, metric="euclidean", autoscale=False)
        else:
            Z_null = mu + (U_perm * S_k[None, :]) @ Vt_k
            st_n = _tsci_stats(Z_null, metric=metric, autoscale=False)
        null_med[b] = st_n["tsci_med"]
        null_d2[b] = st_n["tsci_d2"]

    null_mu = float(np.mean(null_med))
    null_sd = float(np.std(null_med, ddof=1)) if n_null > 1 else 1e-6
    delta = obs["tsci_med"] - null_mu
    z_score = delta / max(null_sd, 1e-6)
    p_val = float((1 + np.sum(null_med >= obs["tsci_med"])) / (1 + n_null))

    return {
        "tsci_obs": obs["tsci_med"],
        "tsci_d2": obs["tsci_d2"],
        "tsci_k": obs["tsci_k"],
        "tsci_null_mean": null_mu,
        "tsci_null_sd": null_sd,
        "tsci_delta": float(delta),
        "tsci_z": float(z_score),
        "tsci_p": p_val,
        "tsci_d2_delta": float(obs["tsci_d2"] - float(np.mean(null_d2))),
        "frac_exact_dup": frac_exact_dup,
        "frac_near_dup_05": frac_near_dup_05,
        "min_rel_d1": min_rel_d1,
    }


def build_matched_m_twin_vs_indep(X: np.ndarray, groups: np.ndarray, seed: int = 42):
    rng = np.random.default_rng(seed)
    uniq_g, inv = np.unique(groups, return_inverse=True)
    counts = np.bincount(inv)
    g_ge2 = np.where(counts >= 2)[0]
    G_all = len(uniq_g)
    M = min(G_all, 2 * len(g_ge2))
    if M % 2 == 1:
        M -= 1
    if M < 16:
        return None, None, 0

    chosen_indep = rng.choice(G_all, size=M, replace=False)
    idx_indep = [int(rng.choice(np.where(inv == g)[0], size=1)[0]) for g in chosen_indep]
    chosen_twin = rng.choice(g_ge2, size=M // 2, replace=False)
    idx_twin = []
    for g in chosen_twin:
        idx_twin.extend(rng.choice(np.where(inv == g)[0], size=2, replace=False).tolist())
    return X[idx_indep], X[idx_twin], M


def build_full_dedup_control(X: np.ndarray, groups: np.ndarray, seed: int = 42):
    rng = np.random.default_rng(seed)
    uniq_g, inv = np.unique(groups, return_inverse=True)
    return X[[int(rng.choice(np.where(inv == gi)[0], size=1)[0]) for gi in range(len(uniq_g))]]


# ---------------------------------------------------------------------------
# Theorem 3a: Fixed-Budget Specimen-vs-Scan Frontier B = N_unit * r_scan
# ---------------------------------------------------------------------------
def theoretical_optimal_r(icc: float, cost_ratio_kappa: float) -> float:
    rho = float(np.clip(icc, 1e-6, 1.0 - 1e-6))
    if cost_ratio_kappa <= 0.0:
        return 1.0
    return float(max(1.0, np.sqrt(cost_ratio_kappa * (1.0 - rho) / rho)))


def build_matched_m_multi_r(X: np.ndarray, groups: np.ndarray, r_target: int = 2, seed: int = 42):
    """Build exact same-row-count (M vs M) independent (r=1) vs replicated (r=r_target) matrices."""
    rng = np.random.default_rng(seed)
    uniq_g, inv = np.unique(groups, return_inverse=True)
    counts = np.bincount(inv)
    g_ok = np.where(counts >= r_target)[0]
    G_all = len(uniq_g)
    M = min(G_all, r_target * len(g_ok))
    M = (M // r_target) * r_target
    if M < max(12, r_target * 4):
        return None, None, 0
    chosen_indep = rng.choice(G_all, size=M, replace=False)
    idx_indep = [int(rng.choice(np.where(inv == g)[0], size=1)[0]) for g in chosen_indep]
    chosen_rep = rng.choice(g_ok, size=M // r_target, replace=False)
    idx_rep = []
    for g in chosen_rep:
        idx_rep.extend(rng.choice(np.where(inv == g)[0], size=r_target, replace=False).tolist())
    return X[idx_indep], X[idx_rep], M


def evaluate_budget_frontier(
    X: np.ndarray, groups: np.ndarray, y: np.ndarray, task: str, n_classes: int,
    n_repeats: int = 25, seed: int = 42, model_name: str = "Ridge", kappa: float = 0.0
) -> dict:
    """
    Evaluate out-of-group test performance under fixed total cost budget C_tot = N_u * (kappa + r).
    - When kappa == 0.0: fixed scan count B = N_u * r, with B divisible by lcm(1,2,3)=6 when r=3 eligible
      so r=1, 2, 3 use identical total scan budgets.
    - When kappa > 0.0: C_tot = n_pool_max * (kappa + 1), comparing r=1 (N_u = n_pool_max) vs
      r=3 (N_u = floor(C_tot / (kappa + 3))) under pooled and averaged training.
    """
    uniq_g, inv = np.unique(groups, return_inverse=True)
    counts = np.bincount(inv)
    g_ge3 = np.where(counts >= 3)[0]
    g_ge2 = np.where(counts >= 2)[0]

    if len(g_ge3) >= 16:
        elig_g, r_levels = g_ge3, [1, 2, 3]
    elif len(g_ge2) >= 16 and kappa == 0.0:
        elig_g, r_levels = g_ge2, [1, 2]
    else:
        return {"eligible": False, "reason": "Insufficient groups for requested r_levels"}

    rng = np.random.default_rng(seed)
    n_elig = len(elig_g)
    n_test = max(5, int(round(0.25 * n_elig)))
    n_pool = n_elig - n_test
    max_r = max(r_levels)
    if kappa == 0.0:
        step = 6 if (max_r == 3 and n_pool >= 18) else max_r
        B = step * (n_pool // step)
        if B < max_r * 4:
            return {"eligible": False, "reason": f"Pool too small (n_pool={n_pool})"}
        nu_map = {r: B // r for r in r_levels}
    else:
        C_tot = float(n_pool) * (kappa + 1.0)
        B = n_pool
        nu_map = {r: int(np.floor(C_tot / (kappa + float(r)))) for r in r_levels}
        if min(nu_map.values()) < 4:
            return {"eligible": False, "reason": f"Pool too small for kappa={kappa}"}

    grp_indices = {int(g): np.where(inv == g)[0] for g in elig_g}
    grp_y = {}
    for g in elig_g:
        vals = y[grp_indices[int(g)]]
        if task == "clf":
            u, c = np.unique(vals, return_counts=True)
            grp_y[int(g)] = u[np.argmax(c)]
        else:
            grp_y[int(g)] = float(np.mean(vals))

    X_snv = apply_snv(X)
    scores_avg = {r: [] for r in r_levels}
    scores_pool = {r: [] for r in r_levels}
    rmse_avg = {r: [] for r in r_levels}

    for rep in range(n_repeats):
        perm = rng.permutation(elig_g)
        test_gs, pool_gs = perm[:n_test], perm[n_test:]
        if task == "clf" and len(set(grp_y[int(g)] for g in test_gs)) < 2:
            continue

        te_idx = np.array([int(rng.choice(grp_indices[int(g)], size=1)[0]) for g in test_gs])
        X_te, y_te = X_snv[te_idx], y[te_idx]
        pool_ord = rng.permutation(pool_gs)
        pool_scans = {int(g): rng.choice(grp_indices[int(g)], size=max_r, replace=False) for g in pool_ord}

        rep_ok = True
        rep_avg, rep_pool, rep_rmse = {}, {}, {}

        for r in r_levels:
            N_u = nu_map[r]
            tr_gs = pool_ord[:N_u]
            X_tr_avg = np.vstack([np.mean(X_snv[pool_scans[int(g)][:r]], axis=0) for g in tr_gs])
            g_tr_avg = np.array([uniq_g[int(g)] for g in tr_gs], dtype=groups.dtype)
            if task == "clf":
                y_tr_avg = np.array([grp_y[int(g)] for g in tr_gs], dtype=y.dtype)
                if len(np.unique(y_tr_avg)) < 2:
                    rep_ok = False
                    break
            else:
                y_tr_avg = np.array([float(np.mean(y[pool_scans[int(g)][:r]])) for g in tr_gs], dtype=np.float64)

            idx_tr_all = np.concatenate([pool_scans[int(g)][:r] for g in tr_gs])
            X_tr_all, y_tr_all, g_tr_all = X_snv[idx_tr_all], y[idx_tr_all], groups[idx_tr_all]

            # Build ONE common group-level inner split partition on tr_gs so pooled and averaged
            # share identical group-to-inner-fold assignments and identical seeds (exact match at r=1!)
            seed_loc = seed + rep * 13 + r
            ik = min(3, N_u)
            if ik >= 2:
                grp_splits = make_splits(X_tr_avg, g_tr_avg, y_tr_avg, task, "group", ik, seed_loc)
            else:
                grp_splits = []

            def _fit_with_shared_splits(Xtr_loc, ytr_loc, gtr_loc, inner_sp_loc):
                sc_o = StandardScaler()
                if model_name == "Ridge":
                    cand_a = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
                    best_a = 10.0
                    if inner_sp_loc:
                        sc_acc = {a: [] for a in cand_a}
                        for itr, ite in inner_sp_loc:
                            if task == "clf" and len(np.unique(ytr_loc[itr])) < 2:
                                continue
                            sc_i = StandardScaler()
                            Xitr = sc_i.fit_transform(Xtr_loc[itr])
                            Xite = sc_i.transform(Xtr_loc[ite])
                            xm = np.mean(Xitr, axis=0, keepdims=True)
                            U, s, Vt = np.linalg.svd(Xitr - xm, full_matrices=False)
                            Yitr, cli = _encode_target_matrix(ytr_loc[itr], task)
                            for a, pr_i in _svd_ridge_predict_grid(U, s, Vt, xm, Yitr, Xite, cand_a, task, cli).items():
                                sc_acc[a].append(balanced_accuracy_score(ytr_loc[ite], pr_i) if task == "clf" else r2_score(ytr_loc[ite], pr_i))
                        best_a = max(cand_a, key=lambda a: float(np.mean(sc_acc[a])) if sc_acc[a] else -np.inf)
                    pipe = Pipeline([
                        ("sc", sc_o),
                        ("qr", OrthogonalRowSpaceProjector()),
                        ("est", RidgeClassifier(alpha=best_a) if task == "clf" else Ridge(alpha=best_a)),
                    ])
                    pipe.fit(Xtr_loc, ytr_loc)
                    return pipe.predict(X_te).ravel()
                else:
                    cand_c = [c for c in (2, 4, 6, 8, 10, 12, 15) if c <= min(15, Xtr_loc.shape[0] - 2, Xtr_loc.shape[1])]
                    if not cand_c:
                        cand_c = [1]
                    best_c = cand_c[0]
                    if len(cand_c) > 1 and inner_sp_loc:
                        sc_acc = {c: [] for c in cand_c}
                        for itr, ite in inner_sp_loc:
                            if task == "clf" and len(np.unique(ytr_loc[itr])) < 2:
                                continue
                            sc_i = StandardScaler()
                            Xitr = sc_i.fit_transform(Xtr_loc[itr])
                            Xite = sc_i.transform(Xtr_loc[ite])
                            qr_i = OrthogonalRowSpaceProjector().fit(Xitr)
                            Yitr, cli = _encode_target_matrix(ytr_loc[itr], task)
                            for nc, pr_i in _nested_pls_predict_grid(qr_i.transform(Xitr), Yitr, qr_i.transform(Xite), cand_c, task, cli).items():
                                sc_acc[nc].append(balanced_accuracy_score(ytr_loc[ite], pr_i) if task == "clf" else r2_score(ytr_loc[ite], pr_i))
                        best_c = max(cand_c, key=lambda c: float(np.mean(sc_acc[c])) if sc_acc[c] else -np.inf)
                    pipe = Pipeline([
                        ("sc", sc_o),
                        ("qr", OrthogonalRowSpaceProjector()),
                        ("est", PLSDAClassifier(n_components=best_c) if task == "clf" else PLSRegression(n_components=best_c, scale=False)),
                    ])
                    pipe.fit(Xtr_loc, ytr_loc)
                    return pipe.predict(X_te).ravel()

            # Map the exact group-level inner splits to row indices of X_tr_all (pooled)
            pooled_splits = []
            for itr_g, ite_g in grp_splits:
                tr_set = set(g_tr_avg[itr_g].tolist())
                te_set = set(g_tr_avg[ite_g].tolist())
                itr_row = np.where(np.isin(g_tr_all, list(tr_set)))[0]
                ite_row = np.where(np.isin(g_tr_all, list(te_set)))[0]
                pooled_splits.append((itr_row, ite_row))

            pr_a = _fit_with_shared_splits(X_tr_avg, y_tr_avg, g_tr_avg, grp_splits)
            pr_p = _fit_with_shared_splits(X_tr_all, y_tr_all, g_tr_all, pooled_splits)
            if r == 1:
                if task == "reg":
                    assert float(np.max(np.abs(pr_a - pr_p))) <= 1e-10, "r=1 pooled/averaged baseline mismatch!"
                else:
                    assert np.array_equal(pr_a, pr_p), "r=1 pooled/averaged classification baseline mismatch!"

            met_a = _score_pred(y_te, pr_a, task, n_classes=n_classes)
            rep_avg[r], rep_rmse[r] = met_a["primary"], met_a["rmse"]
            rep_pool[r] = _score_pred(y_te, pr_p, task, n_classes=n_classes)["primary"]

        if rep_ok:
            for r in r_levels:
                scores_avg[r].append(rep_avg[r])
                scores_pool[r].append(rep_pool[r])
                rmse_avg[r].append(rep_rmse[r])

    n_valid = len(scores_avg[1])
    if n_valid < 5:
        return {"eligible": False, "reason": f"Only {n_valid} valid repeats"}

    out = {
        "eligible": True, "model": model_name, "kappa": float(kappa), "r_levels": r_levels,
        "budget_B": int(B), "nu_r1": int(nu_map[1]), "nu_r3": int(nu_map.get(3, 0)),
        "n_test_groups": int(n_test), "n_valid_repeats": int(n_valid),
    }
    for r in r_levels:
        arr_a = np.array(scores_avg[r], dtype=np.float64)
        arr_p = np.array(scores_pool[r], dtype=np.float64)
        out[f"avg_r{r}_mean"] = float(np.mean(arr_a))
        out[f"avg_r{r}_mcse"] = float(np.std(arr_a, ddof=1) / np.sqrt(n_valid))
        out[f"pool_r{r}_mean"] = float(np.mean(arr_p))
        out[f"pool_r{r}_mcse"] = float(np.std(arr_p, ddof=1) / np.sqrt(n_valid))
        if task == "reg":
            out[f"rmse_r{r}_mean"] = float(np.nanmean(rmse_avg[r]))
    d12 = np.array(scores_avg[1]) - np.array(scores_avg[2])
    d12p = np.array(scores_pool[1]) - np.array(scores_pool[2])
    out["gain_r1_vs_r2_avg"] = float(np.mean(d12))
    out["gain_r1_vs_r2_mcse"] = float(np.std(d12, ddof=1) / np.sqrt(n_valid))
    out["gain_r1_vs_r2_pool"] = float(np.mean(d12p))
    out["gain_r1_vs_r2_pool_mcse"] = float(np.std(d12p, ddof=1) / np.sqrt(n_valid))
    if 3 in r_levels:
        d13 = np.array(scores_avg[1]) - np.array(scores_avg[3])
        out["gain_r1_vs_r3_avg"] = float(np.mean(d13))
        out["gain_r1_vs_r3_mcse"] = float(np.std(d13, ddof=1) / np.sqrt(n_valid))
        d13p = np.array(scores_pool[1]) - np.array(scores_pool[3])
        out["gain_r1_vs_r3_pool"] = float(np.mean(d13p))
        out["gain_r1_vs_r3_pool_mcse"] = float(np.std(d13p, ddof=1) / np.sqrt(n_valid))
        dpva3 = np.array(scores_pool[3]) - np.array(scores_avg[3])
        out["diff_pool_minus_avg_r3"] = float(np.mean(dpva3))
        out["diff_pool_minus_avg_r3_mcse"] = float(np.std(dpva3, ddof=1) / np.sqrt(n_valid))
        if task == "reg":
            out["rmse_ratio_r1_to_r3"] = float(out["rmse_r1_mean"] / max(out["rmse_r3_mean"], 1e-12))
    return out


# ---------------------------------------------------------------------------
# Theorem 3b: Apples-to-Apples 3-Mechanism Preprocessing Leakage Decomposition
# ---------------------------------------------------------------------------
def evaluate_preprocessing_leakage(
    X: np.ndarray, groups: np.ndarray, y: np.ndarray, task: str, n_classes: int,
    n_folds: int = 5, top_k: int = 25, pls_max: int = 15, seed: int = 42
) -> dict:
    splits = make_splits(X, groups, y, task, mode="group", n_folds=n_folds, seed=seed)
    X_snv = apply_snv(X)
    cand_c = [c for c in (2, 4, 6, 8, 10, 12, 15) if c <= min(pls_max, X.shape[0] - 5, X.shape[1])]
    if not cand_c:
        cand_c = [2]
    n_pca = min(30, X.shape[0] - 5, X.shape[1])
    k_eff = min(top_k, X.shape[1])

    def _fit_inner_pls(Xtr, ytr, gtr, Xte, cand_list, s_loc):
        ik = min(3, len(np.unique(gtr)))
        isp = make_splits(Xtr, gtr, ytr, task, "group", ik, s_loc) if ik >= 2 else []
        best_c = cand_list[0]
        if len(cand_list) > 1 and isp:
            acc = {c: [] for c in cand_list}
            for itr, ite in isp:
                if task == "clf" and len(np.unique(ytr[itr])) < 2:
                    continue
                Yi, cli = _encode_target_matrix(ytr[itr], task)
                pk = _nested_pls_predict_grid(Xtr[itr], Yi, Xtr[ite], cand_list, task, cli)
                for nc, pr in pk.items():
                    acc[nc].append(balanced_accuracy_score(ytr[ite], pr) if task == "clf" else r2_score(ytr[ite], pr))
            best_c = max(cand_list, key=lambda c: float(np.mean(acc[c])) if acc[c] else -np.inf)
        Yf, clf = _encode_target_matrix(ytr, task)
        return _nested_pls_predict_grid(Xtr, Yf, Xte, [best_c], task, clf)[best_c]

    # Mechanism 1: Fold-Internal(Scaler+PCA30) vs Global(Scaler+PCA30)
    cand_pca = [c for c in cand_c if c <= n_pca]
    y_pca_fold = np.empty_like(y, dtype=np.float64 if task == "reg" else y.dtype)
    for fi, (tr, te) in enumerate(splits):
        prep = Pipeline([
            ("sc", StandardScaler()),
            ("pca", PCA(n_components=min(n_pca, len(tr) - 1), svd_solver="randomized", random_state=seed)),
        ])
        y_pca_fold[te] = _fit_inner_pls(prep.fit_transform(X_snv[tr]), y[tr], groups[tr], prep.transform(X_snv[te]), cand_pca, seed + fi * 11)
    sc_pca_fold = _score_pred(y, y_pca_fold, task, n_classes)["primary"]

    X_gpca = Pipeline([
        ("sc", StandardScaler()),
        ("pca", PCA(n_components=n_pca, svd_solver="randomized", random_state=seed)),
    ]).fit_transform(X_snv)
    y_pca_glob = np.empty_like(y, dtype=np.float64 if task == "reg" else y.dtype)
    for fi, (tr, te) in enumerate(splits):
        y_pca_glob[te] = _fit_inner_pls(X_gpca[tr], y[tr], groups[tr], X_gpca[te], cand_pca, seed + fi * 11)
    sc_pca_glob = _score_pred(y, y_pca_glob, task, n_classes)["primary"]

    # Mechanism 2: Nested Inner-GroupCV PLS vs Outer-CV Global LV Selection
    y_strict = np.empty_like(y, dtype=np.float64 if task == "reg" else y.dtype)
    preds_by_c = {c: np.empty_like(y, dtype=np.float64 if task == "reg" else y.dtype) for c in cand_c}
    for fi, (tr, te) in enumerate(splits):
        pr, _, _ = fit_predict_fold_internal(
            X_snv[tr], y[tr], groups[tr], X_snv[te], task=task, model_name="PLS", split_mode="group", seed=seed + fi * 13, pls_max=pls_max, pre_snv=True
        )
        y_strict[te] = pr
        sc_o = StandardScaler()
        Xtr_s, Xte_s = sc_o.fit_transform(X_snv[tr]), sc_o.transform(X_snv[te])
        qr_o = OrthogonalRowSpaceProjector().fit(Xtr_s)
        Yo, clo = _encode_target_matrix(y[tr], task)
        pk = _nested_pls_predict_grid(qr_o.transform(Xtr_s), Yo, qr_o.transform(Xte_s), cand_c, task, clo)
        for c, pr_c in pk.items():
            preds_by_c[c][te] = pr_c
    sc_strict = _score_pred(y, y_strict, task, n_classes)["primary"]
    sc_gtune = max(_score_pred(y, preds_by_c[c], task, n_classes)["primary"] for c in cand_c)

    # Mechanism 3: Truly isolated SelectKBest(k_eff) comparison (matched nested inner-GroupCV LV on BOTH sides!)
    # PLUS fixed-LV (LV=6) sanity check AND combined (global SelectK + global outer-CV LV) decomposition.
    cand_sel = [c for c in cand_c if c <= k_eff]
    score_fn = f_classif if task == "clf" else f_regression
    fixed_lv = min(6, max(cand_sel))

    # 3a. Properly nested fold-internal SelectKBest (re-selected inside EACH inner CV fold!)
    y_sel_nested = np.empty_like(y, dtype=np.float64 if task == "reg" else y.dtype)
    y_sel_fold_fix = np.empty_like(y, dtype=np.float64 if task == "reg" else y.dtype)
    for fi, (tr, te) in enumerate(splits):
        ik = min(3, len(np.unique(groups[tr])))
        isp = make_splits(X_snv[tr], groups[tr], y[tr], task, "group", ik, seed + fi * 17) if ik >= 2 else []
        best_c = cand_sel[0]
        if len(cand_sel) > 1 and isp:
            acc = {c: [] for c in cand_sel}
            for itr, ite in isp:
                if task == "clf" and len(np.unique(y[tr][itr])) < 2:
                    continue
                sc_i = StandardScaler()
                sel_i = SelectKBest(score_func=score_fn, k=k_eff)
                Xitr_k = sel_i.fit_transform(sc_i.fit_transform(X_snv[tr][itr]), y[tr][itr])
                Xite_k = sel_i.transform(sc_i.transform(X_snv[tr][ite]))
                Yi, cli = _encode_target_matrix(y[tr][itr], task)
                pk = _nested_pls_predict_grid(Xitr_k, Yi, Xite_k, cand_sel, task, cli)
                for nc, pr in pk.items():
                    acc[nc].append(balanced_accuracy_score(y[tr][ite], pr) if task == "clf" else r2_score(y[tr][ite], pr))
            best_c = max(cand_sel, key=lambda c: float(np.mean(acc[c])) if acc[c] else -np.inf)
        sc_f = StandardScaler()
        sel_f = SelectKBest(score_func=score_fn, k=k_eff)
        Xtr_k = sel_f.fit_transform(sc_f.fit_transform(X_snv[tr]), y[tr])
        Xte_k = sel_f.transform(sc_f.transform(X_snv[te]))
        Yf, clf = _encode_target_matrix(y[tr], task)
        p_out = _nested_pls_predict_grid(Xtr_k, Yf, Xte_k, sorted(set([best_c, fixed_lv])), task, clf)
        y_sel_nested[te] = p_out[best_c]
        y_sel_fold_fix[te] = p_out[fixed_lv]
    sc_sel_fold = _score_pred(y, y_sel_nested, task, n_classes)["primary"]
    sc_sel_fold_fix = _score_pred(y, y_sel_fold_fix, task, n_classes)["primary"]

    # 3b. Global SelectKBest indices ONLY + IDENTICAL fold-internal StandardScaler & inner-GroupCV splits!
    # Isolates pure variable-selection leakage with ZERO scaling confound (negative control top_k=p yields exact 0.0).
    X_gsc_for_idx = StandardScaler().fit_transform(X_snv)
    sel_g = SelectKBest(score_func=score_fn, k=k_eff).fit(X_gsc_for_idx, y)
    sel_idx = sel_g.get_support(indices=True)
    X_gsel_raw = X_snv[:, sel_idx]

    y_sel_glob_nested = np.empty_like(y, dtype=np.float64 if task == "reg" else y.dtype)
    y_sel_glob_fix = np.empty_like(y, dtype=np.float64 if task == "reg" else y.dtype)
    preds_sel_outer = {c: np.empty_like(y, dtype=np.float64 if task == "reg" else y.dtype) for c in cand_sel}
    for fi, (tr, te) in enumerate(splits):
        ik = min(3, len(np.unique(groups[tr])))
        isp = make_splits(X_snv[tr], groups[tr], y[tr], task, "group", ik, seed + fi * 17) if ik >= 2 else []
        best_c = cand_sel[0]
        if len(cand_sel) > 1 and isp:
            acc = {c: [] for c in cand_sel}
            for itr, ite in isp:
                if task == "clf" and len(np.unique(y[tr][itr])) < 2:
                    continue
                sc_i = StandardScaler()
                Xitr_k = sc_i.fit_transform(X_gsel_raw[tr][itr])
                Xite_k = sc_i.transform(X_gsel_raw[tr][ite])
                Yi, cli = _encode_target_matrix(y[tr][itr], task)
                pk = _nested_pls_predict_grid(Xitr_k, Yi, Xite_k, cand_sel, task, cli)
                for nc, pr in pk.items():
                    acc[nc].append(balanced_accuracy_score(y[tr][ite], pr) if task == "clf" else r2_score(y[tr][ite], pr))
            best_c = max(cand_sel, key=lambda c: float(np.mean(acc[c])) if acc[c] else -np.inf)
        sc_f = StandardScaler()
        Xtr_k = sc_f.fit_transform(X_gsel_raw[tr])
        Xte_k = sc_f.transform(X_gsel_raw[te])
        Yo, clo = _encode_target_matrix(y[tr], task)
        pk_all = _nested_pls_predict_grid(Xtr_k, Yo, Xte_k, cand_sel, task, clo)
        y_sel_glob_nested[te] = pk_all[best_c]
        y_sel_glob_fix[te] = pk_all[fixed_lv]
        for c, pr_c in pk_all.items():
            preds_sel_outer[c][te] = pr_c
    sc_sel_glob_pure = _score_pred(y, y_sel_glob_nested, task, n_classes)["primary"]
    sc_sel_glob_fix = _score_pred(y, y_sel_glob_fix, task, n_classes)["primary"]
    sc_sel_glob_comb = max(_score_pred(y, preds_sel_outer[c], task, n_classes)["primary"] for c in cand_sel)

    return {
        "strict_full_pls": float(sc_strict),
        "global_tune_full_pls": float(sc_gtune),
        "delta_global_tune": float(sc_gtune - sc_strict),
        "fold_unsup_pca": float(sc_pca_fold),
        "global_unsup_pca": float(sc_pca_glob),
        "delta_unsup_pca": float(sc_pca_glob - sc_pca_fold),
        "fold_sup_selectk": float(sc_sel_fold),
        "global_sup_selectk_pure": float(sc_sel_glob_pure),
        "delta_sup_selectk_pure": float(sc_sel_glob_pure - sc_sel_fold),
        "fold_sup_selectk_fixlv": float(sc_sel_fold_fix),
        "global_sup_selectk_fixlv": float(sc_sel_glob_fix),
        "delta_sup_selectk_fixlv": float(sc_sel_glob_fix - sc_sel_fold_fix),
        "global_sup_selectk": float(sc_sel_glob_comb),
        "delta_sup_selectk": float(sc_sel_glob_comb - sc_sel_fold),
    }


# ---------------------------------------------------------------------------
# Exact non-parametric meta-inference across independent datasets (K studies)
# ---------------------------------------------------------------------------
def exact_sign_flip_pvalue(diffs) -> dict:
    arr = np.asarray(diffs, dtype=np.float64)
    arr = arr[np.isfinite(arr)]
    K = len(arr)
    if K == 0:
        return {"K": 0, "mean": np.nan, "median": np.nan, "wins": 0, "p_signflip": np.nan, "p_wilcoxon": np.nan, "min_p": np.nan}
    obs = abs(float(np.mean(arr)))
    if K <= 20:
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=K)), dtype=np.float64)
        means = np.abs(signs @ arr) / K
        p_sf = float(np.mean(means >= obs - 1e-12))
    else:
        rng = np.random.default_rng(20261126)
        signs = rng.choice((-1.0, 1.0), size=(100000, K))
        means = np.abs(signs @ arr) / K
        p_sf = float((1 + np.sum(means >= obs - 1e-12)) / (1 + len(means)))
    try:
        nz = arr[np.abs(arr) > 1e-12]
        p_wil = float(wilcoxon(nz, alternative="two-sided").pvalue) if len(nz) >= 3 else np.nan
    except Exception:
        p_wil = np.nan
    return {
        "K": int(K),
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
        "wins": int(np.sum(arr > 0)),
        "p_signflip": p_sf,
        "p_wilcoxon": p_wil,
        "min_p": float(2.0 / (2 ** K)) if K <= 20 else np.nan,
    }
