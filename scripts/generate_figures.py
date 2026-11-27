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
import fitz  # PyMuPDF
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import matplotlib.lines as mlines
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
lib = importlib.import_module("spectral_leakage_lib")

DATA_PROC = ROOT / "data" / "processed"
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(parents=True, exist_ok=True)

# Portable publication sans-serif selection (Arial on Windows/macOS, Liberation Sans on Linux, DejaVu fallback)
_AVAIL_FONTS = {f.name for f in font_manager.fontManager.ttflist}
_BASE_FONT = next((fn for fn in ("Arial", "Liberation Sans", "DejaVu Sans") if fn in _AVAIL_FONTS), "DejaVu Sans")

# Global publication rcParams (TrueType font embedding, matched italic mathtext, crisp ticks)
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "custom",
    "mathtext.rm": _BASE_FONT,
    "mathtext.it": f"{_BASE_FONT}:italic",
    "mathtext.bf": f"{_BASE_FONT}:bold",
    "mathtext.sf": _BASE_FONT,
    "mathtext.default": "it",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.8,
    "axes.labelsize": 8.5,
    "axes.titlesize": 8.4,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 6.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
})

# Colorblind-safe Okabe-Ito palette
PALETTE = {
    "blue": "#0072B2",
    "vermilion": "#D55E00",
    "green": "#009E73",
    "purple": "#CC79A7",
    "orange": "#E69F00",
    "skyblue": "#56B4E9",
    "grey": "#666666",
    "lightgrey": "#BBBBBB",
    "black": "#111111",
}

# Verified 5 held-out sensor modalities (Pea Forage is VNIR-SWIR leaf-clip)
MOD_STYLE = {
    "FT-IR": ("#D55E00", "s"),
    "Raman": ("#CC79A7", "D"),
    "NIR": ("#0072B2", "^"),
    "MicroNIR": ("#56B4E9", "v"),
    "VNIR-SWIR": ("#009E73", "o"),
}


def add_panel_letter(ax, letter: str, x: float = -0.14, y: float = 1.07):
    ax.text(
        x, y, letter,
        transform=ax.transAxes,
        fontsize=14.0,
        fontweight="bold",
        fontfamily="sans-serif",
        va="bottom",
        ha="left",
        color="#000000",
    )


def clean_ax(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(width=0.7, length=3.0)


def fmt_p_uni(p: float) -> str:
    """Format P-values without raw scientific-e notation (Unicode superscripts)."""
    if p is None or not np.isfinite(p):
        return "NA"
    sup_map = str.maketrans("-0123456789", "\u207b\u2070\u00b9\u00b2\u00b3\u2074\u2075\u2076\u2077\u2078\u2079")
    if p < 1e-4:
        exp = int(np.floor(np.log10(p)))
        mant = p / (10 ** exp)
        return f"{mant:.2f}\u00d710{str(exp).translate(sup_map)}"
    if p < 0.01:
        return f"{p:.4f}"
    return f"{p:.2f}" if p >= 0.1 else f"{p:.3f}"


def save_and_audit(fig, stem: str):
    pdf_p = FIG / f"{stem}.pdf"
    png_p = FIG / f"{stem}.png"
    fig.savefig(pdf_p, format="pdf", bbox_inches="tight", pad_inches=0.07)
    fig.savefig(png_p, format="png", dpi=300, bbox_inches="tight", pad_inches=0.07)
    plt.close(fig)

    doc = fitz.open(pdf_p)
    page = doc[0]
    w_in = page.rect.width / 72.0
    h_in = page.rect.height / 72.0
    blocks = page.get_text("dict")["blocks"]
    panel_letters = {}
    min_font = 999.0
    min_sub_font = 999.0
    for b in blocks:
        for l in b.get("lines", []):
            for sp in l.get("spans", []):
                txt = sp["text"].strip()
                sz = float(sp["size"])
                fn = sp["font"]
                if not txt:
                    continue
                if txt in ("A", "B", "C", "D") and sz >= 12.0:
                    panel_letters[txt] = {"size": round(sz, 2), "font": fn}
                elif txt in ("2", "med") and sz < 6.0:
                    if sz < min_sub_font:
                        min_sub_font = sz
                else:
                    if sz < min_font:
                        min_font = sz
    doc.close()
    return {
        "stem": stem,
        "width_in": round(w_in, 3),
        "height_in": round(h_in, 3),
        "panel_letters": panel_letters,
        "min_general_font_pt": round(min_font, 2),
        "min_subscript_font_pt": round(min_sub_font, 2) if min_sub_font < 999.0 else None,
        "pdf_ok": bool(w_in <= 6.50 and min_font >= 6.0 and (min_sub_font >= 4.5 or min_sub_font == 999.0)),
    }


def make_figure1(df_real, df_ghost, df_base, conf, ut):
    """Figure 1: Real-target PLS inflation, null-label Ghost hierarchy, and Proposition 1 vs. baselines."""
    fig = plt.figure(figsize=(6.20, 7.95))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.18, 1.0], hspace=0.52, wspace=0.36)
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])

    # Panel A: Paired Group-blocked vs Random 5-fold CV (PLS primary) across K=16 held-out datasets
    sub_pls = df_real[df_real["model"] == "PLS"].copy()
    sub_pls = sub_pls.sort_values(["task", "delta_real_mean"], ascending=[True, False]).reset_index(drop=True)
    y_pos = np.arange(len(sub_pls))
    for i, row in sub_pls.iterrows():
        col, mk = MOD_STYLE.get(row["modality"], (PALETTE["grey"], "o"))
        ax_a.plot(
            [row["group_score_mean"], row["random_score_mean"]], [i, i],
            color=col, lw=1.45, alpha=0.88, zorder=2
        )
        ax_a.scatter(row["group_score_mean"], i, color="white", edgecolor=col, s=34, lw=1.2, marker="o", zorder=3)
        ax_a.scatter(row["random_score_mean"], i, color=col, edgecolor=PALETTE["black"], s=36, lw=0.6, marker=mk, zorder=4)

    ax_a.axhline(7.5, color="#888888", ls="--", lw=0.8)
    ax_a.text(0.01, 7.22, "Classification (Balanced accuracy)", fontsize=6.6, color="#444444", va="bottom", ha="left")
    ax_a.text(0.99, 7.80, "Regression ($R$\u00b2)", fontsize=6.6, color="#444444", va="top", ha="right")
    labels_a = [f"{r['short_name']} ({'CLF' if r['task']=='clf' else 'REG'})" for _, r in sub_pls.iterrows()]
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels(labels_a, fontsize=6.9)
    ax_a.invert_yaxis()
    ax_a.set_xlabel("5-fold cross-validated score (Balanced accuracy for CLF; $R$\u00b2 for REG)", fontsize=8.2)
    ax_a.set_title("Real-target PLS validation inflation across 16 held-out datasets", fontsize=8.4, fontweight="bold", pad=34)

    leg_a = [
        mlines.Line2D([], [], color=PALETTE["black"], marker="o", mfc="white", mec=PALETTE["black"], ls="none", ms=5.0, label="Group-blocked CV"),
        mlines.Line2D([], [], color=PALETTE["black"], marker="o", mfc=PALETTE["black"], mec=PALETTE["black"], ls="none", ms=5.0, label="Random CV (filled)"),
        mlines.Line2D([], [], color=MOD_STYLE["FT-IR"][0], marker="s", ls="none", ms=4.8, label="FT-IR"),
        mlines.Line2D([], [], color=MOD_STYLE["Raman"][0], marker="D", ls="none", ms=4.8, label="Raman"),
        mlines.Line2D([], [], color=MOD_STYLE["NIR"][0], marker="^", ls="none", ms=4.8, label="NIR"),
        mlines.Line2D([], [], color=MOD_STYLE["MicroNIR"][0], marker="v", ls="none", ms=4.8, label="MicroNIR"),
        mlines.Line2D([], [], color=MOD_STYLE["VNIR-SWIR"][0], marker="o", ls="none", ms=4.8, label="VNIR-SWIR"),
    ]
    ax_a.legend(handles=leg_a, loc="upper center", bbox_to_anchor=(0.48, 1.145), ncol=4, frameon=False, fontsize=6.5, handletextpad=0.25, columnspacing=0.65)
    ax_a.set_xlim(-0.02, 1.05)
    clean_ax(ax_a)
    add_panel_letter(ax_a, "A", x=-0.28, y=1.14)

    # Panel B: Pure-Noise Ghost excess across 4 learners (unclipped true dots)
    models = ["PLS", "Ridge", "SVM", "RF"]
    x_m = np.arange(len(models))
    rng_jit = np.random.default_rng(11)
    w = 0.34
    for mi, m in enumerate(models):
        sm = df_ghost[df_ghost["model"] == m]
        r_vals = sm["ghost_random_excess_mean"].to_numpy()
        g_vals = sm["ghost_group_excess_mean"].to_numpy()
        rmean = float(np.mean(r_vals))
        gmean = float(np.mean(g_vals))
        ax_b.bar(mi - w / 2, rmean, width=w, color=PALETTE["vermilion"], alpha=0.80, edgecolor=PALETTE["black"], lw=0.6, label="Random CV (null)" if mi == 0 else None)
        ax_b.bar(mi + w / 2, gmean, width=w, color=PALETTE["blue"], alpha=0.80, edgecolor=PALETTE["black"], lw=0.6, label="Group-blocked (null)" if mi == 0 else None)
        jit = rng_jit.uniform(-0.08, 0.08, size=len(r_vals))
        ax_b.scatter(np.full(len(r_vals), mi - w / 2) + jit, r_vals, s=11, color=PALETTE["black"], alpha=0.68, zorder=4)
        ax_b.scatter(np.full(len(g_vals), mi + w / 2) + jit, g_vals, s=11, color="#1a3b5c", alpha=0.58, zorder=4)

    ax_b.axhline(0.0, color=PALETTE["black"], ls="--", lw=0.8)
    ax_b.set_xticks(x_m)
    ax_b.set_xticklabels(["PLS", "Ridge", "RBF-SVM", "RF"], fontsize=7.2)
    ax_b.set_ylim(-1.38, 1.12)
    ax_b.set_ylabel("Null-label Ghost excess score", fontsize=8.2)
    ax_b.set_title("Pure-noise Ghost performance", fontsize=8.3, fontweight="bold", pad=34)
    ax_b.legend(loc="upper center", bbox_to_anchor=(0.48, 1.135), ncol=2, frameon=False, fontsize=6.3, columnspacing=0.5, handletextpad=0.3)
    clean_ax(ax_b)
    add_panel_letter(ax_b, "B", x=-0.24, y=1.15)

    # Panel C: Proposition 1 closed-form Ghost R^2 vs empirical Ghost (legend moved ABOVE axes -> zero point overlap!)
    ut1 = pd.DataFrame(ut["UT1_theorem1_ghost_r2"]["grid"])
    ax_c.plot([0, 1.0], [0, 1.0], color="#888888", ls="--", lw=0.9, label="Limit ($y = x$)")
    ax_c.scatter(ut1["r2_theoretical"], ut1["r2_random_empirical"], marker="*", s=52, color=PALETTE["black"], zorder=5, label="Synthetic UT1")
    rf_g = df_ghost[df_ghost["model"] == "RF"]
    rd_g = df_ghost[df_ghost["model"] == "Ridge"]
    ax_c.scatter(rf_g["theo_ghost_r2_auto"], rf_g["ghost_random_excess_mean"], marker="o", s=24, color=PALETTE["vermilion"], edgecolor=PALETTE["black"], lw=0.4, alpha=0.88, label="RF ($K = 16$)", zorder=4)
    ax_c.scatter(rd_g["theo_ghost_r2_auto"], rd_g["ghost_random_excess_mean"], marker="^", s=22, color=PALETTE["blue"], edgecolor=PALETTE["black"], lw=0.4, alpha=0.80, label="Ridge ($K = 16$)", zorder=3)

    h2_rf = conf["H2_prop1_RF"]
    h2_rd = conf["H2_prop1_Ridge"]
    # Compact inset positioned strictly inside empty upper-left quadrant (zero contact with UT1 stars or dots!)
    ax_c.text(
        0.03, 0.97,
        f"RF: $\\rho$ = {h2_rf['spearman_eq3_auto']:.2f} (ICC {h2_rf['spearman_icc_alone']:.2f}, $r$ {h2_rf['spearman_mean_r_alone']:.2f})\n"
        f"Ridge: $\\rho$ = {h2_rd['spearman_eq3_auto']:.2f} (ICC {h2_rd['spearman_icc_alone']:.2f}, $r$ {h2_rd['spearman_mean_r_alone']:.2f})",
        transform=ax_c.transAxes, fontsize=6.05, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#cccccc", alpha=0.94),
    )
    ax_c.set_xlim(-0.04, 1.05)
    ax_c.set_ylim(-0.20, 1.08)
    ax_c.set_xlabel("Proposition 1 Ghost $R$\u00b2 (Eq. 3)", fontsize=8.2)
    ax_c.set_ylabel("Empirical Ghost excess (Random CV)", fontsize=8.2)
    ax_c.set_title("Unlabeled benchmark vs. baselines", fontsize=8.3, fontweight="bold", pad=34)
    ax_c.legend(loc="upper center", bbox_to_anchor=(0.48, 1.165), ncol=2, frameon=False, fontsize=6.15, columnspacing=0.65, handletextpad=0.3)
    clean_ax(ax_c)
    add_panel_letter(ax_c, "C", x=-0.24, y=1.15)

    fig.subplots_adjust(left=0.23, right=0.98, top=0.89, bottom=0.07)
    return save_and_audit(fig, "Figure1_Prop1_Leakage_and_Ghost")


def make_figure2(df_roc, df_sm, df_dup, conf):
    """Figure 2: Honest blind replicate auditing limits at matched M vs. controlled pair-duplication stress."""
    fig = plt.figure(figsize=(6.10, 5.75))
    ax_a = fig.add_axes([0.33, 0.56, 0.64, 0.35])
    ax_b = fig.add_axes([0.11, 0.10, 0.37, 0.33])
    ax_c = fig.add_axes([0.60, 0.10, 0.37, 0.33])

    # Panel A: Cross-design ROC-AUC and LODO sensitivity comparison (all statistical variables italicized!)
    specs = [
        ("Row count $N$ only (unmatched)", "H3_Full_vs_1scan_unmatched_NONE_row_count_N_Row_count_N_baseline", PALETTE["grey"], "//"),
        ("Full vs. 1-scan: SNV $z$ (94% FPR)", "H3_Full_vs_1scan_matchedspace_snv_euclidean_TSCI_z", PALETTE["orange"], ""),
        ("Matched-$M$ $r$ = 2: SNV $z$ (81% FPR)", "H3_SizeMatched_M_r2_vs_r1_snv_euclidean_TSCI_z", PALETTE["purple"], ""),
        ("Matched-$M$ $r$ = 2: SG1 TSCI-$d_2$", "H3_SizeMatched_M_r2_vs_r1_sg1_euclidean_TSCI_d2", PALETTE["blue"], ""),
        ("Matched-$M$ $r$ = 3: SG1 TSCI-$d_2$", "H3_SizeMatched_M_r3_vs_r1_sg1_euclidean_TSCI_d2", PALETTE["skyblue"], ""),
        ("Pair stress: 1%-near (<5% $d_{\\mathrm{med}}$)", "H3_Duplicate_StressTest_M_vs_M_snv_euclidean_Near1pct_near_dup_frac05", "#44AA99", ""),
        ("Pair stress: exact/1%-near ($d_2$)", "H3_Duplicate_StressTest_M_vs_M_snv_euclidean_Near1pct_TSCI_d2", PALETTE["green"], ""),
    ]
    y_a = np.arange(len(specs))
    for i, (lbl, key, col, ht) in enumerate(specs):
        st = conf[key]
        auc_v = float(st["roc_auc"])
        lodo_s = float(st["lodo_sens"])
        ax_a.barh(i, auc_v, height=0.62, color=col, alpha=0.82, edgecolor=PALETTE["black"], lw=0.6, hatch=ht)
        ax_a.scatter(lodo_s, i, marker="D", s=26, color="white", edgecolor=PALETTE["black"], lw=0.9, zorder=5)
        tx = max(auc_v, lodo_s) + 0.038
        ax_a.text(tx, i, f"{auc_v:.3f} (LODO {lodo_s*100:.0f}%)", va="center", ha="left", fontsize=6.4, color="#111111")

    ax_a.axvline(0.50, color=PALETTE["black"], ls="--", lw=0.8)
    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels([s[0] for s in specs], fontsize=6.8)
    ax_a.invert_yaxis()
    ax_a.set_xlim(0.0, 1.44)
    ax_a.set_xticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_a.set_xlabel("ROC-AUC (bars) and out-of-sample LODO sensitivity (open diamonds)", fontsize=7.9)
    ax_a.set_title("Blind audit performance across unmatched, size-matched, and duplicate designs", fontsize=8.0, fontweight="bold", pad=10)
    clean_ax(ax_a)
    add_panel_letter(ax_a, "A", x=-0.49, y=1.06)

    # Panel B: Paired size-matched (M vs M, 10-repeat mean) SG1 TSCI-d2 (r=1 vs r=2)
    sub_b = df_sm[(df_sm["r_target"] == 2) & (df_sm["preproc"] == "sg1")].copy()
    for _, row in sub_b.iterrows():
        col, mk = MOD_STYLE.get(row["modality"], (PALETTE["grey"], "o"))
        ax_b.plot([0, 1], [row["indep_tsci_d2"], row["rep_tsci_d2"]], color=col, lw=1.05, alpha=0.82)
        ax_b.scatter(0, row["indep_tsci_d2"], color="white", edgecolor=col, s=22, lw=1.0, zorder=3)
        ax_b.scatter(1, row["rep_tsci_d2"], color=col, edgecolor=PALETTE["black"], s=24, lw=0.45, marker=mk, zorder=4)
    st_b = conf["H3_SizeMatched_M_r2_vs_r1_sg1_euclidean_TSCI_d2"]
    ax_b.text(
        0.04, 0.95,
        f"Paired: {st_b['wins']}/16 ($P$ = {fmt_p_uni(st_b['p_signflip'])})\nPooled AUC = {st_b['roc_auc']:.2f}; LODO = {st_b['lodo_sens']*100:.0f}%",
        transform=ax_b.transAxes, fontsize=6.2, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#cccccc", alpha=0.92),
    )
    ax_b.set_xticks([0, 1])
    ax_b.set_xticklabels(["1-scan/group\n($r$ = 1)", "Replicate pairs\n($r$ = 2, same $M$)"], fontsize=7.0)
    ax_b.set_xlim(-0.25, 1.25)
    ax_b.set_ylim(0.0, 0.62)
    ax_b.set_ylabel("Size-matched SG1 TSCI-$d_2$", fontsize=8.0)
    ax_b.set_title("Biological replicates at matched $M$", fontsize=8.1, fontweight="bold", pad=8)
    clean_ax(ax_b)
    add_panel_letter(ax_b, "B", x=-0.24, y=1.08)

    # Panel C: Size-matched exact & 1%-jitter pair-duplication stress test (SNV TSCI-d2, K=16)
    rng_d = np.random.default_rng(22)
    cats = [
        ("1-scan\ncontrol", df_dup["ctrl_tsci_d2"].to_numpy(), PALETTE["grey"]),
        ("1%-jitter\nnear-dup.", df_dup["near1pct_tsci_d2"].to_numpy(), PALETTE["skyblue"]),
        ("Exact\nduplicate", df_dup["exact_dup_tsci_d2"].to_numpy(), PALETTE["green"]),
    ]
    for ci, (clbl, vals, col) in enumerate(cats):
        ax_c.bar(ci, float(np.mean(vals)), width=0.52, color=col, alpha=0.80, edgecolor=PALETTE["black"], lw=0.6)
        jit = rng_d.uniform(-0.12, 0.12, size=len(vals))
        ax_c.scatter(np.full(len(vals), ci) + jit, vals, s=15, color=PALETTE["black"], alpha=0.72, zorder=4)
    st_nr = conf["H3_Duplicate_StressTest_M_vs_M_snv_euclidean_Near1pct_TSCI_d2"]
    ax_c.text(
        0.03, 0.96,
        f"100% paired rows ($M$ vs. $M$):\nAUC = {st_nr['roc_auc']:.3f}; LODO {st_nr['lodo_sens']*100:.0f}% (FPR {st_nr['lodo_fpr']*100:.1f}%)",
        transform=ax_c.transAxes, fontsize=6.05, va="top", ha="left",
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="#cccccc", alpha=0.92),
    )
    ax_c.set_xticks([0, 1, 2])
    ax_c.set_xticklabels([c[0] for c in cats], fontsize=7.0)
    ax_c.set_ylim(0.0, 1.34)
    ax_c.set_yticks([0.0, 0.25, 0.50, 0.75, 1.00])
    ax_c.set_ylabel("Size-matched SNV TSCI-$d_2$", fontsize=8.0)
    ax_c.set_title("Controlled pair-duplicate stress", fontsize=8.1, fontweight="bold", pad=8)
    clean_ax(ax_c)
    add_panel_letter(ax_c, "C", x=-0.24, y=1.08)

    return save_and_audit(fig, "Figure2_Blind_Audit_Limits_and_Duplicates")


def make_figure3(df_kap, df_pre, conf):
    """Figure 3: Cost-regime reversal (pooled Ridge & PLS across kappa) and scaling-isolated preprocessing leakage."""
    fig = plt.figure(figsize=(6.20, 7.55))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.22, 1.0], hspace=0.45, wspace=0.38)
    ax_a = fig.add_subplot(gs[0, :])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[1, 1])

    # Panel A: Per-dataset Pooled Ridge gain (r=1 minus r=3) at kappa=0 (green) vs kappa=10 (blue)
    st_k0 = conf["H4_Ridge_kappa0_pool_r1_vs_r3"]
    st_k10 = conf["H4_Ridge_kappa10_pool_r1_vs_r3"]
    w0 = int(st_k0["wins"])
    k_n = int(st_k0["K"])
    w10_r3 = int(st_k10["K"] - st_k10["wins"])

    k0 = df_kap[(df_kap["model"] == "Ridge") & (df_kap["kappa"] == 0.0) & (df_kap["has_r3"])].copy()
    k10 = df_kap[(df_kap["model"] == "Ridge") & (df_kap["kappa"] == 10.0) & (df_kap["has_r3"])].set_index("slug")
    k0 = k0.sort_values("gain_r1_vs_r3_pool", ascending=False).reset_index(drop=True)
    y_a = np.arange(len(k0))
    bh = 0.35
    all_x = []
    for i, row in k0.iterrows():
        v0 = float(row["gain_r1_vs_r3_pool"])
        e0 = float(row["gain_r1_vs_r3_pool_mcse"])
        r10 = k10.loc[row["slug"]]
        v10 = float(r10["gain_r1_vs_r3_pool"])
        e10 = float(r10["gain_r1_vs_r3_pool_mcse"])
        all_x.extend([v0 - e0, v0 + e0, v10 - e10, v10 + e10])
        ax_a.barh(i - bh / 2, v0, height=bh, color=PALETTE["green"], alpha=0.82, edgecolor=PALETTE["black"], lw=0.45, label=f"$\\kappa$ = 0 (fixed scans; {w0}/{k_n} favor $r$ = 1)" if i == 0 else None)
        ax_a.errorbar(v0, i - bh / 2, xerr=e0, fmt="none", ecolor=PALETTE["black"], elinewidth=0.75, capsize=1.6, zorder=4)
        ax_a.barh(i + bh / 2, v10, height=bh, color=PALETTE["blue"], alpha=0.82, edgecolor=PALETTE["black"], lw=0.45, label=f"$\\kappa$ = 10 (prep = 10\u00d7 scan; {w10_r3}/{k_n} favor $r$ = 3)" if i == 0 else None)
        ax_a.errorbar(v10, i + bh / 2, xerr=e10, fmt="none", ecolor=PALETTE["black"], elinewidth=0.75, capsize=1.6, zorder=4)

    ax_a.axvline(0.0, color=PALETTE["black"], ls="-", lw=0.85)
    ax_a.set_yticks(y_a)
    ax_a.set_yticklabels([f"{r['short_name']}" for _, r in k0.iterrows()], fontsize=6.9)
    ax_a.set_ylim(len(k0) + 0.35, -0.65)
    ax_a.set_xlim(min(-0.37, min(all_x) - 0.04), max(0.33, max(all_x) + 0.04))
    ax_a.set_xlabel("Pooled Ridge out-of-group gain ($r$ = 1 minus $r$ = 3; bars = \u00b11 MC SE)", fontsize=8.0)
    ax_a.set_title("Per-dataset allocation reversal from fixed scans ($\\kappa$ = 0) to prep-costly ($\\kappa$ = 10)", fontsize=8.0, fontweight="bold", pad=24)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.48, 1.115), ncol=2, frameon=False, fontsize=6.4, handletextpad=0.35, columnspacing=0.8)
    ax_a.text(0.015, 0.02, "\u2190 Favors pooled $r$ = 3", transform=ax_a.transAxes, fontsize=6.3, color=PALETTE["blue"], fontweight="bold")
    ax_a.text(0.985, 0.02, "Favors breadth $r$ = 1 \u2192", transform=ax_a.transAxes, fontsize=6.3, color=PALETTE["green"], fontweight="bold", ha="right")
    clean_ax(ax_a)
    add_panel_letter(ax_a, "A", x=-0.27, y=1.10)

    # Panel B: Cost-regime curve across kappa in {0, 5, 10, 20}
    kappas = [0.0, 5.0, 10.0, 20.0]
    xk = np.arange(len(kappas))
    series = [
        ("Pooled Ridge", "Ridge", "gain_r1_vs_r3_pool", PALETTE["blue"], "o", "-"),
        ("Pooled PLS", "PLS", "gain_r1_vs_r3_pool", PALETTE["green"], "s", "-"),
        ("Averaged Ridge", "Ridge", "gain_r1_vs_r3_avg", PALETTE["vermilion"], "^", "--"),
        ("Averaged PLS", "PLS", "gain_r1_vs_r3_avg", PALETTE["purple"], "v", "--"),
    ]
    ax_b.axhline(0.0, color=PALETTE["black"], ls="--", lw=0.85, zorder=1)
    b_lo, b_hi = -0.18, 0.34
    for lbl, mdl, col_name, col, mk, ls in series:
        means, ses = [], []
        for kp in kappas:
            vals = df_kap[(df_kap["model"] == mdl) & (df_kap["kappa"] == kp) & (df_kap["has_r3"])][col_name].to_numpy()
            means.append(float(np.mean(vals)))
            ses.append(float(np.std(vals, ddof=1) / np.sqrt(len(vals))))
        b_lo = min(b_lo, min(m - s for m, s in zip(means, ses)) - 0.03)
        b_hi = max(b_hi, max(m + s for m, s in zip(means, ses)) + 0.05)
        ax_b.errorbar(xk, means, yerr=ses, color=col, marker=mk, ls=ls, lw=1.40, ms=4.6, capsize=2.4, mec=PALETTE["black"], mew=0.45, label=lbl, zorder=4)
    ax_b.axhspan(0.0, b_hi, color="#E8F6F0", alpha=0.45, zorder=0)
    ax_b.axhspan(b_lo, 0.0, color="#E8F1F8", alpha=0.45, zorder=0)

    ax_b.set_xticks(xk)
    ax_b.set_xticklabels(["0\n(scans)", "5", "10", "20"], fontsize=7.0)
    ax_b.set_xlabel("Specimen-to-scan cost ratio $\\kappa$", fontsize=8.0)
    ax_b.set_ylabel("Mean gain: $r$ = 1 minus $r$ = 3 (\u00b1SE)", fontsize=7.9)
    ax_b.set_ylim(b_lo, b_hi)
    ax_b.set_title("Cost-regime allocation reversal", fontsize=8.2, fontweight="bold", pad=10)
    ax_b.legend(loc="upper right", frameon=True, framealpha=0.94, edgecolor="#dddddd", fontsize=6.1, handlelength=1.7)
    clean_ax(ax_b)
    add_panel_letter(ax_b, "B", x=-0.27, y=1.08)

    # Panel C: Clean scaling-isolated 4-bar preprocessing leakage decomposition inside Group-blocked CV
    mechs = [
        ("Unsup.\nPCA", df_pre["delta_unsup_pca"].to_numpy(), conf["H5_preproc_unsup_pca"], PALETTE["skyblue"]),
        ("Pure\nSelectK", df_pre["delta_sup_selectk_pure"].to_numpy(), conf["H5_preproc_sup_selectk_pure"], PALETTE["purple"]),
        ("Global\nLV tune", df_pre["delta_global_tune"].to_numpy(), conf["H5_preproc_global_tune"], PALETTE["orange"]),
        ("SelectK\n+ LV", df_pre["delta_sup_selectk"].to_numpy(), conf["H5_preproc_sup_selectk_combined"], PALETTE["vermilion"]),
    ]
    rng_p = np.random.default_rng(33)
    c_lo, c_hi = -0.075, 0.24
    for mi, (lbl, vals, st, col) in enumerate(mechs):
        ax_c.bar(mi, float(np.median(vals)), width=0.52, color=col, alpha=0.82, edgecolor=PALETTE["black"], lw=0.6)
        jit = rng_p.uniform(-0.13, 0.13, size=len(vals))
        ax_c.scatter(np.full(len(vals), mi) + jit, vals, s=14, color=PALETTE["black"], alpha=0.70, zorder=4)
        top_y = max(float(np.max(vals)) + 0.015, 0.045)
        c_lo = min(c_lo, float(np.min(vals)) - 0.025)
        c_hi = max(c_hi, top_y + 0.070)
        ax_c.text(mi, top_y, f"{st['wins']}/16\n$P$ = {fmt_p_uni(st['p_signflip'])}", ha="center", va="bottom", fontsize=6.1)
    ax_c.axhline(0.0, color=PALETTE["black"], ls="--", lw=0.8)
    ax_c.set_xticks([0, 1, 2, 3])
    ax_c.set_xticklabels([m[0] for m in mechs], fontsize=6.8)
    ax_c.set_ylabel("Group-blocked CV inflation (median)", fontsize=7.9)
    ax_c.set_title("Isolated preprocessing leakage", fontsize=8.2, fontweight="bold", pad=10)
    ax_c.set_ylim(c_lo, c_hi)
    clean_ax(ax_c)
    add_panel_letter(ax_c, "C", x=-0.27, y=1.08)

    fig.subplots_adjust(left=0.22, right=0.98, top=0.91, bottom=0.08)
    return save_and_audit(fig, "Figure3_CostRegime_Budget_and_Preproc")


def make_figure4(df_meta, df_cat, df_real, df_ghost, df_pine):
    """Figure 4: Exact Eq. 3 Risk Atlas and Grouping-Unit Taxonomy + Pine Stratification."""
    fig, axes = plt.subplots(1, 2, figsize=(6.20, 3.45), gridspec_kw={"width_ratios": [1.30, 1.0]})
    ax_a, ax_b = axes

    # Panel A: 2D Risk Atlas with EXACT Eq. (3) contours at balanced integer r (lambda = 0.05)
    icc_g = np.linspace(0.01, 0.99, 99)
    r_ints = np.unique(np.round(np.geomspace(2, 80, 60)).astype(int))
    Z_exact = np.zeros((len(r_ints), len(icc_g)), dtype=np.float64)
    for ri, r_val in enumerate(r_ints):
        gs_bal = np.array([r_val], dtype=np.int64)
        for ci, rho_val in enumerate(icc_g):
            Z_exact[ri, ci] = lib.theoretical_ghost_r2_ridge(rho_val, gs_bal, n_folds=5, ridge_lambda=0.05)

    IG, RG = np.meshgrid(icc_g, r_ints.astype(float))
    cs = ax_a.contour(IG, RG, Z_exact, levels=[0.25, 0.50, 0.75, 0.90], colors="#888888", linewidths=0.8, linestyles="--")
    ax_a.clabel(cs, inline=True, fontsize=6.4, fmt="%.2f")

    rf_g = df_ghost[df_ghost["model"] == "RF"].set_index("slug")
    for _, row in df_meta.iterrows():
        col, mk = MOD_STYLE.get(row["modality"], (PALETTE["grey"], "o"))
        g_rf = max(0.02, float(rf_g.loc[row["slug"], "ghost_random_excess_mean"]))
        ax_a.scatter(
            row["icc_auto"], row["mean_r"],
            s=26 + 150 * g_rf, color=col, edgecolor=PALETTE["black"], lw=0.5, marker=mk, alpha=0.88, zorder=4
        )
    needle = df_pine[df_pine["tissue"] == "Needle"].iloc[0]
    ax_a.scatter(needle["icc_auto"], needle["mean_r"], s=36, color="white", edgecolor=MOD_STYLE["FT-IR"][0], lw=1.2, marker="s", zorder=5)
    ax_a.annotate(
        "Pine (Needle)",
        xy=(float(needle["icc_auto"]), float(needle["mean_r"])),
        xytext=(0.24, 1.82),
        fontsize=6.1, color="#333333",
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88),
        arrowprops=dict(arrowstyle="->", color="#555555", lw=0.65),
    )

    ax_a.set_yscale("log")
    ax_a.set_yticks([2, 5, 10, 20, 50])
    ax_a.set_yticklabels(["2", "5", "10", "20", "50"])
    ax_a.set_xlim(-0.05, 1.06)
    ax_a.set_ylim(1.55, 98.0)
    ax_a.set_xlabel("Unlabeled spectral ICC (autoscaled)", fontsize=8.0)
    ax_a.set_ylabel("Mean scans per group ($r$, log scale)", fontsize=8.0)
    ax_a.set_title("Exact Eq. 3 leakage risk atlas ($\\lambda$ = 0.05)", fontsize=8.1, fontweight="bold", pad=10)
    leg_m = [
        mlines.Line2D([], [], color=c, marker=mk, ls="none", ms=4.8, mec=PALETTE["black"], mew=0.4, label=m)
        for m, (c, mk) in MOD_STYLE.items()
    ]
    ax_a.legend(handles=leg_m, loc="upper center", bbox_to_anchor=(0.48, 0.99), ncol=2, frameon=True, framealpha=0.94, edgecolor="#dddddd", fontsize=6.2, handletextpad=0.25, columnspacing=0.55)
    clean_ax(ax_a)
    add_panel_letter(ax_a, "A", x=-0.21, y=1.06)

    # Panel B: Grouping-unit taxonomy comparison (Specimen/batch K=8 vs Plot/species/site K=8)
    spec_map = df_cat.set_index("slug")["is_specimen_replicate"].to_dict()
    m_pls = df_real[df_real["model"] == "PLS"].copy()
    m_rf = df_ghost[df_ghost["model"] == "RF"].copy()
    lbl_spec = "Specimen / batch\nreplicates\n($K$ = 8)"
    lbl_plot = "Plot / species /\nsite subsampling\n($K$ = 8)"
    m_pls["grp_type"] = m_pls["slug"].map(lambda s: lbl_spec if spec_map[s] else lbl_plot)
    m_rf["grp_type"] = m_rf["slug"].map(lambda s: lbl_spec if spec_map[s] else lbl_plot)

    buckets = [lbl_spec, lbl_plot]
    xb = np.arange(len(buckets))
    bw = 0.24
    rng_b = np.random.default_rng(44)
    for bi, b in enumerate(buckets):
        v1 = m_pls[m_pls["grp_type"] == b]["delta_real_mean"].to_numpy()
        v2 = m_rf[m_rf["grp_type"] == b]["ghost_random_excess_mean"].to_numpy()
        v3 = m_rf[m_rf["grp_type"] == b]["ghost_group_excess_mean"].to_numpy()
        ax_b.bar(bi - bw, float(np.mean(v1)), width=bw, color=PALETTE["blue"], alpha=0.82, edgecolor=PALETTE["black"], lw=0.55, label="Real \u0394 (PLS)" if bi == 0 else None)
        ax_b.bar(bi, float(np.mean(v2)), width=bw, color=PALETTE["vermilion"], alpha=0.82, edgecolor=PALETTE["black"], lw=0.55, label="Ghost RF (Rand)" if bi == 0 else None)
        ax_b.bar(bi + bw, float(np.mean(v3)), width=bw, color=PALETTE["green"], alpha=0.82, edgecolor=PALETTE["black"], lw=0.55, label="Ghost RF (Group)" if bi == 0 else None)
        ax_b.scatter(np.full(len(v1), bi - bw) + rng_b.uniform(-0.055, 0.055, len(v1)), v1, s=13, color=PALETTE["black"], alpha=0.70, zorder=4)
        ax_b.scatter(np.full(len(v2), bi) + rng_b.uniform(-0.055, 0.055, len(v2)), v2, s=13, color=PALETTE["black"], alpha=0.70, zorder=4)
        ax_b.scatter(np.full(len(v3), bi + bw) + rng_b.uniform(-0.055, 0.055, len(v3)), v3, s=13, color=PALETTE["black"], alpha=0.70, zorder=4)

    ax_b.axhline(0.0, color=PALETTE["black"], ls="--", lw=0.8)
    ax_b.set_xticks(xb)
    ax_b.set_xticklabels(buckets, fontsize=7.0)
    ax_b.set_ylim(-1.08, 1.08)
    ax_b.set_ylabel("Score inflation / Ghost excess", fontsize=7.9)
    ax_b.set_title("Consistency by grouping unit", fontsize=8.1, fontweight="bold", pad=10)
    ax_b.legend(loc="lower left", frameon=True, framealpha=0.94, edgecolor="#dddddd", fontsize=6.3)
    clean_ax(ax_b)
    add_panel_letter(ax_b, "B", x=-0.26, y=1.06)

    fig.subplots_adjust(left=0.10, right=0.98, top=0.85, bottom=0.22, wspace=0.38)
    return save_and_audit(fig, "Figure4_Risk_Atlas_and_Grouping")


def main():
    for old_f in FIG.glob("Figure*.*"):
        old_f.unlink(missing_ok=True)

    df_cat = pd.read_csv(DATA_PROC / "dataset_catalog.csv")
    df_meta = pd.read_csv(RES / "heldout_dataset_icc_summary.csv")
    df_real = pd.read_csv(RES / "heldout_theorem1_real_cv.csv")
    df_ghost = pd.read_csv(RES / "heldout_theorem1_ghost_cv.csv")
    df_base = pd.read_csv(RES / "heldout_prop1_baseline_comparisons.csv")
    df_pine = pd.read_csv(RES / "heldout_pine_tissue_stratified.csv")
    df_roc = pd.read_csv(RES / "heldout_theorem2_roc_summary.csv")
    df_sm = pd.read_csv(RES / "heldout_h3_sizematched_multir.csv")
    df_dup = pd.read_csv(RES / "heldout_h3_duplicate_stress.csv")
    df_kap = pd.read_csv(RES / "heldout_h4_budget_kappa_models.csv")
    df_pre = pd.read_csv(RES / "heldout_theorem3_preproc_leakage.csv")
    conf = json.loads((RES / "heldout_confirmatory_hypotheses.json").read_text(encoding="utf-8"))
    ut = json.loads((RES / "unit_tests_report.json").read_text(encoding="utf-8"))

    audits = [
        make_figure1(df_real, df_ghost, df_base, conf, ut),
        make_figure2(df_roc, df_sm, df_dup, conf),
        make_figure3(df_kap, df_pre, conf),
        make_figure4(df_meta, df_cat, df_real, df_ghost, df_pine),
    ]
    (FIG / "FIGURE_PDF_AUDIT.json").write_text(json.dumps(audits, indent=2) + "\n", encoding="utf-8", newline="\n")
    for a in audits:
        print(
            f"  [{a['stem']}] {a['width_in']:.2f} x {a['height_in']:.2f} in | "
            f"panels={list(a['panel_letters'].keys())} | min_font={a['min_general_font_pt']:.1f} pt | ok={a['pdf_ok']}",
            flush=True,
        )
    assert all(a["pdf_ok"] for a in audits), "One or more figure PDFs failed geometry/font audit!"


if __name__ == "__main__":
    main()
