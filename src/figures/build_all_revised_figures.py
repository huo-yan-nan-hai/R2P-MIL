#!/usr/bin/env python3
"""Generate publication-grade vector PDFs (and 300-DPI PNG previews) for all 5 revised JBHI figures."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.gridspec import GridSpec
import numpy as np
import pandas as pd
from PIL import Image
from scipy.stats import spearmanr
from sklearn.metrics import roc_curve, roc_auc_score

DRAFT_DIR = Path(r"c:\Users\Administrator\Desktop\CRC\02_项目二_TCGA多模态_R2P-MIL\manuscripts\paper_jbhi_draft")
EV_DIR = DRAFT_DIR / "evidence"
REV_DIR = DRAFT_DIR / "revision_20261214"
OUT_DIR = REV_DIR / "manuscript_revised" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.titlesize": 8.5,
    "axes.labelsize": 8.0,
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "legend.fontsize": 7.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Colorblind-safe publication palette
C_R2P = "#0072B2"       # deep blue
C_TANGLE = "#D55E00"    # vermillion
C_TRANSMIL = "#009E73"  # bluish green
C_TITAN = "#CC79A7"     # reddish purple
C_ABMIL = "#E69F00"     # orange
C_WSI = "#56B4E9"       # sky blue
C_SHUF = "#7F7F7F"      # neutral grey
C_MSS = "#2878B5"
C_MSIH = "#D55E00"
C_MISS = "#999999"


def save_fig(fig, stem: str):
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)
    print(f"Saved {pdf_path.name} and {png_path.name}")


def draw_box(ax, x, y, w, h, title, subtitle="", fc="#F4F8FB", ec="#1F4E79", lw=1.1,
             title_color="#102A43", sub_color="#334E68", ls="-", fontsize=6.4, subsize=5.3):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.006,rounding_size=0.014",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.67, title, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=title_color, zorder=4, linespacing=1.12)
        ax.text(x + w / 2, y + h * 0.27, subtitle, ha="center", va="center",
                fontsize=subsize, color=sub_color, zorder=4, linespacing=1.18)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=title_color, zorder=4)


def draw_arrow(ax, x1, y1, x2, y2, color="#334E68", ls="-", lw=1.1, rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle="-|>,head_length=4.2,head_width=2.4",
        color=color, linestyle=ls, linewidth=lw,
        connectionstyle=f"arc3,rad={rad}", zorder=5
    )
    ax.add_patch(arr)


def build_fig1_architecture():
    """Pure vector architecture schematic strictly matching the PyTorch implementation."""
    fig, ax = plt.subplots(figsize=(8.0, 4.35))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    # Background stage zones
    ax.add_patch(FancyBboxPatch((0.008, 0.655), 0.984, 0.328, boxstyle="round,pad=0.006,rounding_size=0.014",
                                facecolor="#F5F9FC", edgecolor="#8FB8DE", linewidth=0.9, zorder=1))
    ax.text(0.018, 0.962, "A. Hierarchical H&E WSI Backbone (Shared in Pretraining & Image-Only Downstream Inference)",
            fontsize=7.3, fontweight="bold", color="#0B4F8A", va="center", zorder=2)

    ax.add_patch(FancyBboxPatch((0.008, 0.018), 0.680, 0.595, boxstyle="round,pad=0.006,rounding_size=0.014",
                                facecolor="#FFF9F3", edgecolor="#E6A972", linewidth=0.9, linestyle="--", zorder=1))
    ax.text(0.018, 0.592, "B. Pretraining-Only Bulk-RNA Supervision (Fold-Local; Discarded at Inference)",
            fontsize=7.1, fontweight="bold", color="#A84300", va="center", zorder=2)

    ax.add_patch(FancyBboxPatch((0.706, 0.018), 0.286, 0.595, boxstyle="round,pad=0.006,rounding_size=0.014",
                                facecolor="#F2FAF6", edgecolor="#5CB88A", linewidth=1.0, zorder=1))
    ax.text(0.718, 0.592, "C. Image-Only Downstream", fontsize=7.1, fontweight="bold", color="#0B6E4F", va="center", zorder=2)

    # --- ROW A: H&E Backbone ---
    yA, hA = 0.690, 0.235
    draw_box(ax, 0.018, yA, 0.125, hA, "Frozen UNI2-h", "20x 224-px tiles\n1,536-d features", fc="#E8F1FA", ec="#1F4E79")
    draw_box(ax, 0.165, yA, 0.145, hA, "Patch Projection\n+ 4-Band Fourier", "MLP (1536→512→256)\n+ local coords (Eq. 1)", fc="#E8F1FA", ec="#1F4E79")
    draw_box(ax, 0.332, yA, 0.155, hA, "Spatial Region\nGrouping (8×8)", "3,584-px bins (~0.90 mm)\nWithin-region gated attn", fc="#DCEBFB", ec="#0072B2")
    draw_box(ax, 0.509, yA, 0.175, hA, "Within-Slide 4-Head\nRelPos Self-Attention", "Per-slide region tokens $u_{ir}$\nRelative $(\\Delta x, \\Delta y, d)$ bias", fc="#DCEBFB", ec="#0072B2")
    draw_box(ax, 0.706, yA, 0.135, hA, "Region→Slide\nGated Pooling", "Multi-WSI patient bag\n256-d embedding $e_i$", fc="#D2E6FA", ec="#005A9C")
    draw_box(ax, 0.862, yA, 0.120, hA, "Slide Proj", "Linear→128-d\nL2-norm (pretrain)", fc="#EFE8FA", ec="#6B4C9A", ls="--")

    draw_arrow(ax, 0.145, yA + hA / 2, 0.163, yA + hA / 2, "#1F4E79")
    draw_arrow(ax, 0.312, yA + hA / 2, 0.330, yA + hA / 2, "#1F4E79")
    draw_arrow(ax, 0.489, yA + hA / 2, 0.507, yA + hA / 2, "#0072B2")
    draw_arrow(ax, 0.686, yA + hA / 2, 0.704, yA + hA / 2, "#0072B2")
    draw_arrow(ax, 0.843, yA + hA / 2, 0.860, yA + hA / 2, "#6B4C9A", ls="--")

    # --- ROW B: Bulk-RNA Supervision ---
    draw_box(ax, 0.018, 0.175, 0.150, 0.285, "Matched Bulk RNA\nFold-Local Z-Score",
             "log2 HiSeqV2 (20,530 genes)\nFit ONLY on inner-train\n(outer test excluded)",
             fc="#FFF0E0", ec="#C85A00", title_color="#7A3100", sub_color="#5C3D2E")

    draw_box(ax, 0.194, 0.370, 0.138, 0.185, "1,024 HVGs\n→ RNA MLP",
             "Inner-train VST HVGs\n1024→512→128, L2-norm",
             fc="#FDE7D2", ec="#C85A00", title_color="#7A3100")
    draw_box(ax, 0.356, 0.370, 0.295, 0.185, "Global Slide–RNA Alignment ($\\mathcal{L}_{\\mathrm{global}}$)",
             "Symmetric InfoNCE ($\\tau = 0.1$, $B = 4$)\nAligns 128-d slide_proj with 128-d RNA embed",
             fc="#F3E8FF", ec="#6B4C9A", title_color="#4A235A")

    draw_box(ax, 0.194, 0.045, 0.138, 0.220, "Hallmark-20 Targets\n(All Measured Genes)",
             "Mean z-score per set\n96.2% mean coverage\n(NOT limited to 1,024 HVGs)",
             fc="#E6F5EC", ec="#1E7E4E", title_color="#0F5132", sub_color="#1D4E38")
    draw_box(ax, 0.356, 0.045, 0.295, 0.220, "Region-to-Pathway Readout (Eq. 2)",
             "20 prototypes $p_k \\in \\mathbb{R}^{256}$; $\\alpha_{irk} = \\mathrm{softmax}(q_{ir}^T p_k / \\sqrt{d})$\n$\\hat{y}_{ik} = p_k^T \\sum \\alpha_{irk} u_{ir} + b_k$  |  $0.1\\,\\mathcal{L}_{\\mathrm{pw}} + 0.01\\,\\mathcal{L}_{\\mathrm{orth}}$",
             fc="#E6F5EC", ec="#1E7E4E", title_color="#0F5132", sub_color="#1D4E38")

    # Arrows inside B
    draw_arrow(ax, 0.170, 0.375, 0.192, 0.455, "#C85A00")
    draw_arrow(ax, 0.170, 0.245, 0.192, 0.155, "#1E7E4E")
    draw_arrow(ax, 0.334, 0.462, 0.354, 0.462, "#C85A00")
    draw_arrow(ax, 0.334, 0.155, 0.354, 0.155, "#1E7E4E")

    # Clean non-crossing route: u_ir goes down right side of purple box into Region-to-Pathway
    ax.plot([0.596, 0.596, 0.672, 0.672], [yA - 0.006, 0.634, 0.634, 0.155], color="#1E7E4E", lw=1.1, ls="--", zorder=4)
    draw_arrow(ax, 0.672, 0.155, 0.653, 0.155, "#1E7E4E", ls="--")
    ax.text(0.676, 0.46, "$u_{ir}$", fontsize=6.4, color="#1E7E4E", fontweight="bold", va="center")

    # Slide proj -> Global Alignment routed cleanly along upper corridor y=0.634 -> into top of purple box
    ax.plot([0.922, 0.922, 0.504], [yA - 0.006, 0.638, 0.638], color="#6B4C9A", lw=1.05, ls="--", zorder=4)
    draw_arrow(ax, 0.504, 0.638, 0.504, 0.558, "#6B4C9A", ls="--")

    # Joint loss label cleanly centered in gap between purple and green boxes
    ax.text(0.503, 0.318, "$\\mathcal{L}_{\\mathrm{pre}} = \\mathcal{L}_{\\mathrm{global}} + 0.1\\,\\mathcal{L}_{\\mathrm{pw}} + 0.01\\,\\mathcal{L}_{\\mathrm{orth}}$  (40 ep, AdamW $10^{-4}$)",
            ha="center", va="center", fontsize=6.0, fontweight="bold", color="#4A235A",
            bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="#B8A9C9", lw=0.7), zorder=6)

    # --- ROW C: Downstream Image-Only ---
    draw_box(ax, 0.722, 0.355, 0.254, 0.195, "Transfer Visual Trunk\n(Discard RNA & Pathway Heads)",
             "Keep patch→region→slide weights\nDrop RNA MLP, slide_proj, $p_k$",
             fc="#E2F5EB", ec="#0B6E4F", title_color="#074F38")
    draw_box(ax, 0.722, 0.045, 0.254, 0.235, "Task Head Fine-Tuning\n& Zero-Shot Transfer",
             "LayerNorm → Dropout → Linear\nFull trunk + head ($\\mathrm{lr} = 5\\times 10^{-5}$)\nMSI | Continuous TMB | 6 Genes\nCPTAC, PAIP 2020, SurGen",
             fc="#D4EFE0", ec="#0B6E4F", title_color="#074F38")

    # Connect Region->Slide embedding e_i down to C
    draw_arrow(ax, 0.774, yA - 0.006, 0.774, 0.553, "#0B6E4F", lw=1.4)
    ax.text(0.784, 0.628, "256-d $e_i$ (H&E only)", fontsize=5.8, color="#0B6E4F", fontweight="bold", va="center")
    draw_arrow(ax, 0.849, 0.353, 0.849, 0.283, "#0B6E4F", lw=1.3)

    save_fig(fig, "fig1_architecture")


def build_fig2_tcga_classification():
    """(A) 5-fold averaged MSI ROC curves for all 6 methods; (B) 6-gene AUC bars for all 6 methods."""
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(7.16, 3.15), gridspec_kw={"width_ratios": [1.0, 1.35]})
    plt.subplots_adjust(wspace=0.28)

    # --- Panel A: Fold-averaged MSI ROC curves ---
    fpr_grid = np.linspace(0, 1, 201)

    def load_msi_folds(name, df, pcol, ycol="y_true"):
        tprs, aucs = [], []
        for f, g in df.groupby("fold"):
            fpr, tpr, _ = roc_curve(g[ycol].astype(int), g[pcol].astype(float))
            tprs.append(np.interp(fpr_grid, fpr, tpr))
            tprs[-1][0] = 0.0
            aucs.append(roc_auc_score(g[ycol].astype(int), g[pcol].astype(float)))
        return np.mean(tprs, axis=0), np.std(tprs, axis=0, ddof=1), float(np.mean(aucs)), float(np.std(aucs, ddof=1))

    # Load all 6 MSI prediction tables
    def read_fold_files(pattern_dir, prefix="msi_mantis_fold"):
        dfs = [pd.read_csv(pattern_dir / f"{prefix}{f}_predictions.csv") for f in range(5)]
        return pd.concat(dfs, ignore_index=True)

    r2p_df = read_fold_files(EV_DIR / "foldlocal_verified/r2p_foldlocal/fold_outputs")
    tan_df = read_fold_files(EV_DIR / "foldlocal_verified/tangle_official_foldlocal/fold_outputs")
    abm_df = read_fold_files(EV_DIR / "foldlocal_verified/abmil/fold_outputs")
    wsi_df = read_fold_files(EV_DIR / "foldlocal_verified/wsi_only_matched/fold_outputs")

    # TransMIL MSI
    tm_df = pd.read_csv(REV_DIR / "wave3/W3_5/transmil_tcga_20261215_attempt2/predictions.csv")
    tm_msi = tm_df[tm_df["task"] == "msi_mantis"].copy()

    # TITAN MSI
    tit_df = pd.read_csv(EV_DIR / "titan_public/evaluation_20261009/titan_oof_predictions.csv")
    tit_msi = tit_df[tit_df["task"].str.contains("msi", case=False)].copy()

    def get_pcol(d):
        for c in ["prob", "y_prob", "pred_prob", "score", "prediction", "pred", "probability"]:
            if c in d.columns and d[c].notna().any():
                return c
        return [c for c in d.columns if "prob" in c.lower() or "pred" in c.lower()][0]

    def get_ycol(d):
        for c in ["y_true", "truth", "label", "target", "y"]:
            if c in d.columns:
                return c
        return [c for c in d.columns if "true" in c.lower() or "label" in c.lower() or "truth" in c.lower()][0]

    roc_specs = [
        ("R2P-MIL", r2p_df, C_R2P, "-", 1.8),
        ("TANGLE", tan_df, C_TANGLE, "-", 1.4),
        ("TransMIL", tm_msi, C_TRANSMIL, "--", 1.3),
        ("TITAN (probe)", tit_msi, C_TITAN, "-.", 1.3),
        ("ABMIL", abm_df, C_ABMIL, ":", 1.3),
        ("WSI-only", wsi_df, C_WSI, "--", 1.3),
    ]
    for label, df, color, ls, lw in roc_specs:
        mean_tpr, sd_tpr, m_auc, s_auc = load_msi_folds(label, df, get_pcol(df), get_ycol(df))
        axA.plot(fpr_grid, mean_tpr, color=color, linestyle=ls, linewidth=lw,
                 label=f"{label} ({m_auc:.3f}±{s_auc:.3f})")
        if label == "R2P-MIL":
            axA.fill_between(fpr_grid, np.clip(mean_tpr - sd_tpr, 0, 1), np.clip(mean_tpr + sd_tpr, 0, 1),
                             color=color, alpha=0.14)
    axA.plot([0, 1], [0, 1], "k--", lw=0.7, alpha=0.45)
    axA.set_xlabel("False Positive Rate")
    axA.set_ylabel("True Positive Rate")
    axA.set_title("(A) TCGA MSI-H Classification (5-Fold Mean ROC)", fontweight="bold")
    axA.legend(loc="lower right", frameon=True, framealpha=0.9, edgecolor="#CCCCCC", fontsize=6.4)
    axA.set_xlim(-0.02, 1.02)
    axA.set_ylim(-0.02, 1.02)
    axA.grid(True, linestyle=":", alpha=0.35)

    # --- Panel B: Complete 6-gene AUC across all 6 methods ---
    genes = ["APC", "BRAF", "KRAS", "PIK3CA", "SMAD4", "TP53"]
    mut_sum = pd.read_csv(EV_DIR / "extension_verified/verified_extension/mutation_summary.csv")
    tit_6g = pd.read_csv(REV_DIR / "wave1_local_stats/1A_5_titan_six_genes/metrics.csv")
    tm_sum = json.loads((REV_DIR / "wave3/W3_5/transmil_tcga_20261215_attempt2/summary.json").read_text())["fold_averaged"]
    tm_map = {r["task"].replace("mutation_", "").upper(): (r["fold_mean"], r["fold_sd"])
              for r in tm_sum if r["task"].startswith("mutation_")}

    # Normalize mutation_summary method & task names
    m_col = [c for c in mut_sum.columns if "method" in c.lower()][0]
    t_col = [c for c in mut_sum.columns if "task" in c.lower() or "gene" in c.lower()][0]
    mean_col = [c for c in mut_sum.columns if "mean" in c.lower()][0]
    sd_col = [c for c in mut_sum.columns if "sd" in c.lower() or "std" in c.lower()][0]

    def lookup_mut(meth_sub, gene):
        sub = mut_sum[
            mut_sum[m_col].str.contains(meth_sub, case=False)
            & mut_sum[t_col].str.contains(gene, case=False)
            & mut_sum["metric"].str.contains("auc", case=False)
        ]
        return float(sub[mean_col].iloc[0]), float(sub[sd_col].iloc[0])

    methods_b = [
        ("R2P-MIL", C_R2P, lambda g: lookup_mut("R2P", g)),
        ("TANGLE", C_TANGLE, lambda g: lookup_mut("TANGLE", g)),
        ("TransMIL", C_TRANSMIL, lambda g: tm_map[g]),
        ("TITAN (probe)", C_TITAN, lambda g: (
            float(tit_6g[tit_6g["gene"].str.upper() == g]["fold_mean_auc"].iloc[0]),
            float(tit_6g[tit_6g["gene"].str.upper() == g]["fold_auc_sample_sd"].iloc[0]),
        )),
        ("ABMIL", C_ABMIL, lambda g: lookup_mut("ABMIL", g)),
        ("WSI-only", C_WSI, lambda g: lookup_mut("WSI", g)),
    ]

    x = np.arange(len(genes))
    width = 0.132
    for idx, (mname, col, fn) in enumerate(methods_b):
        vals = [fn(g)[0] for g in genes]
        sds = [fn(g)[1] for g in genes]
        offset = (idx - (len(methods_b) - 1) / 2) * width
        axB.bar(x + offset, vals, width=width * 0.92, yerr=sds, capsize=1.6,
                color=col, edgecolor="white", linewidth=0.4,
                error_kw={"elinewidth": 0.7, "ecolor": "#444444"}, label=mname)

    axB.axhline(0.5, color="#888888", linestyle="--", linewidth=0.8)
    axB.set_xticks(x)
    axB.set_xticklabels(genes, fontweight="bold")
    axB.set_ylabel("Five-Fold Mean AUROC")
    axB.set_ylim(0.42, 0.97)
    axB.set_title("(B) TCGA Six-Gene Panel (All Six Comparators)", fontweight="bold")
    axB.legend(loc="upper right", ncol=2, frameon=True, framealpha=0.9, edgecolor="#CCCCCC", fontsize=6.2)
    axB.grid(True, axis="y", linestyle=":", alpha=0.35)

    save_fig(fig, "fig2_tcga_classification")


def build_fig3_tcga_tmb():
    """(A,B) TCGA observed vs predicted log(1+TMB) colored by MSI-H/MSS; (C) Paired fold-averaged bootstrap deltas."""
    df = pd.read_csv(REV_DIR / "wave1_local_stats/1A_7_figure_support_foldlocal_verified/fig3_tcga_tmb_scatter_data.csv")
    pb = pd.read_csv(REV_DIR / "wave1_local_stats/1A_1_paired_bootstrap_fold_averaged_vectorized/paired_bootstrap_summary.csv")
    tmb_sub = pd.read_csv(REV_DIR / "wave1_local_stats/1A_2_tmb_diagnostics_foldlocal_verified/metrics.csv")

    fig = plt.figure(figsize=(7.55, 2.65))
    gs = GridSpec(1, 3, width_ratios=[1.0, 1.0, 1.32], wspace=0.50)

    for idx, (meth, title_lbl) in enumerate([("R2P-MIL", "(A) TCGA: R2P-MIL"), ("WSI-only", "(B) TCGA: WSI-only")]):
        ax = fig.add_subplot(gs[0, idx])
        sub = df[df["method"] == meth].copy()
        mss = sub[sub["msi_mantis"] == 0]
        msih = sub[sub["msi_mantis"] == 1]
        miss = sub[sub["msi_mantis"].isna()]

        ax.scatter(mss["y_true_log1p"], mss["pred_log1p"], s=12, alpha=0.65, color=C_MSS, marker="o", lw=0, label=f"MSS (n={len(mss)})")
        ax.scatter(msih["y_true_log1p"], msih["pred_log1p"], s=18, alpha=0.85, color=C_MSIH, marker="^", lw=0.3, edgecolor="white", label=f"MSI-H (n={len(msih)})")
        if len(miss):
            ax.scatter(miss["y_true_log1p"], miss["pred_log1p"], s=14, alpha=0.75, color=C_MISS, marker="s", lw=0, label=f"MSI NA (n={len(miss)})")

        lims = [-0.2, 6.2]
        ax.plot(lims, lims, "k--", lw=0.8, alpha=0.5)
        slope, intercept = np.polyfit(sub["y_true_log1p"], sub["pred_log1p"], 1)
        xs = np.linspace(0, 6.0, 50)
        ax.plot(xs, slope * xs + intercept, color="#222222", lw=1.1)

        r_all = tmb_sub[(tmb_sub["cohort"] == "TCGA") & (tmb_sub["method"] == meth) & (tmb_sub["subgroup"] == "ALL") & (tmb_sub["metric"] == "Pearson_r")]["estimate"].iloc[0]
        r_mss = tmb_sub[(tmb_sub["cohort"] == "TCGA") & (tmb_sub["method"] == meth) & (tmb_sub["subgroup"] == "MSS") & (tmb_sub["metric"] == "Pearson_r")]["estimate"].iloc[0]
        rmse_all = tmb_sub[(tmb_sub["cohort"] == "TCGA") & (tmb_sub["method"] == meth) & (tmb_sub["subgroup"] == "ALL") & (tmb_sub["metric"] == "RMSE_log1p")]["estimate"].iloc[0]

        ax.text(0.04, 0.95, f"All: r={r_all:.3f}, RMSE={rmse_all:.3f}\nMSS only: r={r_mss:.3f}",
                transform=ax.transAxes, va="top", fontsize=6.4,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CCCCCC", alpha=0.88))
        ax.set_xlim(lims); ax.set_ylim(lims)
        ax.set_xlabel("Observed log(1 + TMB)")
        if idx == 0:
            ax.set_ylabel("Predicted log(1 + TMB)")
            ax.legend(loc="lower right", frameon=True, framealpha=0.9, edgecolor="#CCCCCC", fontsize=6.0, markerscale=0.95)
        ax.set_title(title_lbl, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.35)

    # Panel C: Paired fold-averaged bootstrap differences
    axC = fig.add_subplot(gs[0, 2])
    pb_tmb = pb[pb["task"] == "tmb_continuous"].copy()
    pb_main = pd.read_csv(EV_DIR / "foldlocal_verified/verified_comparisons/continuous_paired_bootstrap.csv")

    comps = ["WSI-only", "ABMIL", "TANGLE", "Shuffled RNA", "w/o Pathway"]
    metrics_c = [("Pearson_r", "pearson_delta", "Δr", C_R2P),
                 ("Spearman_rho", "spearman_delta", "Δρ", C_TRANSMIL),
                 ("RMSE_log1p", "rmse_benefit", "RMSE red.", C_TANGLE)]
    y_pos = np.arange(len(comps))
    offsets = [-0.24, 0.0, 0.24]
    for (mkey, main_key, mlabel, mcol), off in zip(metrics_c, offsets):
        pts, los, his = [], [], []
        for c in comps:
            if c in ["ABMIL", "TANGLE"]:
                row = pb_main[(pb_main["comparator"] == c) & (pb_main["metric"] == main_key)].iloc[0]
                pt = float(row["estimate"])
                lo = float(row["ci95_low"])
                hi = float(row["ci95_high"])
            else:
                row = pb_tmb[(pb_tmb["comparator"].str.lower() == c.lower()) & (pb_tmb["metric"] == mkey)].iloc[0]
                sign = -1.0 if "rmse" in mkey.lower() else 1.0
                pt = sign * float(row["foldavg_delta"])
                lo = sign * float(row["foldavg_delta_ci95_high"] if sign < 0 else row["foldavg_delta_ci95_low"])
                hi = sign * float(row["foldavg_delta_ci95_low"] if sign < 0 else row["foldavg_delta_ci95_high"])
            pts.append(pt); los.append(pt - lo); his.append(hi - pt)
        axC.errorbar(pts, y_pos + off, xerr=[los, his], fmt="o", markersize=3.5, capsize=2.0,
                     color=mcol, elinewidth=1.05, label=mlabel)

    axC.axvline(0.0, color="#444444", linestyle="--", lw=0.8)
    axC.set_yticks(y_pos)
    axC.set_yticklabels([f"vs. {c}" for c in comps], fontsize=6.6)
    axC.set_xlabel("Fold-Avg Paired Difference (95% CI)")
    axC.set_title("(C) Paired TMB Gains (TCGA)", fontweight="bold")
    axC.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=5.8)
    axC.grid(True, axis="x", linestyle=":", alpha=0.35)

    save_fig(fig, "fig3_tcga_tmb")


def build_fig4_cptac_tmb():
    """(A,B) CPTAC observed vs predicted log(1+TMB) colored by MSI-H/MSS; (C) CPTAC paired differences."""
    df = pd.read_csv(REV_DIR / "wave1_local_stats/1A_7_figure_support_foldlocal_verified/fig4_cptac_tmb_scatter_data.csv")
    cb = pd.read_csv(EV_DIR / "cptac_binary_comparator_eval_20261013/predictions_patient_average.csv")
    msi_c = cb[cb["endpoint"] == "MSI"][["patient_id", "y_true"]].drop_duplicates().rename(columns={"patient_id": "case_id", "y_true": "msi"})
    df = df.merge(msi_c, on="case_id", how="left")
    tmb_sub = pd.read_csv(REV_DIR / "wave1_local_stats/1A_2_tmb_diagnostics_foldlocal_verified/metrics.csv")
    cpb = pd.read_csv(EV_DIR / "foldlocal_verified/verified_comparisons/cptac_paired_bootstrap.csv")
    print("cpb cols:", cpb.columns.tolist())

    fig = plt.figure(figsize=(7.55, 2.65))
    gs = GridSpec(1, 3, width_ratios=[1.0, 1.0, 1.32], wspace=0.50)

    for idx, (meth, title_lbl) in enumerate([("R2P-MIL", "(A) CPTAC: R2P-MIL"), ("WSI-only", "(B) CPTAC: WSI-only")]):
        ax = fig.add_subplot(gs[0, idx])
        sub = df[df["method"] == meth].copy()
        mss = sub[sub["msi"] == 0]
        msih = sub[sub["msi"] == 1]
        miss = sub[sub["msi"].isna()]

        ax.scatter(mss["y_true_log1p"], mss["pred_log1p"], s=14, alpha=0.70, color=C_MSS, marker="o", lw=0, label=f"MSS (n={len(mss)})")
        ax.scatter(msih["y_true_log1p"], msih["pred_log1p"], s=20, alpha=0.88, color=C_MSIH, marker="^", lw=0.3, edgecolor="white", label=f"MSI-H (n={len(msih)})")
        if len(miss):
            ax.scatter(miss["y_true_log1p"], miss["pred_log1p"], s=14, alpha=0.75, color=C_MISS, marker="s", lw=0, label=f"NA (n={len(miss)})")

        lims = [-0.2, 6.2]
        ax.plot(lims, lims, "k--", lw=0.8, alpha=0.5)
        slope, intercept = np.polyfit(sub["y_true_log1p"], sub["pred_log1p"], 1)
        xs = np.linspace(0, 6.0, 50)
        ax.plot(xs, slope * xs + intercept, color="#222222", lw=1.1)

        r_all = tmb_sub[(tmb_sub["cohort"] == "CPTAC-COAD") & (tmb_sub["method"] == meth) & (tmb_sub["subgroup"] == "ALL") & (tmb_sub["metric"] == "Pearson_r")]["estimate"].iloc[0]
        r_mss = tmb_sub[(tmb_sub["cohort"] == "CPTAC-COAD") & (tmb_sub["method"] == meth) & (tmb_sub["subgroup"] == "MSS") & (tmb_sub["metric"] == "Pearson_r")]["estimate"].iloc[0]
        rmse_all = tmb_sub[(tmb_sub["cohort"] == "CPTAC-COAD") & (tmb_sub["method"] == meth) & (tmb_sub["subgroup"] == "ALL") & (tmb_sub["metric"] == "RMSE_log1p")]["estimate"].iloc[0]

        ax.text(0.04, 0.95, f"All: r={r_all:.3f}, RMSE={rmse_all:.3f}\nMSS only: r={r_mss:.3f}",
                transform=ax.transAxes, va="top", fontsize=6.4,
                bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#CCCCCC", alpha=0.88))
        ax.set_xlim(lims); ax.set_ylim(lims)
        ax.set_xlabel("Observed log(1 + TMB)")
        if idx == 0:
            ax.set_ylabel("Predicted log(1 + TMB)")
            ax.legend(loc="lower right", frameon=True, framealpha=0.9, edgecolor="#CCCCCC", fontsize=6.0)
        ax.set_title(title_lbl, fontweight="bold")
        ax.grid(True, linestyle=":", alpha=0.35)

    # Panel C: CPTAC paired differences (ordinary + Bonferroni-adjusted 95% CIs)
    axC = fig.add_subplot(gs[0, 2])
    comps = ["WSI-only", "ABMIL", "TANGLE"]
    metrics_c = [("pearson_delta", "Δr", C_R2P), ("spearman_delta", "Δρ", C_TRANSMIL), ("rmse_benefit", "RMSE red.", C_TANGLE)]
    y_pos = np.arange(len(comps))
    offsets = [-0.22, 0.0, 0.22]
    for (mkey, mlabel, mcol), off in zip(metrics_c, offsets):
        for ci_idx, comp in enumerate(comps):
            sub_r = cpb[(cpb["comparator"] == comp) & (cpb["metric"] == mkey)]
            if len(sub_r) == 0:
                continue
            r = sub_r.iloc[0]
            pt = float(r["estimate"])
            lo = float(r["ci95_low"])
            hi = float(r["ci95_high"])
            alo = float(r["familywise_ci95_low"])
            ahi = float(r["familywise_ci95_high"])
            axC.plot([alo, ahi], [y_pos[ci_idx] + off, y_pos[ci_idx] + off], color=mcol, lw=3.2, alpha=0.28, solid_capstyle="round")
            axC.errorbar([pt], [y_pos[ci_idx] + off], xerr=[[pt - lo], [hi - pt]], fmt="o", markersize=3.8,
                         capsize=2.0, color=mcol, elinewidth=1.1, label=mlabel if ci_idx == 0 else None)

    axC.axvline(0.0, color="#444444", linestyle="--", lw=0.8)
    axC.set_yticks(y_pos)
    axC.set_yticklabels([f"vs. {c}" for c in comps], fontsize=6.8)
    axC.set_xlabel("Paired Difference (95% CI; pale = adj.)")
    axC.set_title("(C) CPTAC Paired Differences", fontweight="bold")
    axC.legend(loc="upper right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=5.9)
    axC.grid(True, axis="x", linestyle=":", alpha=0.35)

    save_fig(fig, "fig4_cptac_tmb")


def build_fig5_pathway_diagnostics():
    """(A) 20-Hallmark TCGA & CPTAC-native Pearson r; (B) Prototype cosine vs gene overlap; (C) Region-level routing maps."""
    tcga_hm = pd.read_csv(REV_DIR / "wave1_local_stats/1A_6_hallmark_specificity/metrics.csv")
    cptac_hm = pd.read_csv(REV_DIR / "wave1_zero_shot/1B_3_cptac_native_target/metrics_by_pathway.csv")
    proto_df = pd.read_csv(REV_DIR / "wave1_zero_shot/1B_6_routing_diagnostics/prototype_cosine_vs_gene_overlap.csv")

    # Pretty pathway short names
    short_map = {
        "HALLMARK_APICAL_JUNCTION": "Apical Junction",
        "HALLMARK_APOPTOSIS": "Apoptosis",
        "HALLMARK_COMPLEMENT": "Complement",
        "HALLMARK_DNA_REPAIR": "DNA Repair",
        "HALLMARK_E2F_TARGETS": "E2F Targets",
        "HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION": "EMT",
        "HALLMARK_G2M_CHECKPOINT": "G2M Checkpoint",
        "HALLMARK_GLYCOLYSIS": "Glycolysis",
        "HALLMARK_HYPOXIA": "Hypoxia",
        "HALLMARK_IL2_STAT5_SIGNALING": "IL2-STAT5",
        "HALLMARK_IL6_JAK_STAT3_SIGNALING": "IL6-JAK-STAT3",
        "HALLMARK_INFLAMMATORY_RESPONSE": "Inflammatory",
        "HALLMARK_INTERFERON_GAMMA_RESPONSE": "IFN-γ Resp.",
        "HALLMARK_KRAS_SIGNALING_DN": "KRAS Sig. DN",
        "HALLMARK_KRAS_SIGNALING_UP": "KRAS Sig. UP",
        "HALLMARK_MTORC1_SIGNALING": "mTORC1",
        "HALLMARK_MYC_TARGETS_V1": "MYC Targets V1",
        "HALLMARK_P53_PATHWAY": "p53 Pathway",
        "HALLMARK_PI3K_AKT_MTOR_SIGNALING": "PI3K-AKT-mTOR",
        "HALLMARK_TNFA_SIGNALING_VIA_NFKB": "TNFα via NFκB",
    }

    fig = plt.figure(figsize=(7.35, 5.45))
    gs = GridSpec(2, 2, height_ratios=[1.15, 1.0], width_ratios=[1.25, 1.0], hspace=0.48, wspace=0.28)

    # --- Panel A: 20-Hallmark TCGA + CPTAC-native R2P vs Shuffled ---
    axA = fig.add_subplot(gs[0, 0])
    m_tcga = tcga_hm[["pathway", "fold_mean_pearson_r"]].rename(columns={"fold_mean_pearson_r": "tcga_r2p"})
    m_cp_r2p = cptac_hm[cptac_hm["method"] == "R2P-MIL"][["pathway", "pearson_fold_mean"]].rename(columns={"pearson_fold_mean": "cptac_r2p"})
    m_cp_sh = cptac_hm[cptac_hm["method"] == "Shuffled RNA"][["pathway", "pearson_fold_mean"]].rename(columns={"pearson_fold_mean": "cptac_shuf"})
    hm = m_tcga.merge(m_cp_r2p, on="pathway").merge(m_cp_sh, on="pathway").sort_values("tcga_r2p", ascending=True)
    y = np.arange(len(hm))
    h = 0.28
    axA.barh(y + h, hm["tcga_r2p"], height=h, color=C_R2P, label="TCGA held-out (R2P, mean 0.361)")
    axA.barh(y, hm["cptac_r2p"], height=h, color=C_TRANSMIL, label="CPTAC zero-shot (R2P, mean 0.285)")
    axA.barh(y - h, hm["cptac_shuf"], height=h, color=C_SHUF, alpha=0.75, label="CPTAC Shuffled RNA (mean -0.014)")
    axA.axvline(0.0, color="#444444", lw=0.7)
    axA.set_yticks(y)
    axA.set_yticklabels([short_map.get(p, p) for p in hm["pathway"]], fontsize=5.8)
    axA.set_xlabel("Five-Fold Mean Pearson r")
    axA.set_title("(A) Held-Out & External Bulk Hallmark Prediction", fontweight="bold")
    axA.legend(loc="lower right", frameon=True, framealpha=0.92, edgecolor="#CCCCCC", fontsize=5.6)
    axA.grid(True, axis="x", linestyle=":", alpha=0.35)

    # --- Panel B: Prototype Cosine vs MSigDB Gene-Set Overlap ---
    axB = fig.add_subplot(gs[0, 1])
    pair_avg = proto_df.groupby(["pathway_i", "pathway_j"], as_index=False)[["prototype_cosine", "gene_set_jaccard"]].mean()
    rho_val = spearmanr(pair_avg["gene_set_jaccard"], pair_avg["prototype_cosine"]).statistic
    axB.scatter(pair_avg["gene_set_jaccard"], pair_avg["prototype_cosine"], s=14, alpha=0.72, color=C_R2P, edgecolor="white", lw=0.3)
    # Linear trend
    sl, ic = np.polyfit(pair_avg["gene_set_jaccard"], pair_avg["prototype_cosine"], 1)
    xs = np.linspace(0, pair_avg["gene_set_jaccard"].max(), 50)
    axB.plot(xs, sl * xs + ic, color=C_TANGLE, lw=1.2)
    axB.axhline(0, color="#888888", lw=0.7, ls="--")
    axB.text(0.05, 0.94, f"190 pathway pairs\nMean fold ρ = 0.594 (avg-cos ρ = {rho_val:.3f})\nMean |cos| = 0.109 (no collapse)",
             transform=axB.transAxes, va="top", fontsize=6.1,
             bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#CCCCCC", alpha=0.9))
    axB.set_xlabel("MSigDB Hallmark Gene-Set Jaccard Overlap")
    axB.set_ylabel("Trained Prototype Cosine Similarity")
    axB.set_title("(B) Prototype Geometry Tracks Pathway Biology", fontweight="bold")
    axB.grid(True, linestyle=":", alpha=0.35)

    # --- Panel C: Region-level Relative Routing on 01CO001 (MSS) & 05CO003 (MSI-H) ---
    gsC = gs[1, :].subgridspec(2, 4, wspace=0.08, hspace=0.14)
    cases = [("01CO001", "01CO001 (MSS)"), ("05CO003", "05CO003 (MSI-H)")]
    col_titles = ["H&E Thumbnail", "EMT (region routing)", "IFN-γ Resp. (region routing)", "Hypoxia (region routing)"]
    vmax = 0.055
    sc_ref = None
    for row_i, (cid, clabel) in enumerate(cases):
        he = np.asarray(Image.open(EV_DIR / f"public_wsi_routing/{cid}_he.png"))
        npz = np.load(EV_DIR / f"public_wsi_routing/{cid}_routing.npz")
        coords = npz["coords"]
        log_ratio = npz["log_ratio"]  # (N, 3) for EMT, IFNG, Hypoxia
        slide_w, slide_h = npz["slide_dimensions"]
        # Scale coords to thumbnail space
        th_h, th_w = he.shape[:2]
        sx, sy = th_w / float(slide_w), th_h / float(slide_h)

        # Col 0: H&E
        ax0 = fig.add_subplot(gsC[row_i, 0])
        ax0.imshow(he)
        ax0.set_xticks([]); ax0.set_yticks([])
        ax0.set_ylabel(clabel, fontsize=6.8, fontweight="bold")
        for sp in ax0.spines.values():
            sp.set_visible(True); sp.set_linewidth(0.5); sp.set_color("#888888")
        if row_i == 0:
            ax0.set_title(col_titles[0], fontsize=7.0, fontweight="bold")

        # Cols 1-3: Region-level routing (display cleanly with square grid markers)
        for p_i in range(3):
            axp = fig.add_subplot(gsC[row_i, p_i + 1])
            axp.imshow(np.ones_like(he) * 255)
            sc = axp.scatter(coords[:, 0] * sx, coords[:, 1] * sy, c=log_ratio[:, p_i],
                             cmap="RdBu_r", vmin=-vmax, vmax=vmax, s=1.4, marker="s", linewidths=0)
            sc_ref = sc
            axp.set_xlim(0, th_w); axp.set_ylim(th_h, 0)
            axp.set_xticks([]); axp.set_yticks([])
            for sp in axp.spines.values():
                sp.set_visible(True); sp.set_linewidth(0.5); sp.set_color("#888888")
            if row_i == 0:
                axp.set_title(col_titles[p_i + 1], fontsize=7.0, fontweight="bold")

    # Shared colorbar for Panel C
    cax = fig.add_axes([0.925, 0.11, 0.012, 0.28])
    cb = fig.colorbar(sc_ref, cax=cax)
    cb.set_label(r"Region $\log(\alpha_{rk} / \bar{\alpha}_r)$", fontsize=6.5)
    cb.ax.tick_params(labelsize=6.0)
    fig.text(0.50, 0.448, "(C) Region-Level Relative Routing (CPTAC, fold0.pt; shared patch weight cancels; HEST-1k spatial localization negative)",
             ha="center", va="center", fontsize=7.2, fontweight="bold")

    save_fig(fig, "fig5_pathway_diagnostics")


if __name__ == "__main__":
    build_fig1_architecture()
    build_fig2_tcga_classification()
    build_fig3_tcga_tmb()
    build_fig4_cptac_tmb()
    build_fig5_pathway_diagnostics()
    print("ALL 5 FIGURES GENERATED SUCCESSFULLY.")
