#!/usr/bin/env python3
"""Generate spacious, publication-grade vector PDFs (and 300-DPI PNG previews) for all 5 revised JBHI figures."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import cv2
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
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

# Clean Nature/IEEE-TMI scientific typography & styling
plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8.0,
    "axes.titlesize": 8.8,
    "axes.titlepad": 7.0,
    "axes.labelsize": 8.0,
    "axes.linewidth": 0.75,
    "axes.edgecolor": "#333333",
    "xtick.labelsize": 7.2,
    "ytick.labelsize": 7.2,
    "xtick.color": "#333333",
    "ytick.color": "#333333",
    "legend.fontsize": 7.0,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.spines.top": False,
    "axes.spines.right": False,
})

# Refined Okabe-Ito inspired publication palette
C_R2P = "#0B5FA5"       # rich navy-blue
C_WOPW = "#4E8DC8"      # medium steel blue
C_TANGLE = "#D95F02"    # warm vermillion-orange
C_TRANSMIL = "#1B9E77"  # emerald teal
C_TITAN = "#984EA3"     # muted royal purple
C_ABMIL = "#E6AB02"     # muted gold
C_WSI = "#6BAED6"       # light slate-blue
C_SHUF = "#8C8C8C"      # neutral slate grey
C_MSS = "#2B7BBA"
C_MSIH = "#D95F02"
C_MISS = "#999999"


def save_fig(fig, stem: str):
    pdf_path = OUT_DIR / f"{stem}.pdf"
    png_path = OUT_DIR / f"{stem}.png"
    fig.savefig(pdf_path, format="pdf", bbox_inches="tight", pad_inches=0.06)
    fig.savefig(png_path, format="png", dpi=300, bbox_inches="tight", pad_inches=0.06)
    plt.close(fig)
    print(f"Saved {pdf_path.name} and {png_path.name}")


def draw_box(ax, x, y, w, h, title, subtitle="", fc="#F7FAFD", ec="#2B5B84", lw=1.05,
             title_color="#0F2942", sub_color="#3D556E", ls="-", fontsize=6.6, subsize=5.5):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.005,rounding_size=0.013",
        facecolor=fc, edgecolor=ec, linewidth=lw, linestyle=ls, zorder=3
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.68, title, ha="center", va="center",
                fontsize=fontsize, fontweight="bold", color=title_color, zorder=4, linespacing=1.15)
        ax.text(x + w / 2, y + h * 0.27, subtitle, ha="center", va="center",
                fontsize=subsize, color=sub_color, zorder=4, linespacing=1.22)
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


# =============================================================================
# FIG. 1: Pure Vector Architecture Schematic (Zero line/text collisions)
# =============================================================================
def build_fig1_architecture():
    fig, ax = plt.subplots(figsize=(8.4, 4.75))
    ax.set_xlim(0, 1.0)
    ax.set_ylim(0, 1.0)
    ax.axis("off")

    # Stage background panels with generous central routing corridor (y = 0.595 to 0.665)
    ax.add_patch(FancyBboxPatch((0.008, 0.675), 0.984, 0.312, boxstyle="round,pad=0.005,rounding_size=0.014",
                                facecolor="#F4F8FC", edgecolor="#8FB8DE", linewidth=0.95, zorder=1))
    ax.text(0.018, 0.967, "A. Hierarchical H&E WSI Backbone (Shared in Pretraining & Image-Only Downstream Inference)",
            fontsize=7.6, fontweight="bold", color="#0B4F8A", va="center", zorder=2)

    ax.add_patch(FancyBboxPatch((0.008, 0.016), 0.680, 0.568, boxstyle="round,pad=0.005,rounding_size=0.014",
                                facecolor="#FFFBF6", edgecolor="#E0A56E", linewidth=0.95, linestyle="--", zorder=1))
    ax.text(0.018, 0.563, "B. Pretraining-Only Bulk-RNA Supervision (Fold-Local; Discarded Before Inference)",
            fontsize=7.4, fontweight="bold", color="#A84300", va="center", zorder=2)

    ax.add_patch(FancyBboxPatch((0.708, 0.016), 0.284, 0.568, boxstyle="round,pad=0.005,rounding_size=0.014",
                                facecolor="#F3FAF6", edgecolor="#5BB588", linewidth=1.0, zorder=1))
    ax.text(0.720, 0.563, "C. Image-Only Downstream", fontsize=7.4, fontweight="bold", color="#0B6E4F", va="center", zorder=2)

    # --- ROW A: H&E Backbone ---
    yA, hA = 0.706, 0.228
    draw_box(ax, 0.018, yA, 0.125, hA, "Frozen UNI2-h", "20x 224-px tiles\n1,536-d patch feats", fc="#EBF3FB", ec="#1F4E79")
    draw_box(ax, 0.165, yA, 0.145, hA, "Patch Projection\n+ 4-Band Fourier", "MLP (1536→512→256)\n+ local coords (Eq. 1)", fc="#EBF3FB", ec="#1F4E79")
    draw_box(ax, 0.332, yA, 0.155, hA, "Spatial Region\nGrouping (8×8)", "3,584-px bins (~0.90 mm)\nWithin-region gated attn", fc="#DFEEFC", ec="#0B5FA5")
    draw_box(ax, 0.509, yA, 0.175, hA, "Within-Slide 4-Head\nRelPos Self-Attention", "Per-slide region tokens $u_{ir}$\nRelative $(\\Delta x, \\Delta y, d)$ bias", fc="#DFEEFC", ec="#0B5FA5")
    draw_box(ax, 0.706, yA, 0.135, hA, "Region→Slide\nGated Pooling", "Multi-WSI patient bag\n256-d embedding $e_i$", fc="#D3E8FA", ec="#084B82")
    draw_box(ax, 0.862, yA, 0.120, hA, "Slide Proj", "Linear→128-d\nL2-norm (pretrain)", fc="#F2ECFA", ec="#704B9C", ls="--")

    draw_arrow(ax, 0.145, yA + hA / 2, 0.163, yA + hA / 2, "#1F4E79")
    draw_arrow(ax, 0.312, yA + hA / 2, 0.330, yA + hA / 2, "#1F4E79")
    draw_arrow(ax, 0.489, yA + hA / 2, 0.507, yA + hA / 2, "#0B5FA5")
    draw_arrow(ax, 0.686, yA + hA / 2, 0.704, yA + hA / 2, "#0B5FA5")
    draw_arrow(ax, 0.843, yA + hA / 2, 0.860, yA + hA / 2, "#704B9C", ls="--")

    # --- ROW B: Bulk-RNA Supervision ---
    draw_box(ax, 0.018, 0.160, 0.150, 0.275, "Matched Bulk RNA\nFold-Local Z-Score",
             "log2 HiSeqV2 (20,530 genes)\nFit ONLY on inner-train\n(outer test excluded)",
             fc="#FFF1E2", ec="#C85A00", title_color="#7A3100", sub_color="#5C3D2E")

    draw_box(ax, 0.194, 0.350, 0.138, 0.178, "1,024 HVGs\n→ RNA MLP",
             "Inner-train VST HVGs\n1024→512→128, L2-norm",
             fc="#FDE9D6", ec="#C85A00", title_color="#7A3100")
    draw_box(ax, 0.356, 0.350, 0.292, 0.178, "Global Slide–RNA Alignment ($\\mathcal{L}_{\\mathrm{global}}$)",
             "Symmetric InfoNCE ($\\tau = 0.1$, $B = 4$)\nAligns 128-d slide_proj with 128-d RNA embed",
             fc="#F4ECFF", ec="#704B9C", title_color="#4A235A")

    draw_box(ax, 0.194, 0.042, 0.138, 0.212, "Hallmark-20 Targets\n(All Measured Genes)",
             "Mean z-score per set\n96.2% mean coverage\n(NOT limited to HVGs)",
             fc="#E8F6EE", ec="#1B8A5A", title_color="#0F5132", sub_color="#1D4E38")
    draw_box(ax, 0.356, 0.042, 0.292, 0.212, "Region-to-Pathway Readout (Eq. 2)",
             "20 prototypes $p_k \\in \\mathbb{R}^{256}$; $\\alpha_{irk} = \\mathrm{softmax}(q_{ir}^T p_k / \\sqrt{d})$\n$\\hat{y}_{ik} = p_k^T \\sum \\alpha_{irk} u_{ir} + b_k$  |  $0.1\\,\\mathcal{L}_{\\mathrm{pw}} + 0.01\\,\\mathcal{L}_{\\mathrm{orth}}$",
             fc="#E8F6EE", ec="#1B8A5A", title_color="#0F5132", sub_color="#1D4E38")

    draw_arrow(ax, 0.170, 0.355, 0.192, 0.435, "#C85A00")
    draw_arrow(ax, 0.170, 0.230, 0.192, 0.148, "#1B8A5A")
    draw_arrow(ax, 0.334, 0.439, 0.354, 0.439, "#C85A00")
    draw_arrow(ax, 0.334, 0.148, 0.354, 0.148, "#1B8A5A")

    # Clean, well-separated routing lines in the corridor (y = 0.610 and y = 0.648)
    # 1. Slide Proj -> Global Alignment (upper corridor y = 0.648)
    ax.plot([0.922, 0.922, 0.502], [yA - 0.005, 0.648, 0.648], color="#704B9C", lw=1.1, ls="--", zorder=4)
    draw_arrow(ax, 0.502, 0.648, 0.502, 0.531, "#704B9C", ls="--")

    # 2. Region tokens u_ir -> Region-to-Pathway (lower corridor y = 0.612, right side x = 0.671)
    ax.plot([0.596, 0.596, 0.671, 0.671], [yA - 0.005, 0.612, 0.612, 0.148], color="#1B8A5A", lw=1.1, ls="--", zorder=4)
    draw_arrow(ax, 0.671, 0.148, 0.651, 0.148, "#1B8A5A", ls="--")
    ax.text(0.671, 0.435, "$u_{ir}$", fontsize=6.4, color="#1B8A5A", fontweight="bold", ha="center", va="center",
            bbox=dict(boxstyle="round,pad=0.14", fc="#FFFBF6", ec="none"), zorder=6)

    # Joint loss pill cleanly between Global and Pathway boxes
    ax.text(0.502, 0.301, "$\\mathcal{L}_{\\mathrm{pre}} = \\mathcal{L}_{\\mathrm{global}} + 0.1\\,\\mathcal{L}_{\\mathrm{pw}} + 0.01\\,\\mathcal{L}_{\\mathrm{orth}}$  (40 ep, AdamW $10^{-4}$)",
            ha="center", va="center", fontsize=6.1, fontweight="bold", color="#4A235A",
            bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="#B8A9C9", lw=0.75), zorder=6)

    # --- ROW C: Downstream Image-Only ---
    draw_box(ax, 0.724, 0.338, 0.252, 0.190, "Transfer Visual Trunk\n(Discard RNA & Pathway Heads)",
             "Keep patch→region→slide weights\nDrop RNA MLP, slide_proj, $p_k$",
             fc="#E4F6EC", ec="#0B6E4F", title_color="#074F38")
    draw_box(ax, 0.724, 0.042, 0.252, 0.228, "Task Head Fine-Tuning\n& Zero-Shot Transfer",
             "LayerNorm → Dropout → Linear\nFull trunk + head ($\\mathrm{lr} = 5\\times 10^{-5}$)\nMSI | Continuous TMB | 6 Genes\nCPTAC, PAIP 2020, SurGen",
             fc="#D6F0E2", ec="#0B6E4F", title_color="#074F38")

    # 3. Patient embedding e_i -> Downstream C (solid thick green arrow + crisp white capsule label)
    draw_arrow(ax, 0.774, yA - 0.005, 0.774, 0.531, "#0B6E4F", lw=1.6)
    ax.text(0.848, 0.614, "256-d $e_i$ (H&E only)", fontsize=6.0, color="#0B6E4F", fontweight="bold",
            ha="center", va="center", bbox=dict(boxstyle="round,pad=0.18", fc="#FFFFFF", ec="#8EC9AC", lw=0.7), zorder=7)
    draw_arrow(ax, 0.850, 0.336, 0.850, 0.273, "#0B6E4F", lw=1.35)

    save_fig(fig, "fig1_architecture")


# =============================================================================
# FIG. 2: TCGA Classification — Spacious ROC + Cleveland Point-Error Six-Gene Plot
# =============================================================================
def build_fig2_tcga_classification():
    fig, (axA, axB) = plt.subplots(1, 2, figsize=(8.0, 3.65), gridspec_kw={"width_ratios": [1.0, 1.38]})
    plt.subplots_adjust(wspace=0.25)

    fpr_grid = np.linspace(0, 1, 201)

    def load_msi_folds(df, pcol, ycol):
        tprs, aucs = [], []
        for _, g in df.groupby("fold"):
            fpr, tpr, _ = roc_curve(g[ycol].astype(int), g[pcol].astype(float))
            tprs.append(np.interp(fpr_grid, fpr, tpr))
            tprs[-1][0] = 0.0
            aucs.append(roc_auc_score(g[ycol].astype(int), g[pcol].astype(float)))
        return np.mean(tprs, axis=0), np.std(tprs, axis=0, ddof=1), float(np.mean(aucs)), float(np.std(aucs, ddof=1))

    def read_fold_files(pattern_dir, prefix="msi_mantis_fold"):
        return pd.concat([pd.read_csv(pattern_dir / f"{prefix}{f}_predictions.csv") for f in range(5)], ignore_index=True)

    r2p_df = read_fold_files(EV_DIR / "foldlocal_verified/r2p_foldlocal/fold_outputs")
    tan_df = read_fold_files(EV_DIR / "foldlocal_verified/tangle_official_foldlocal/fold_outputs")
    abm_df = read_fold_files(EV_DIR / "foldlocal_verified/abmil/fold_outputs")
    wsi_df = read_fold_files(EV_DIR / "foldlocal_verified/wsi_only_matched/fold_outputs")
    tm_msi = pd.read_csv(REV_DIR / "wave3/W3_5/transmil_tcga_20261215_attempt2/predictions.csv")
    tm_msi = tm_msi[tm_msi["task"] == "msi_mantis"].copy()
    tit_msi = pd.read_csv(EV_DIR / "titan_public/evaluation_20261009/titan_oof_predictions.csv")
    tit_msi = tit_msi[tit_msi["task"].str.contains("msi", case=False)].copy()

    def get_pcol(d):
        for c in ["prob", "y_prob", "pred_prob", "score", "prediction", "pred", "probability"]:
            if c in d.columns and d[c].notna().any():
                return c
        return [c for c in d.columns if "prob" in c.lower() or "pred" in c.lower()][0]

    def get_ycol(d):
        for c in ["y_true", "truth", "label", "target", "y"]:
            if c in d.columns:
                return c
        return [c for c in d.columns if "true" in c.lower() or "label" in c.lower()][0]

    roc_specs = [
        ("R2P-MIL", r2p_df, C_R2P, "-", 2.1, 10),
        ("TANGLE", tan_df, C_TANGLE, "-", 1.35, 8),
        ("TransMIL", tm_msi, C_TRANSMIL, "--", 1.25, 7),
        ("TITAN (probe)", tit_msi, C_TITAN, "-.", 1.25, 6),
        ("ABMIL", abm_df, C_ABMIL, ":", 1.30, 5),
        ("WSI-only", wsi_df, C_WSI, "--", 1.20, 4),
    ]
    for label, df, color, ls, lw, zo in roc_specs:
        mean_tpr, sd_tpr, m_auc, s_auc = load_msi_folds(df, get_pcol(df), get_ycol(df))
        axA.plot(fpr_grid, mean_tpr, color=color, linestyle=ls, linewidth=lw, zorder=zo,
                 label=f"{label}  ({m_auc:.3f} ± {s_auc:.3f})")
        if label == "R2P-MIL":
            axA.fill_between(fpr_grid, np.clip(mean_tpr - sd_tpr, 0, 1), np.clip(mean_tpr + sd_tpr, 0, 1),
                             color=color, alpha=0.13, zorder=2)

    axA.plot([0, 1], [0, 1], color="#AAAAAA", linestyle="--", lw=0.8, zorder=1)
    axA.set_xlabel("False Positive Rate")
    axA.set_ylabel("True Positive Rate")
    axA.set_title("(A) TCGA MSI-H Classification (5-Fold Mean ROC)", fontweight="bold")
    axA.legend(loc="lower right", frameon=True, framealpha=0.95, edgecolor="#DDDDDD", fontsize=6.5)
    axA.set_xlim(-0.02, 1.02)
    axA.set_ylim(-0.02, 1.02)
    axA.grid(True, linestyle=":", color="#CCCCCC", alpha=0.5)

    # --- Panel B: Airy Cleveland Point-Error Plot across 6 Genes (replaces crowded 36-bar picket fence) ---
    genes = ["APC", "BRAF", "KRAS", "PIK3CA", "SMAD4", "TP53"]
    mut_sum = pd.read_csv(EV_DIR / "extension_verified/verified_extension/mutation_summary.csv")
    tit_6g = pd.read_csv(REV_DIR / "wave1_local_stats/1A_5_titan_six_genes/metrics.csv")
    tm_sum = json.loads((REV_DIR / "wave3/W3_5/transmil_tcga_20261215_attempt2/summary.json").read_text())["fold_averaged"]
    tm_map = {r["task"].replace("mutation_", "").upper(): (r["fold_mean"], r["fold_sd"])
              for r in tm_sum if r["task"].startswith("mutation_")}

    def lookup_mut(meth_sub, gene):
        sub = mut_sum[
            mut_sum["method"].str.contains(meth_sub, case=False)
            & mut_sum["task"].str.contains(gene, case=False)
            & mut_sum["metric"].str.contains("auc", case=False)
        ]
        return float(sub["mean"].iloc[0]), float(sub["std"].iloc[0])

    methods_b = [
        ("R2P-MIL", C_R2P, "o", 4.6, 1.10, 10, lambda g: lookup_mut("R2P", g)),
        ("TANGLE", C_TANGLE, "s", 3.6, 0.85, 8, lambda g: lookup_mut("TANGLE", g)),
        ("TransMIL", C_TRANSMIL, "^", 3.8, 0.80, 7, lambda g: tm_map[g]),
        ("TITAN (probe)", C_TITAN, "D", 3.7, 0.85, 9, lambda g: (
            float(tit_6g[tit_6g["gene"].str.upper() == g]["fold_mean_auc"].iloc[0]),
            float(tit_6g[tit_6g["gene"].str.upper() == g]["fold_auc_sample_sd"].iloc[0]),
        )),
        ("ABMIL", C_ABMIL, "v", 3.6, 0.78, 5, lambda g: lookup_mut("ABMIL", g)),
        ("WSI-only", C_WSI, "P", 3.7, 0.78, 6, lambda g: lookup_mut("WSI", g)),
    ]

    x = np.arange(len(genes))
    for gi in range(len(genes)):
        if gi % 2 == 1:
            axB.axvspan(gi - 0.44, gi + 0.44, color="#F3F5F8", zorder=0)

    offsets = np.linspace(-0.28, 0.28, len(methods_b))
    for (mname, col, mk, ms, elw, zo, fn), off in zip(methods_b, offsets):
        vals = [fn(g)[0] for g in genes]
        sds = [fn(g)[1] for g in genes]
        axB.errorbar(
            x + off, vals, yerr=sds, fmt=mk, color=col,
            markersize=ms, markeredgecolor="white", markeredgewidth=0.5,
            elinewidth=elw, capsize=1.35, alpha=0.95 if mname == "R2P-MIL" else 0.88,
            zorder=zo, label=mname
        )

    axB.axhline(0.5, color="#888888", linestyle="--", linewidth=0.85, zorder=1)
    axB.set_xticks(x)
    axB.set_xticklabels(genes, fontweight="bold")
    axB.set_ylabel("Five-Fold Mean AUROC (± SD)")
    axB.set_xlim(-0.52, len(genes) - 0.48)
    axB.set_ylim(0.38, 0.96)
    axB.set_title("(B) TCGA Six-Gene Mutation Panel", fontweight="bold", pad=22)
    axB.legend(loc="upper center", bbox_to_anchor=(0.5, 1.09), ncol=3, frameon=False,
               fontsize=6.4, handletextpad=0.35, columnspacing=1.0, markerscale=0.95)
    axB.grid(True, axis="y", linestyle=":", color="#CCCCCC", alpha=0.55)

    save_fig(fig, "fig2_tcga_classification")


# =============================================================================
# FIG. 3: Nature/TMI-Grade Mechanism, 3-Seed Stability & Dual-Axis Data Efficiency
# =============================================================================
def build_fig3_mechanisms_and_stability():
    seeds = pd.read_csv(REV_DIR / "wave4/seed_summary_20261216_attempt1/per_seed.csv")

    fig = plt.figure(figsize=(9.8, 3.85))
    gs_outer = GridSpec(1, 3, width_ratios=[1.15, 1.18, 1.48], wspace=0.58)
    gs_c = gs_outer[0, 2].subgridspec(1, 2, wspace=0.18)

    # --- Panel A: 3-Seed Retraining Stability (clean vertical seed separation + hollow mean diamond) ---
    axA = fig.add_subplot(gs_outer[0, 0])
    order_a = [
        ("abmil", "ABMIL", C_ABMIL),
        ("wsi_only", "WSI-only", C_WSI),
        ("tangle", "TANGLE", C_TANGLE),
        ("w_o_pathway", "w/o Pathway", C_WOPW),
        ("r2p_mil", "R2P-MIL", C_R2P),
    ]
    y_a = np.arange(len(order_a)) * 1.28
    seed_specs = [(20260715, "o", -0.24, "Seed 715"),
                  (20260716, "s", 0.0, "Seed 716"),
                  (20260717, "^", +0.24, "Seed 717")]
    for idx, (mkey, mlbl, col) in enumerate(order_a):
        yc = y_a[idx]
        if idx % 2 == 1:
            axA.axhspan(yc - 0.56, yc + 0.56, color="#F7F8FA", zorder=0)
        sub = seeds[(seeds["method"] == mkey) & (seeds["task"] == "msi_mantis") & (seeds["metric"] == "auc")]
        vals = sub["fold_mean"].values
        mu = float(np.mean(vals))
        lo_v, hi_v = float(np.min(vals)), float(np.max(vals))
        # Subtle min-to-max range line (cleaner than n=3 SD bar)
        axA.hlines(yc, lo_v, hi_v, color=col, lw=1.0, alpha=0.45, zorder=2)
        for s_id, mk, dy, _ in seed_specs:
            v = float(sub[sub["seed"] == s_id]["fold_mean"].iloc[0])
            axA.scatter(v, yc + dy, s=17, color=col, alpha=0.78, marker=mk,
                        edgecolor="white", lw=0.35, zorder=4)
        # Hollow bold diamond for 3-seed mean
        axA.scatter(mu, yc, s=36, facecolors="white", edgecolors=col, lw=1.5, marker="D", zorder=6)
        axA.text(hi_v + 0.007, yc, f"{mu:.3f}", va="center", ha="left",
                 fontsize=6.5, fontweight="bold" if mkey == "r2p_mil" else "normal", color="#222222")

    axA.set_yticks(y_a)
    axA.set_yticklabels([x[1] for x in order_a], fontweight="bold", fontsize=7.2)
    axA.set_xlim(0.74, 0.935)
    axA.set_ylim(-0.75, y_a[-1] + 0.75)
    axA.set_xlabel("TCGA 5-Fold MSI AUROC")
    axA.set_title("(A) 3-Seed Retraining Stability", fontweight="bold", pad=26)
    axA.grid(True, axis="x", linestyle=":", color="#D5D5D5", alpha=0.6)
    h_a = [
        Line2D([0], [0], marker="D", color="none", markerfacecolor="white", markeredgecolor="#333333",
               markeredgewidth=1.2, markersize=4.5, label="Mean"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#666666", markersize=3.8, label="715"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="#666666", markersize=3.6, label="716"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor="#666666", markersize=4.0, label="717"),
    ]
    axA.legend(handles=h_a, loc="upper center", bbox_to_anchor=(0.48, 1.12), ncol=4, frameon=False,
               fontsize=5.8, handletextpad=0.18, columnspacing=0.55)

    # --- Panel B: 2x2 Architecture x Schedule (unified 2-color: Blue=R2P sched, Orange=TANGLE sched; Solid=TCGA, Dashed=CPTAC) ---
    axB = fig.add_subplot(gs_outer[0, 1])
    xs = [0, 1]
    col_r2p_s = "#1764A0"
    col_tan_s = "#C76B18"
    axB.plot(xs, [0.820, 0.887], "-o", color=col_r2p_s, lw=1.8, markersize=4.6, markeredgecolor="white",
             markeredgewidth=0.5, zorder=5)
    axB.plot(xs, [0.877, 0.897], "--o", color=col_r2p_s, lw=1.45, markersize=4.4, markeredgecolor="white",
             markeredgewidth=0.5, alpha=0.85, zorder=4)
    axB.plot(xs, [0.856, 0.870], "-s", color=col_tan_s, lw=1.7, markersize=4.4, markeredgecolor="white",
             markeredgewidth=0.5, zorder=5)
    axB.plot(xs, [0.901, 0.923], "--s", color=col_tan_s, lw=1.45, markersize=4.2, markeredgecolor="white",
             markeredgewidth=0.5, alpha=0.85, zorder=4)

    pill = dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85)
    axB.text(-0.07, 0.820, "0.820", ha="right", va="center", fontsize=6.5, color=col_r2p_s, fontweight="bold", bbox=pill)
    axB.text(1.07, 0.883, "0.887 (+0.067)", ha="left", va="center", fontsize=6.3, color=col_r2p_s, fontweight="bold", bbox=pill)
    axB.text(-0.07, 0.877, "0.877", ha="right", va="center", fontsize=6.5, color=col_r2p_s, bbox=pill)
    axB.text(1.07, 0.901, "0.897 (+0.020)", ha="left", va="center", fontsize=6.2, color=col_r2p_s, bbox=pill)
    axB.text(-0.07, 0.856, "0.856", ha="right", va="center", fontsize=6.5, color=col_tan_s, bbox=pill)
    axB.text(1.07, 0.866, "0.870 (+0.014)", ha="left", va="center", fontsize=6.2, color=col_tan_s, bbox=pill)
    axB.text(-0.07, 0.901, "0.901", ha="right", va="center", fontsize=6.5, color=col_tan_s, bbox=pill)
    axB.text(1.07, 0.923, "0.923 (+0.022)", ha="left", va="center", fontsize=6.2, color=col_tan_s, bbox=pill)

    axB.set_xticks(xs)
    axB.set_xticklabels(["Flat ABMIL", "R2P Region"], fontweight="bold", fontsize=7.2)
    axB.set_xlim(-0.38, 1.72)
    axB.set_ylim(0.805, 0.942)
    axB.set_ylabel("MSI AUROC")
    axB.set_title("(B) 2×2 Architecture × Schedule", fontweight="bold", pad=26)
    h_b = [
        Line2D([0], [0], color=col_r2p_s, lw=1.7, label="R2P sched."),
        Line2D([0], [0], color=col_tan_s, lw=1.7, label="TANGLE sched."),
        Line2D([0], [0], color="#444444", lw=1.4, ls="-", label="TCGA"),
        Line2D([0], [0], color="#444444", lw=1.4, ls="--", label="CPTAC"),
    ]
    axB.legend(handles=h_b, loc="upper center", bbox_to_anchor=(0.48, 1.135), ncol=2, frameon=False,
               fontsize=5.8, handletextpad=0.3, columnspacing=0.75)
    axB.grid(True, axis="y", linestyle=":", color="#D5D5D5", alpha=0.6)

    # --- Panel C: Split Dual-Axis Data Efficiency (Left = MSI AUROC, Right = TMB Pearson r) ---
    eff_items = [
        ("ABMIL (all-label)", 0.818, 0.484, C_ABMIL),
        ("WSI-only (all-label)", 0.840, 0.502, C_WSI),
        ("TransMIL (all-label)", 0.854, 0.576, C_TRANSMIL),
        ("R2P-MIL (paired)", 0.887, 0.619, C_R2P),
        ("R2P-MIL (PT+all FT)", 0.883, 0.652, "#073B6B"),
    ]
    y_c = np.arange(len(eff_items)) * 1.25

    axC1 = fig.add_subplot(gs_c[0, 0])
    axC2 = fig.add_subplot(gs_c[0, 1])
    for i, (lbl, msi_v, tmb_v, col) in enumerate(eff_items):
        yc = y_c[i]
        if i % 2 == 1:
            axC1.axhspan(yc - 0.54, yc + 0.54, color="#F7F8FA", zorder=0)
            axC2.axhspan(yc - 0.54, yc + 0.54, color="#F7F8FA", zorder=0)
        axC1.hlines(yc, 0.78, msi_v, color=col, lw=1.6, alpha=0.8, zorder=3)
        axC1.scatter(msi_v, yc, s=26, color=col, edgecolor="white", lw=0.5, zorder=5)
        axC1.text(msi_v + 0.006, yc, f"{msi_v:.3f}", va="center", fontsize=6.3,
                  fontweight="bold" if i >= 3 else "normal", color="#222222")

        axC2.hlines(yc, 0.45, tmb_v, color=col, lw=1.6, alpha=0.8, zorder=3)
        axC2.scatter(tmb_v, yc, s=24, color=col, edgecolor="white", lw=0.5, marker="s", zorder=5)
        axC2.text(tmb_v + 0.009, yc, f"{tmb_v:.3f}", va="center", fontsize=6.3,
                  fontweight="bold" if i >= 3 else "normal", color="#222222")

    axC1.set_yticks(y_c)
    axC1.set_yticklabels(["ABMIL\n(all-label)", "WSI-only\n(all-label)", "TransMIL\n(all-label)", "R2P-MIL\n(paired)", "R2P-MIL\n(PT+all FT)"], fontsize=6.4, fontweight="bold")
    axC1.set_xlim(0.78, 0.935)
    axC1.set_ylim(-0.72, y_c[-1] + 0.72)
    axC1.set_xlabel("MSI AUROC")
    axC1.set_title("(C) All-Label Data Efficiency", fontweight="bold", pad=26, loc="left")
    axC1.grid(True, axis="x", linestyle=":", color="#D5D5D5", alpha=0.6)

    axC2.set_yticks(y_c)
    axC2.set_yticklabels([])
    axC2.set_xlim(0.45, 0.715)
    axC2.set_ylim(-0.72, y_c[-1] + 0.72)
    axC2.set_xlabel("TMB Pearson r")
    axC2.grid(True, axis="x", linestyle=":", color="#D5D5D5", alpha=0.6)

    save_fig(fig, "fig3_mechanisms_and_stability")


# =============================================================================
# FIG. 4: Unified 2x3 Panoramic Continuous-TMB Diagnostics (TCGA + CPTAC)
# =============================================================================
def build_fig4_tmb_diagnostics():
    tcga_df = pd.read_csv(REV_DIR / "wave1_local_stats/1A_7_figure_support_foldlocal_verified/fig3_tcga_tmb_scatter_data.csv")
    cptac_df = pd.read_csv(REV_DIR / "wave1_local_stats/1A_7_figure_support_foldlocal_verified/fig4_cptac_tmb_scatter_data.csv")
    cb = pd.read_csv(EV_DIR / "cptac_binary_comparator_eval_20261013/predictions_patient_average.csv")
    msi_c = cb[cb["endpoint"] == "MSI"][["patient_id", "y_true"]].drop_duplicates().rename(columns={"patient_id": "case_id", "y_true": "msi_mantis"})
    cptac_df = cptac_df.merge(msi_c, on="case_id", how="left")

    tmb_sub = pd.read_csv(REV_DIR / "wave1_local_stats/1A_2_tmb_diagnostics_foldlocal_verified/metrics.csv")
    pb = pd.read_csv(REV_DIR / "wave1_local_stats/1A_1_paired_bootstrap_fold_averaged_vectorized/paired_bootstrap_summary.csv")
    pb_main = pd.read_csv(EV_DIR / "foldlocal_verified/verified_comparisons/continuous_paired_bootstrap.csv")
    cpb = pd.read_csv(EV_DIR / "foldlocal_verified/verified_comparisons/cptac_paired_bootstrap.csv")

    fig = plt.figure(figsize=(8.6, 5.55))
    gs = GridSpec(2, 3, width_ratios=[1.0, 1.0, 1.32], height_ratios=[1.08, 1.0], hspace=0.40, wspace=0.48)

    tmb10_log = np.log1p(10.0)  # ~2.398

    def plot_scatter(ax, df_all, cohort_key, meth, title_str, show_ylabel):
        sub = df_all[df_all["method"] == meth].copy()
        mss = sub[sub["msi_mantis"] == 0]
        msih = sub[sub["msi_mantis"] == 1]
        miss = sub[sub["msi_mantis"].isna()]

        ax.axvline(tmb10_log, color="#B0B0B0", linestyle=":", lw=0.95, zorder=1)
        ax.plot([-0.2, 6.2], [-0.2, 6.2], color="#999999", linestyle="--", lw=0.85, zorder=1)
        ax.scatter(mss["y_true_log1p"], mss["pred_log1p"], s=15, alpha=0.62, color=C_MSS, marker="o", lw=0, zorder=3)
        ax.scatter(msih["y_true_log1p"], msih["pred_log1p"], s=22, alpha=0.88, color=C_MSIH, marker="^", lw=0.35, edgecolor="white", zorder=4)
        if len(miss):
            ax.scatter(miss["y_true_log1p"], miss["pred_log1p"], s=16, alpha=0.75, color=C_MISS, marker="s", lw=0, zorder=3)

        slope, intercept = np.polyfit(sub["y_true_log1p"], sub["pred_log1p"], 1)
        xs = np.linspace(0, 6.0, 50)
        ax.plot(xs, slope * xs + intercept, color="#1F1F1F", lw=1.25, zorder=5)

        r_all = tmb_sub[(tmb_sub["cohort"] == cohort_key) & (tmb_sub["method"] == meth) & (tmb_sub["subgroup"] == "ALL") & (tmb_sub["metric"] == "Pearson_r")]["estimate"].iloc[0]
        r_mss = tmb_sub[(tmb_sub["cohort"] == cohort_key) & (tmb_sub["method"] == meth) & (tmb_sub["subgroup"] == "MSS") & (tmb_sub["metric"] == "Pearson_r")]["estimate"].iloc[0]
        rmse_all = tmb_sub[(tmb_sub["cohort"] == cohort_key) & (tmb_sub["method"] == meth) & (tmb_sub["subgroup"] == "ALL") & (tmb_sub["metric"] == "RMSE_log1p")]["estimate"].iloc[0]

        ax.text(0.04, 0.95, f"All: r = {r_all:.3f}, RMSE = {rmse_all:.3f}\nMSS only: r = {r_mss:.3f}",
                transform=ax.transAxes, va="top", fontsize=6.4,
                bbox=dict(boxstyle="round,pad=0.24", fc="white", ec="#D5D5D5", alpha=0.92), zorder=6)
        ax.text(tmb10_log + 0.10, 4.75, "TMB=10", fontsize=5.7, color="#777777", rotation=90, va="top")
        ax.set_xlim(-0.2, 6.2); ax.set_ylim(-0.2, 6.2)
        ax.set_xlabel("Observed log(1 + TMB)")
        if show_ylabel:
            ax.set_ylabel("Predicted log(1 + TMB)")
        ax.set_title(title_str, fontweight="bold")
        ax.grid(True, linestyle=":", color="#D5D5D5", alpha=0.5)

    # Top row: TCGA
    plot_scatter(fig.add_subplot(gs[0, 0]), tcga_df, "TCGA", "R2P-MIL", "(A) TCGA: R2P-MIL (n = 328)", True)
    plot_scatter(fig.add_subplot(gs[0, 1]), tcga_df, "TCGA", "WSI-only", "(B) TCGA: WSI-only (n = 328)", False)

    # Top right: TCGA paired forest plot
    axC = fig.add_subplot(gs[0, 2])
    pb_tmb = pb[pb["task"] == "tmb_continuous"].copy()
    comps_tcga = ["WSI-only", "ABMIL", "TANGLE", "Shuffled RNA", "w/o Pathway"]
    metrics_tcga = [("Pearson_r", "pearson_delta", "Δr", C_R2P),
                    ("Spearman_rho", "spearman_delta", "Δρ", C_TRANSMIL),
                    ("RMSE_log1p", "rmse_benefit", "RMSE red.", C_TANGLE)]
    y_t = np.arange(len(comps_tcga))
    for i in range(len(comps_tcga)):
        if i % 2 == 1:
            axC.axhspan(i - 0.45, i + 0.45, color="#F4F6F9", zorder=0)
    for (mkey, main_key, mlabel, mcol), off in zip(metrics_tcga, [-0.24, 0.0, 0.24]):
        pts, los, his = [], [], []
        for c in comps_tcga:
            if c in ["ABMIL", "TANGLE"]:
                row = pb_main[(pb_main["comparator"] == c) & (pb_main["metric"] == main_key)].iloc[0]
                pt, lo, hi = float(row["estimate"]), float(row["ci95_low"]), float(row["ci95_high"])
            else:
                row = pb_tmb[(pb_tmb["comparator"].str.lower() == c.lower()) & (pb_tmb["metric"] == mkey)].iloc[0]
                sign = -1.0 if "rmse" in mkey.lower() else 1.0
                pt = sign * float(row["foldavg_delta"])
                lo = sign * float(row["foldavg_delta_ci95_high"] if sign < 0 else row["foldavg_delta_ci95_low"])
                hi = sign * float(row["foldavg_delta_ci95_low"] if sign < 0 else row["foldavg_delta_ci95_high"])
            pts.append(pt); los.append(pt - lo); his.append(hi - pt)
        axC.errorbar(pts, y_t + off, xerr=[los, his], fmt="o", markersize=3.8, capsize=2.0,
                     color=mcol, elinewidth=1.1, zorder=4)
    axC.axvline(0.0, color="#444444", linestyle="--", lw=0.85, zorder=2)
    axC.set_yticks(y_t); axC.set_yticklabels([f"vs. {c}" for c in comps_tcga], fontsize=6.9)
    axC.set_xlabel("Fold-Avg Paired Δ (95% CI)")
    axC.set_title("(C) TCGA Paired TMB Differences", fontweight="bold")
    axC.grid(True, axis="x", linestyle=":", color="#D5D5D5", alpha=0.55)

    # Bottom row: CPTAC
    plot_scatter(fig.add_subplot(gs[1, 0]), cptac_df, "CPTAC-COAD", "R2P-MIL", "(D) CPTAC: R2P-MIL (n = 106)", True)
    plot_scatter(fig.add_subplot(gs[1, 1]), cptac_df, "CPTAC-COAD", "WSI-only", "(E) CPTAC: WSI-only (n = 106)", False)

    # Bottom right: CPTAC paired forest plot
    axF = fig.add_subplot(gs[1, 2])
    comps_cp = ["WSI-only", "ABMIL", "TANGLE"]
    metrics_cp = [("pearson_delta", "Δr", C_R2P), ("spearman_delta", "Δρ", C_TRANSMIL), ("rmse_benefit", "RMSE red.", C_TANGLE)]
    y_c = np.arange(len(comps_cp))
    for i in range(len(comps_cp)):
        if i % 2 == 1:
            axF.axhspan(i - 0.45, i + 0.45, color="#F4F6F9", zorder=0)
    for (mkey, mlabel, mcol), off in zip(metrics_cp, [-0.22, 0.0, 0.22]):
        for ci_idx, comp in enumerate(comps_cp):
            r = cpb[(cpb["comparator"] == comp) & (cpb["metric"] == mkey)].iloc[0]
            pt, lo, hi = float(r["estimate"]), float(r["ci95_low"]), float(r["ci95_high"])
            alo, ahi = float(r["familywise_ci95_low"]), float(r["familywise_ci95_high"])
            axF.plot([alo, ahi], [y_c[ci_idx] + off, y_c[ci_idx] + off], color=mcol, lw=3.6, alpha=0.24, solid_capstyle="round", zorder=3)
            axF.errorbar([pt], [y_c[ci_idx] + off], xerr=[[pt - lo], [hi - pt]], fmt="o", markersize=4.0,
                         capsize=2.1, color=mcol, elinewidth=1.15, zorder=5)
    axF.axvline(0.0, color="#444444", linestyle="--", lw=0.85, zorder=2)
    axF.set_yticks(y_c); axF.set_yticklabels([f"vs. {c}" for c in comps_cp], fontsize=7.1)
    axF.set_xlabel("Paired Δ (95% CI; pale = adj.)")
    axF.set_title("(F) CPTAC Paired TMB Differences", fontweight="bold")
    axF.grid(True, axis="x", linestyle=":", color="#D5D5D5", alpha=0.55)

    # Clean unified top figure legends (zero clutter inside subplots!)
    scatter_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=C_MSS, markersize=5.5, label="MSS"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor=C_MSIH, markeredgecolor="white", markersize=6.5, label="MSI-H"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=C_MISS, markersize=5.0, label="MSI NA"),
        Line2D([0], [0], color="#1F1F1F", lw=1.2, label="Linear fit"),
        Line2D([0], [0], color="#999999", lw=0.9, ls="--", label="Identity"),
    ]
    forest_handles = [
        Line2D([0], [0], marker="o", color=C_R2P, lw=1.2, markersize=4.5, label="Pearson Δr"),
        Line2D([0], [0], marker="o", color=C_TRANSMIL, lw=1.2, markersize=4.5, label="Spearman Δρ"),
        Line2D([0], [0], marker="o", color=C_TANGLE, lw=1.2, markersize=4.5, label="RMSE reduction"),
    ]
    fig.legend(handles=scatter_handles, loc="upper left", bbox_to_anchor=(0.07, 0.99), ncol=5,
               frameon=False, fontsize=7.0, handletextpad=0.35, columnspacing=1.1)
    fig.legend(handles=forest_handles, loc="upper right", bbox_to_anchor=(0.96, 0.99), ncol=3,
               frameon=False, fontsize=7.0, handletextpad=0.35, columnspacing=0.9)

    save_fig(fig, "fig4_tmb_diagnostics")


# =============================================================================
# FIG. 5: Nature/TMI-Grade Pathway Validation + Soft H&E-Overlay Region Routing
# =============================================================================
def _tissue_mask(rgb):
    vals = rgb.astype(float)
    gray, chroma = vals.mean(axis=2), vals.max(axis=2) - vals.min(axis=2)
    m = ((gray < 245) & ((chroma > 8) | (gray < 215))).astype("uint8")
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))) > 0


def _interp_routing_over_he(base, mask, arrays):
    coords = arrays["coords"]
    values = arrays["log_ratio"]
    width, height = arrays["slide_dimensions"]
    sx, sy = base.shape[1] / width, base.shape[0] / height
    patch = float(arrays["nominal_patch_size_level0"])
    x0 = np.clip(np.floor(coords[:, 0] * sx).astype(int), 0, base.shape[1] - 1)
    x1 = np.clip(np.ceil((coords[:, 0] + patch) * sx).astype(int), 1, base.shape[1])
    y0 = np.clip(np.floor(coords[:, 1] * sy).astype(int), 0, base.shape[0] - 1)
    y1 = np.clip(np.ceil((coords[:, 1] + patch) * sy).astype(int), 1, base.shape[0])
    integ = cv2.integral(mask.astype("float32"))
    frac = (integ[y1, x1] - integ[y0, x1] - integ[y1, x0] + integ[y0, x0]) / np.maximum((x1 - x0) * (y1 - y0), 1)
    ctr = coords + patch / 2
    cx = np.rint(ctr[:, 0] * sx).astype(int)
    cy = np.rint(ctr[:, 1] * sy).astype(int)
    keep = (frac >= 0.25) & (cx >= 0) & (cx < base.shape[1]) & (cy >= 0) & (cy < base.shape[0])
    denom = np.zeros(base.shape[:2], "float32")
    np.add.at(denom, (cy[keep], cx[keep]), frac[keep])
    sigma = max(1.5, patch * (sx + sy) / 2 * 3.5 / 2)
    denom = cv2.GaussianBlur(denom, (0, 0), sigma)
    support = (denom > max(denom.max() * 0.015, 1e-8)) & mask
    heats = []
    for k in range(3):
        num = np.zeros(base.shape[:2], "float32")
        np.add.at(num, (cy[keep], cx[keep]), values[keep, k] * frac[keep])
        num = cv2.GaussianBlur(num, (0, 0), sigma)
        heats.append(num / np.maximum(denom, 1e-6))
    return np.stack(heats, axis=-1), support, sx


def build_fig5_pathway_diagnostics():
    tcga_hm = pd.read_csv(REV_DIR / "wave1_local_stats/1A_6_hallmark_specificity/metrics.csv")
    cptac_hm = pd.read_csv(REV_DIR / "wave1_zero_shot/1B_3_cptac_native_target/metrics_by_pathway.csv")
    proto_df = pd.read_csv(REV_DIR / "wave1_zero_shot/1B_6_routing_diagnostics/prototype_cosine_vs_gene_overlap.csv")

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
        "HALLMARK_IL2_STAT5_SIGNALING": "IL2–STAT5",
        "HALLMARK_IL6_JAK_STAT3_SIGNALING": "IL6–JAK–STAT3",
        "HALLMARK_INFLAMMATORY_RESPONSE": "Inflammatory",
        "HALLMARK_INTERFERON_GAMMA_RESPONSE": "IFN-γ Resp.",
        "HALLMARK_KRAS_SIGNALING_DN": "KRAS Sig. DN",
        "HALLMARK_KRAS_SIGNALING_UP": "KRAS Sig. UP",
        "HALLMARK_MTORC1_SIGNALING": "mTORC1",
        "HALLMARK_MYC_TARGETS_V1": "MYC Targets V1",
        "HALLMARK_P53_PATHWAY": "p53 Pathway",
        "HALLMARK_PI3K_AKT_MTOR_SIGNALING": "PI3K–AKT–mTOR",
        "HALLMARK_TNFA_SIGNALING_VIA_NFKB": "TNFα via NFκB",
    }

    fig = plt.figure(figsize=(8.6, 6.85))
    gs = GridSpec(2, 2, height_ratios=[1.30, 1.08], width_ratios=[1.22, 1.0], hspace=0.38, wspace=0.28)

    # --- Panel A: Clean Cleveland Comparison (single-row top legend; grey bar ONLY connects CPTAC R2P vs CPTAC Shuffled) ---
    axA = fig.add_subplot(gs[0, 0])
    m_tcga = tcga_hm[["pathway", "fold_mean_pearson_r"]].rename(columns={"fold_mean_pearson_r": "tcga_r2p"})
    m_cp_r2p = cptac_hm[cptac_hm["method"] == "R2P-MIL"][["pathway", "pearson_fold_mean"]].rename(columns={"pearson_fold_mean": "cptac_r2p"})
    m_cp_sh = cptac_hm[cptac_hm["method"] == "Shuffled RNA"][["pathway", "pearson_fold_mean"]].rename(columns={"pearson_fold_mean": "cptac_shuf"})
    hm = m_tcga.merge(m_cp_r2p, on="pathway").merge(m_cp_sh, on="pathway").sort_values("tcga_r2p", ascending=True).reset_index(drop=True)

    y = np.arange(len(hm))
    for i, row in hm.iterrows():
        if i % 2 == 1:
            axA.axhspan(i - 0.45, i + 0.45, color="#F7F8FA", zorder=0)
        # Connect ONLY same-cohort CPTAC pair (R2P vs Shuffled)
        lo_x = min(row["cptac_shuf"], row["cptac_r2p"])
        hi_x = max(row["cptac_shuf"], row["cptac_r2p"])
        axA.hlines(i - 0.10, lo_x, hi_x, color="#C6D0DA", lw=1.25, zorder=2)

    axA.axvline(0.0, color="#666666", lw=0.85, linestyle="--", zorder=1)
    axA.scatter(hm["cptac_shuf"], y - 0.10, s=21, facecolors="white", edgecolors=C_SHUF, lw=1.1, marker="o",
                zorder=4, label="CPTAC Shuffled (−0.014)")
    axA.scatter(hm["cptac_r2p"], y - 0.10, s=26, color=C_TRANSMIL, edgecolor="white", lw=0.45, marker="D",
                zorder=5, label="CPTAC R2P (0.285)")
    axA.scatter(hm["tcga_r2p"], y + 0.14, s=28, color=C_R2P, edgecolor="white", lw=0.45, marker="o",
                zorder=6, label="TCGA R2P (0.361)")

    axA.set_yticks(y)
    axA.set_yticklabels([short_map.get(p, p) for p in hm["pathway"]], fontsize=6.7)
    axA.set_xlim(-0.27, 0.54)
    axA.set_ylim(-0.7, len(hm) - 0.3)
    axA.set_xlabel("Five-Fold Mean Pearson r")
    axA.set_title("(A) Held-Out TCGA & External CPTAC Hallmark Recovery", fontweight="bold", pad=22)
    axA.legend(loc="upper center", bbox_to_anchor=(0.48, 1.072), ncol=3, frameon=False,
               fontsize=5.5, handletextpad=0.18, columnspacing=0.48)
    axA.grid(True, axis="x", linestyle=":", color="#D5D5D5", alpha=0.6)

    # --- Panel B: Prototype Cosine vs MSigDB Jaccard Overlap (NO invalid non-independent CI band; clean labels) ---
    axB = fig.add_subplot(gs[0, 1])
    uproto = proto_df[proto_df["pathway_i"] < proto_df["pathway_j"]].copy()
    pair_avg = uproto.groupby(["pathway_i", "pathway_j"], as_index=False)[["prototype_cosine", "gene_set_jaccard"]].mean()
    rho_val = spearmanr(pair_avg["gene_set_jaccard"], pair_avg["prototype_cosine"]).statistic

    xs = np.linspace(0, pair_avg["gene_set_jaccard"].max() * 1.02, 60)
    x_arr, y_arr = pair_avg["gene_set_jaccard"].values, pair_avg["prototype_cosine"].values
    sl, ic = np.polyfit(x_arr, y_arr, 1)

    axB.axhline(0, color="#888888", lw=0.8, ls="--", zorder=1)
    axB.plot(xs, sl * xs + ic, color=C_TANGLE, lw=1.35, ls="-", zorder=4)
    axB.scatter(x_arr, y_arr, s=16, alpha=0.72, color=C_R2P, edgecolor="white", lw=0.3, zorder=3)

    annots = [
        ("HALLMARK_INFLAMMATORY_RESPONSE", "HALLMARK_INTERFERON_GAMMA_RESPONSE", "Inflamm. ↔ IFN-γ", (-46, 18)),
        ("HALLMARK_INFLAMMATORY_RESPONSE", "HALLMARK_TNFA_SIGNALING_VIA_NFKB", "Inflamm. ↔ TNFα", (10, -20)),
        ("HALLMARK_E2F_TARGETS", "HALLMARK_G2M_CHECKPOINT", "E2F ↔ G2M", (-56, -15)),
    ]
    for p1, p2, txt, dxy in annots:
        sub = pair_avg[((pair_avg["pathway_i"] == p1) & (pair_avg["pathway_j"] == p2)) |
                       ((pair_avg["pathway_i"] == p2) & (pair_avg["pathway_j"] == p1))]
        if len(sub):
            px, py = float(sub["gene_set_jaccard"].iloc[0]), float(sub["prototype_cosine"].iloc[0])
            axB.scatter([px], [py], s=28, color=C_TANGLE, edgecolor="white", lw=0.55, zorder=6)
            axB.annotate(txt, (px, py), xytext=dxy, textcoords="offset points", fontsize=6.1, fontweight="bold",
                         color="#222222", arrowprops=dict(arrowstyle="-", color="#666666", lw=0.65), zorder=7)

    axB.text(0.04, 0.96, f"190 unique pathway pairs\nFold ρ = 0.556–0.637 (mean 0.594)\nMean |cos| = 0.109 (no collapse)",
             transform=axB.transAxes, va="top", fontsize=6.2,
             bbox=dict(boxstyle="round,pad=0.28", fc="#F4F6F9", ec="none"), zorder=8)
    axB.set_xlabel("MSigDB Hallmark Gene-Set Jaccard Overlap")
    axB.set_ylabel("Trained Prototype Cosine Similarity")
    axB.set_title("(B) Prototype Geometry Tracks Pathway Biology", fontweight="bold", pad=22)
    axB.set_xlim(-0.008, 0.236)
    axB.set_ylim(-0.14, 0.42)
    axB.grid(True, linestyle=":", color="#D5D5D5", alpha=0.6)

    # --- Panel C: Soft H&E-Overlaid Desaturated Blue-Wine Region Routing (preserves beloved original aesthetic!) ---
    routing_cmap = LinearSegmentedColormap.from_list("routing_soft", ["#3B6F93", "#F4F3F1", "#B64E65"])
    limit = 0.055
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)

    gsC = gs[1, :].subgridspec(2, 4, wspace=0.03, hspace=0.08)
    cases = [("01CO001", "01CO001\n(MSS)"), ("05CO003", "05CO003\n(MSI-H)")]
    col_titles = ["H&E", "EMT", "Interferon-γ", "Hypoxia"]

    for row_i, (cid, clabel) in enumerate(cases):
        arrays = np.load(EV_DIR / f"public_wsi_routing/{cid}_routing.npz")
        base = np.asarray(Image.open(EV_DIR / f"public_wsi_routing/{cid}_he.png").convert("RGB")).copy()
        mask = _tissue_mask(base)
        heats, support, sx = _interp_routing_over_he(base, mask, arrays)
        base[~mask] = 255

        yy, xx = np.where(mask)
        pad_px = 24
        y0, y1 = max(0, yy.min() - pad_px), min(base.shape[0], yy.max() + pad_px + 1)
        x0, x1 = max(0, xx.min() - pad_px), min(base.shape[1], xx.max() + pad_px + 1)

        imgs = [base]
        for k in range(3):
            col_rgb = routing_cmap(norm(np.clip(heats[:, :, k], -limit, limit)))[..., :3] * 255
            ov = base.copy()
            ov[support] = (0.35 * base[support] + 0.65 * col_rgb[support]).clip(0, 255).astype("uint8")
            imgs.append(ov)

        for col_i, im in enumerate(imgs):
            axp = fig.add_subplot(gsC[row_i, col_i])
            cropped = im[y0:y1, x0:x1]
            axp.imshow(cropped, interpolation="bilinear")
            axp.axis("off")
            if row_i == 0:
                axp.set_title(col_titles[col_i], fontsize=7.6, fontweight="bold", pad=4)
            if col_i == 0:
                # Horizontal case label on left + 1 mm scale bar
                axp.text(-0.14, 0.5, clabel, transform=axp.transAxes, ha="right", va="center",
                         fontsize=7.0, fontweight="bold", color="#1A1A1A")
                mpp = float(arrays["mpp"])
                if np.isfinite(mpp):
                    bar_px = (1000.0 / mpp) * sx
                    bx = cropped.shape[1] * 0.05
                    by = cropped.shape[0] * 0.94
                    axp.plot([bx, bx + bar_px], [by, by], color="#111111", lw=1.4)
                    axp.text(bx + bar_px / 2, by - cropped.shape[0] * 0.035, "1 mm", fontsize=6.0, ha="center",
                             bbox=dict(fc="white", ec="none", alpha=0.82, pad=0.25))

    # Explicit clipped colorbar matching exact ±0.055 declaration with extend='both'
    cax = fig.add_axes([0.922, 0.115, 0.013, 0.285])
    cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap=routing_cmap), cax=cax, extend="both",
                      ticks=[-0.055, -0.025, 0.0, 0.025, 0.055])
    cb.ax.set_yticklabels(["−0.055", "−0.025", "0", "+0.025", "+0.055"])
    cb.set_label(r"Region $\log(\alpha_{rk} / \bar{\alpha}_r)$" + "\n(clipped ±0.055; H = 0.999)", fontsize=6.4, labelpad=4)
    cb.ax.tick_params(labelsize=6.1, length=2.2)

    fig.text(0.50, 0.448, "(C) Region-Level Relative Routing", ha="center", va="center",
             fontsize=8.6, fontweight="bold", color="#1A1A1A")

    save_fig(fig, "fig5_pathway_diagnostics")


if __name__ == "__main__":
    # Fig. 1 is exported directly from the author's edited original SVG via build_fig1_from_original_svg.py
    build_fig2_tcga_classification()
    build_fig3_mechanisms_and_stability()
    build_fig4_tmb_diagnostics()
    build_fig5_pathway_diagnostics()
    print("ALL REVISED DATA FIGURES (FIGS 2-5) GENERATED SUCCESSFULLY.")
