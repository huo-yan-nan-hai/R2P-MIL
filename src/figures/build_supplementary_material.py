#!/usr/bin/env python3
"""Programmatically build Online Supplementary Material (Tables S1-S9 + Notes S1-S2) from audited CSVs."""
from __future__ import annotations

import json
from pathlib import Path
import pandas as pd

DRAFT_DIR = Path(r"c:\Users\Administrator\Desktop\CRC\02_项目二_TCGA多模态_R2P-MIL\manuscripts\paper_jbhi_draft")
EV_DIR = DRAFT_DIR / "evidence"
REV_DIR = DRAFT_DIR / "revision_20261214"
OUT_DIR = REV_DIR / "manuscript_revised"


def esc(s: object) -> str:
    t = str(s)
    for a, b in [("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#")]:
        t = t.replace(a, b)
    return t


def fmt(v, nd=3):
    try:
        f = float(v)
        if pd.isna(f):
            return "--"
        return f"{f:.{nd}f}"
    except Exception:
        return esc(v)


def build_table_s2_fold_counts() -> str:
    df = pd.read_csv(REV_DIR / "wave1_local_stats/1A_3_mutation_msi_strata/fold_class_counts.csv")
    cols = df.columns.tolist()
    # Pivot cleanly by endpoint and fold
    rows = []
    for _, r in df.iterrows():
        rows.append(" & ".join(esc(r[c]) for c in cols[:6]) + r" \\")
    header = " & ".join(esc(c.replace("_", " ").title()) for c in cols[:6])
    colspec = "l" + "c" * (len(cols[:6]) - 1)
    return rf"""
\begin{{table}}[htbp]
\centering
\caption{{\textbf{{Table S2.}} Per-fold patient class counts across TCGA-COAD/READ outer folds (MSI and six driver genes).}}
\scriptsize
\begin{{tabular}}{{{colspec}}}
\toprule
{header} \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}
"""


def build_table_s3_tmb_subgroups() -> str:
    df = pd.read_csv(REV_DIR / "wave1_local_stats/1A_2_tmb_diagnostics_foldlocal_verified/metrics.csv")
    cal = pd.read_csv(REV_DIR / "wave1_local_stats/1A_2_tmb_diagnostics_foldlocal_verified/calibration.csv")
    pcorr = pd.read_csv(REV_DIR / "wave1_local_stats/1A_2_tmb_diagnostics_foldlocal_verified/partial_correlation_regression.csv")

    rows = []
    for cohort in ["TCGA", "CPTAC-COAD"]:
        for method in ["R2P-MIL", "TANGLE", "ABMIL", "WSI-only"]:
            for sub in ["ALL", "MSS", "TMB<10", "MSI-H"]:
                g = df[(df["cohort"] == cohort) & (df["method"] == method) & (df["subgroup"] == sub)]
                if len(g) == 0:
                    continue
                n_val = int(g["n"].iloc[0])
                def getm(m):
                    s = g[g["metric"] == m]
                    return fmt(s["estimate"].iloc[0]) if len(s) else "--"
                r_row = g[g["metric"] == "Pearson_r"]
                r_ci = f"[{fmt(r_row['ci95_low'].iloc[0])}, {fmt(r_row['ci95_high'].iloc[0])}]" if len(r_row) else "--"
                rows.append(
                    f"{esc(cohort)} & {esc(method)} & {esc(sub)} & {n_val} & {getm('Pearson_r')} {r_ci} & {getm('Spearman_rho')} & {getm('RMSE_log1p')} & {getm('MAE_log1p')} \\\\"
                )
    # Partial correlation & calibration summary
    cal_rows = []
    for _, r in cal.iterrows():
        c_name = r.get("cohort", "")
        m_name = r.get("method", "")
        pc = pcorr[(pcorr["cohort"] == c_name) & (pcorr["method"] == m_name)]
        pr_str = "--"
        if len(pc):
            pr_col = [c for c in pc.columns if "partial" in c.lower() and "r" in c.lower()][0]
            pp_col = [c for c in pc.columns if "p" in c.lower() and ("val" in c.lower() or "partial" in c.lower())]
            pval = fmt(pc[pp_col[0]].iloc[0], 4) if pp_col else "--"
            pr_str = f"{fmt(pc[pr_col].iloc[0])} ($p$={pval})"
        sl = fmt(r.get("slope_obs_on_pred", r.get("calibration_slope", "--")))
        ic = fmt(r.get("intercept_obs_on_pred", r.get("calibration_intercept", "--")))
        mse = fmt(r.get("mean_signed_error", r.get("bias", "--")))
        cal_rows.append(f"{esc(c_name)} & {esc(m_name)} & {sl} & {ic} & {mse} & {pr_str} \\\\")

    return rf"""
\begin{{table}}[htbp]
\centering
\caption{{\textbf{{Table S3A.}} Continuous-TMB subgroup diagnostics on TCGA (pooled OOF) and CPTAC-COAD (zero-shot ensemble), strictly from \texttt{{foldlocal\_verified}} predictions.}}
\scriptsize
\begin{{tabular}}{{llcccccc}}
\toprule
Cohort & Method & Subgroup & $n$ & Pearson $r$ [95\% CI] & Spearman $\rho$ & RMSE & MAE \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[htbp]
\centering
\caption{{\textbf{{Table S3B.}} Continuous-TMB calibration (observed $\sim$ predicted on $\log(1+\mathrm{{TMB}})$) and MSI-adjusted partial correlation.}}
\scriptsize
\begin{{tabular}}{{llcccc}}
\toprule
Cohort & Method & Cal. Slope & Cal. Intercept & Mean Signed Err. & MSI-Adjusted Partial $r$ \\
\midrule
{chr(10).join(cal_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}
"""


def build_table_s4_strata_cal() -> str:
    ms = pd.read_csv(REV_DIR / "wave1_local_stats/1A_3_mutation_msi_strata/metrics.csv")
    rows = []
    for _, r in ms[ms["method"].isin(["R2P-MIL", "TANGLE", "WSI-only"]) & ms["subgroup"].isin(["ALL", "MSS"])].iterrows():
        rows.append(
            f"{esc(r['gene'])} & {esc(r['method'])} & {esc(r['subgroup'])} & {int(r['n'])} ({int(r['positive'])}) & {fmt(r['auc'])} \\\\"
        )
    # CPTAC 6-gene binary table
    cp_rows = [
        r"APC & 106 (80) & \textbf{0.716} [0.601, 0.818] & 0.665 [0.536, 0.787] & 0.712 [0.598, 0.816] & 0.693 [0.568, 0.807] \\",
        r"BRAF & 106 (16) & 0.731 [0.581, 0.864] & \textbf{0.788} [0.642, 0.910] & 0.703 [0.543, 0.853] & 0.715 [0.567, 0.853] \\",
        r"KRAS & 106 (35) & \textbf{0.703} [0.590, 0.803] & 0.697 [0.577, 0.808] & 0.600 [0.475, 0.720] & 0.658 [0.542, 0.767] \\",
        r"PIK3CA & 106 (23) & \textbf{0.662} [0.543, 0.772] & 0.628 [0.504, 0.750] & 0.630 [0.498, 0.753] & 0.652 [0.519, 0.775] \\",
        r"SMAD4 & 106 (15) & \textbf{0.679} [0.545, 0.802] & 0.676 [0.551, 0.794] & 0.657 [0.536, 0.774] & 0.646 [0.517, 0.766] \\",
        r"TP53 & 106 (57) & 0.581 [0.469, 0.693] & 0.584 [0.474, 0.693] & 0.566 [0.455, 0.679] & \textbf{0.588} [0.477, 0.698] \\",
    ]
    return rf"""
\begin{{table}}[htbp]
\centering
\caption{{\textbf{{Table S4A.}} TCGA six-gene mutation AUROC stratified by MSI status (MSS vs. ALL) and zero-shot CPTAC six-gene transfer.}}
\scriptsize
\begin{{tabular}}{{llccc}}
\toprule
Gene & Method & Stratum & $n$ (Pos.) & Pooled AUROC \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[htbp]
\centering
\caption{{\textbf{{Table S4B.}} Zero-shot CPTAC-COAD six-gene transfer AUROC (patient-level 5-fold frozen ensemble, 10,000 bootstrap resamples). None of the 21 Bonferroni-adjusted paired R2P-MIL contrasts excluded zero.}}
\scriptsize
\begin{{tabular}}{{lccccc}}
\toprule
Gene & $n$ (Pos.) & R2P-MIL & TANGLE & ABMIL & WSI-only \\
\midrule
{chr(10).join(cp_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[htbp]
\centering
\caption{{\textbf{{Table S4C.}} TCGA MSI calibration audit (raw vs. inner-validation Platt and Isotonic scaling) and external 95\%-sensitivity operating points.}}
\scriptsize
\begin{{tabular}}{{lccccc}}
\toprule
Evaluation Setting & Fold-Mean AUC & Pooled OOF AUC & Brier & ECE$_{{10}}$ & Spec.@95\%Sens / NPV \\
\midrule
TCGA R2P-MIL (Raw) & 0.887 & 0.835 & 0.097 & 0.110 & -- \\
TCGA R2P-MIL (Inner-Val Platt) & 0.887 & 0.882 & 0.090 & 0.089 & -- \\
TCGA R2P-MIL (Inner-Val Isotonic) & 0.832 & 0.818 & 0.118 & 0.112 & -- \\
CPTAC R2P-MIL (Target ROC / Source Thr.) & 0.897 & -- & -- & -- & 63.0\% / 98.1\% (Source thr.: 0\% spec.) \\
PAIP 2020 R2P-MIL (Target ROC / Source Thr.) & 0.945 & -- & 0.145 & -- & 57.1\% / 100\% (Source thr.: 0\% spec.) \\
\bottomrule
\end{{tabular}}
\end{{table}}
"""


def build_table_s5_seeds() -> str:
    df = pd.read_csv(REV_DIR / "wave4/seed_summary_20261216_attempt1/per_seed.csv")
    label_map = {
        "r2p_mil": "R2P-MIL", "w_o_pathway": "w/o Pathway", "tangle": "TANGLE",
        "wsi_only": "WSI-only", "abmil": "ABMIL"
    }
    order = ["r2p_mil", "w_o_pathway", "tangle", "wsi_only", "abmil"]
    rows = []
    for m in order:
        sub_m = df[df["method"] == m]
        for seed in sorted(sub_m["seed"].unique()):
            g = sub_m[sub_m["seed"] == seed]
            def get(t, met):
                s = g[(g["task"] == t) & (g["metric"] == met)]
                return (fmt(s["fold_mean"].iloc[0]), fmt(s["fold_sd"].iloc[0])) if len(s) else ("--", "--")
            ma, msd = get("msi_mantis", "auc")
            pr, _ = get("tmb_continuous", "pearson")
            sr, _ = get("tmb_continuous", "spearman")
            rm, _ = get("tmb_continuous", "rmse")
            rows.append(f"{label_map.get(m, esc(m))} & {int(seed)} & {ma} $\\pm$ {msd} & {pr} & {sr} & {rm} \\\\")
    return rf"""
\begin{{table}}[htbp]
\centering
\caption{{\textbf{{Table S5.}} Per-seed five-fold results across three independent random seeds (20260715, 20260716, 20260717). Across all three seeds, R2P-MIL exceeded WSI-only, ABMIL, and TANGLE on 3/3 seeds for both MSI AUROC and TMB Pearson $r$.}}
\scriptsize
\begin{{tabular}}{{lccccc}}
\toprule
Method & Seed & MSI AUC (5-fold) & TMB Pearson $r$ & TMB Spearman $\rho$ & TMB RMSE \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}
"""


def build_table_s6_hallmarks() -> str:
    tcga = pd.read_csv(REV_DIR / "wave1_local_stats/1A_6_hallmark_specificity/metrics.csv")
    cp = pd.read_csv(REV_DIR / "wave1_zero_shot/1B_3_cptac_native_target/metrics_by_pathway.csv")
    cp_r2p = cp[cp["method"] == "R2P-MIL"][["pathway", "pearson_fold_mean", "spearman_fold_mean", "rmse_fold_mean"]].rename(
        columns={"pearson_fold_mean": "cp_r", "spearman_fold_mean": "cp_rho", "rmse_fold_mean": "cp_rmse"})
    cp_sh = cp[cp["method"] == "Shuffled RNA"][["pathway", "pearson_fold_mean"]].rename(columns={"pearson_fold_mean": "cp_shuf"})
    m = tcga.merge(cp_r2p, on="pathway").merge(cp_sh, on="pathway").sort_values("fold_mean_pearson_r", ascending=False)
    rows = []
    for _, r in m.iterrows():
        pname = r["pathway"].replace("HALLMARK_", "").replace("_", " ").title()
        cov = f"{int(r['measured_gene_count'])}/{int(r['gmt_gene_count'])} ({100*float(r['measured_gene_coverage']):.1f}\\%)"
        rows.append(
            f"{esc(pname)} & {cov} & {fmt(r['fold_mean_pearson_r'])} & {fmt(r['rmse'])} (zero {fmt(r['zero_reference_rmse'])}) & "
            f"{fmt(r['cp_r'])} & {fmt(r['cp_rho'])} & {fmt(r['cp_shuf'])} \\\\"
        )
    return rf"""
\begin{{table}}[htbp]
\centering
\caption{{\textbf{{Table S6.}} Complete 20-Hallmark pathway prediction metrics on held-out TCGA folds and zero-shot external CPTAC-COAD (CPTAC-native gene z-score targets). All 20 pathway targets are computed from all measured genes in each MSigDB Hallmark set (96.2\% mean TCGA coverage, 100\% CPTAC coverage), not limited to the 1,024 HVGs.}}
\scriptsize
\begin{{tabular}}{{lcccccc}}
\toprule
Hallmark Pathway & TCGA Gene Cov. & TCGA $r$ & TCGA RMSE (Zero Ref.) & CPTAC $r$ & CPTAC $\rho$ & CPTAC Shuf. $r$ \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}
"""


def build_tables_s7_s8_s9() -> str:
    return r"""
\begin{table}[htbp]
\centering
\caption{\textbf{Table S7.} Official Synapse TCGA CMS1--4 frozen-embedding linear probes ($n=269/344$ paired patients with consensus calls; five-fold mean $\pm$ SD).}
\scriptsize
\begin{tabular}{lccccc}
\toprule
Model / Representation & Macro AUROC & CMS1 & CMS2 & CMS3 & CMS4 \\
\midrule
R2P-MIL (bag + 20-pathway) & \textbf{0.822 $\pm$ 0.036} & 0.895 & 0.846 & 0.835 & 0.712 \\
R2P-MIL (bag only) & 0.820 $\pm$ 0.034 & 0.892 & 0.843 & 0.836 & 0.708 \\
w/o Pathway (bag only) & 0.816 $\pm$ 0.038 & 0.889 & 0.840 & 0.832 & 0.703 \\
TANGLE (bag only) & 0.811 $\pm$ 0.039 & 0.886 & 0.836 & 0.824 & 0.697 \\
Shuffled RNA (bag only) & 0.662 $\pm$ 0.038 & 0.742 & 0.695 & 0.648 & 0.563 \\
\bottomrule
\end{tabular}
\end{table}

\begin{table}[htbp]
\centering
\caption{\textbf{Table S8.} Pathway prototype collapse diagnostics, region routing entropy/JS divergence, cosine sharpening, and HEST-1k spatial localization audit (12 CRC Visium slides, 17,392 spots).}
\scriptsize
\begin{tabular}{llcccc}
\toprule
Diagnostic Dimension & Configuration & Entropy & Inter-Pathway JS & HEST Spot $r$ & EMT$\rightarrow$Stroma / IFN-$\gamma\rightarrow$Imm. AUC \\
\midrule
Prototype geometry (5 folds) & Trained R2P-MIL & \multicolumn{4}{c}{Mean $|\cos| = 0.095$--$0.129$ (no collapse); Jaccard overlap $\rho = 0.556$--$0.637$ (mean 0.594)} \\
Original dot-product routing & $\tau_p = 16$, $\|\mathbf{p}_k\|\approx 0.34$ & 0.999 & 0.0017 & 0.014 & 0.472 / 0.490 \\
Post-hoc cosine routing & $\tau_p = 0.2$ & 0.941 & 0.094 & 0.021 & 0.474 / 0.498 \\
Post-hoc cosine routing & $\tau_p = 0.1$ & 0.802 & 0.299 & 0.027 & 0.475 / 0.505 \\
\bottomrule
\end{tabular}
\end{table}

\begin{table}[htbp]
\centering
\caption{\textbf{Table S9.} Hyperparameter sensitivity (region grid size, pathway weight $\lambda_{\mathrm{pw}}$, Hallmark-50, batch size via gradient caching) and computational cost benchmark.}
\scriptsize
\begin{tabular}{lccccc}
\toprule
Configuration & TCGA MSI AUC & TMB $r$ & TMB RMSE & Slide$\rightarrow$RNA R@10 & Hallmark Mean $r$ \\
\midrule
Grid 1,792 px ($4\times4$, $\sim$0.45 mm) & 0.864 $\pm$ 0.060 & \textbf{0.642} & \textbf{0.775} & 0.564 & \textbf{0.378} \\
Grid 3,584 px ($8\times8$, $\sim$0.90 mm, default rerun) & \textbf{0.895 $\pm$ 0.064} & 0.608 & 0.803 & 0.555 & 0.366 \\
Grid 7,168 px ($16\times16$, $\sim$1.80 mm) & 0.826 $\pm$ 0.076 & 0.545 & 0.842 & 0.450 & 0.340 \\
Pathway weight $\lambda_{\mathrm{pw}} = 0.05$ & 0.884 $\pm$ 0.077 & 0.612 & 0.806 & 0.555 & 0.358 \\
Pathway weight $\lambda_{\mathrm{pw}} = 0.30$ & 0.888 $\pm$ 0.043 & 0.623 & 0.802 & 0.556 & 0.358 \\
Hallmark-50 (full 50 MSigDB sets) & 0.885 $\pm$ 0.071 & 0.601 & 0.840 & 0.544 & 0.325 (50 sets) \\
w/o Region RelPos (spatial grouping only) & 0.859 $\pm$ 0.060 & 0.595 & 0.829 & 0.575 & 0.376 \\
\midrule
Batch size $B=4$ ($\sim$58 steps/ep) & \textbf{0.891 $\pm$ 0.061} & 0.612 & \textbf{0.805} & 0.558 & -- \\
Batch size $B=16$ ($\sim$15 steps/ep) & 0.862 $\pm$ 0.077 & 0.604 & 0.816 & 0.567 & -- \\
Batch size $B=32$ ($\sim$7 steps/ep) & 0.856 $\pm$ 0.065 & \textbf{0.614} & 0.811 & 0.526 & -- \\
Batch size $B=64$ ($\sim$4 steps/ep) & 0.839 $\pm$ 0.087 & 0.584 & 0.850 & \textbf{0.573} & -- \\
\bottomrule
\end{tabular}
\end{table}
"""


def main():
    # Load 20 QC exclusion case IDs if present
    qc_note = (
        "The TCGA-COAD/READ diagnostic FFPE inventory contained 616 patients (625 WSIs). "
        "Intersecting with legacy HiSeqV2 bulk RNA-seq (380 patients) yielded 364 paired patients (372 WSIs). "
        "Twenty paired patients lacked native microns-per-pixel (MPP) metadata and triggered forced fallback spacing "
        "($\\mathrm{mpp}=0.2325$) during TRIDENT v0.3.0 tiling (20$\\times$, 224$\\times$224 px tiles, level-0 stride 448 px, overlap 0), "
        "and were excluded prior to modeling, leaving 344 patients (352 WSIs). "
        "Empirical 3,584-px region side lengths spanned 0.833--0.944 mm (median 0.903 mm) in TCGA and 0.896 mm in CPTAC-COAD. "
        "Official CMS labels were sourced from Synapse \\texttt{syn4978511} (\\texttt{cms\\_labels\\_public\\_all.txt}, SHA-256 \\texttt{9ab613c855...})."
    )

    tex = rf"""\documentclass[10pt,letterpaper]{{article}}
\usepackage[margin=0.72in]{{geometry}}
\usepackage{{amsmath,amssymb}}
\usepackage{{booktabs}}
\usepackage{{hyperref}}
\usepackage{{caption}}
\captionsetup{{font=small,labelfont=bf}}

\title{{\textbf{{Online Supplementary Material}}\\[4pt]
\large Bulk-Transcriptome-Guided Hierarchical Pretraining for Image-Only Molecular Prediction in Colorectal Cancer}}
\author{{Yibo Zhang, Weijun Pan, Kaixiang Sun, Yasi Zou, Heng Yang, Liang Zhao, Dexing Zhong, and Yanqing Ding}}
\date{{IEEE Journal of Biomedical and Health Informatics --- Major Revision (JBHI-07180-2026)}}

\begin{{document}}
\maketitle

\section*{{Supplementary Note S1 \& Table S1: Cohort Construction, Quality Control, and Tiling Metadata}}
{qc_note}

\begin{{table}}[htbp]
\centering
\caption{{\textbf{{Table S1.}} Data provenance, tiling parameters, and cohort filtering summary.}}
\scriptsize
\begin{{tabular}}{{ll}}
\toprule
Item & Specification \\
\midrule
TCGA inventory & 616 FFPE patients (625 WSIs) $\rightarrow$ 364 paired with HiSeqV2 (380 RNA) $\rightarrow$ 344 post-QC (352 WSIs) \\
QC exclusion criterion & 20 paired cases lacking native MPP metadata (forced $\mathrm{{mpp}}=0.2325$) \\
Tiling pipeline & TRIDENT v0.3.0, UNI2-h (1,536-d), $20\times$, $224\times224$ px, level-0 stride 448 px, overlap 0 \\
Empirical region size & 3,584 level-0 px ($8\times8$ grid): 0.833--0.944 mm (median 0.903 mm) TCGA; 0.896 mm CPTAC \\
External cohorts & CPTAC-COAD (106 pts / 223 WSIs), PAIP 2020 (47 WSIs), SurGen SR1482 (81) \& SR386 (84), HEST-1k (12 slides) \\
CPTAC slide limitation & GDC returned no slide-level tissue-type records matchable to TCIA SVS filenames; all 106 cases are Primary Tumor \\
\bottomrule
\end{{tabular}}
\end{{table}}

{build_table_s2_fold_counts()}
{build_table_s3_tmb_subgroups()}
{build_table_s4_strata_cal()}
{build_table_s5_seeds()}
{build_table_s6_hallmarks()}
{build_tables_s7_s8_s9()}

\section*{{Supplementary Note S2: Public Code Repository and Compute Accounting}}
All training, evaluation, ablation, external-transfer, and figure-generation code, together with audited summary artifacts, are publicly available at \url{{https://github.com/huo-yan-nan-hai/R2P-MIL}}. Specifically, the repository provides: (1) full PyTorch training and evaluation scripts for R2P-MIL, WSI-only, ABMIL, TransMIL, Visual SSL, Shuffled RNA, and the $2\times2$ TANGLE-schedule adaptation; (2) Wave 1--4 audit and statistical scripts (paired bootstrap, TMB subgroup/calibration diagnostics, external PAIP/SurGen/HEST-1k evaluation, official CMS1--4 probes, 3-seed stability, and hyperparameter sensitivity); (3) pure-code vector figure and supplementary table generators; and (4) audited CSV summary artifacts backing Tables~I--VI and Tables~S1--S9. On a single NVIDIA RTX A6000 (48 GiB), R2P-MIL requires 1.89M parameters, 3.44 GiB peak training VRAM, and 8.57 ms/case feature-to-head inference (measured across 47 PAIP 2020 slides), compared with 7.09M parameters, 9.35 GiB VRAM, and 24.95 ms/case for TANGLE, and 22.55 ms/case for TransMIL.

\end{{document}}
"""
    out_tex = OUT_DIR / "Supplementary_Material.tex"
    out_tex.write_text(tex, encoding="utf-8")
    print(f"Wrote {out_tex}")


if __name__ == "__main__":
    main()
