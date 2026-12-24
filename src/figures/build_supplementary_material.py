#!/usr/bin/env python3
"""Programmatically build compact (<=4 pages) Online Supplementary Material (Tables S1-S9 + Notes S1-S2) directly from audited CSVs."""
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
    t = t.replace("<", r"$<$").replace(">", r"$>$")
    return t


def fmt(v, nd=3):
    try:
        f = float(v)
        if pd.isna(f):
            return "--"
        return f"{f:.{nd}f}"
    except Exception:
        return esc(v)


def fmt_p(v):
    try:
        f = float(v)
        if pd.isna(f):
            return "--"
        if f < 1e-4:
            return f"{f:.1e}"
        return f"{f:.4f}"
    except Exception:
        return "--"


def get_20_qc_ids() -> str:
    p = EV_DIR / "patient_reference/tcga_exclude_bad25_audit.json"
    if p.exists():
        d = json.loads(p.read_text(encoding="utf-8"))
        for k in ["excluded_paired_case_ids", "paired_excluded_cases", "excluded_cases", "case_ids"]:
            if k in d and isinstance(d[k], list) and len(d[k]) > 0:
                ids = sorted(set(str(x) for x in d[k]))
                return ", ".join(ids)
        # Fallback recursive search for list of TCGA- IDs of length 20
        for v in d.values():
            if isinstance(v, list) and len(v) == 20 and all(isinstance(x, str) and x.startswith("TCGA-") for x in v):
                return ", ".join(sorted(v))
    return "See repository manifests (20 paired cases excluded prior to modeling because native MPP metadata were missing, which would otherwise require fallback mpp=0.2325)."


def build_table_s2_compact_folds() -> str:
    # Compact 7 endpoints x 5 outer test folds matrix (Pos/Neg per fold + total; all methods share identical folds)
    rows = []
    # MSI from foldlocal_verified
    msi_cells = []
    msi_pos_tot, msi_neg_tot = 0, 0
    for f in range(5):
        df = pd.read_csv(EV_DIR / f"foldlocal_verified/r2p_foldlocal/fold_outputs/msi_mantis_fold{f}_predictions.csv")
        pos = int(df["y_true"].sum())
        neg = int((df["y_true"] == 0).sum())
        msi_pos_tot += pos
        msi_neg_tot += neg
        msi_cells.append(f"{pos}/{neg}")
    rows.append(f"MSI-H vs. MSS & {' & '.join(msi_cells)} & {msi_pos_tot}/{msi_neg_tot} ({msi_pos_tot+msi_neg_tot}) \\\\")

    # 6 driver genes from 1A_3_mutation_msi_strata/fold_class_counts.csv (R2P-MIL, ALL subgroup)
    fc = pd.read_csv(REV_DIR / "wave1_local_stats/1A_3_mutation_msi_strata/fold_class_counts.csv")
    fc_sub = fc[(fc["method"] == "R2P-MIL") & (fc["subgroup"] == "ALL")]
    for gene in ["APC", "BRAF", "KRAS", "PIK3CA", "SMAD4", "TP53"]:
        g = fc_sub[fc_sub["gene"] == gene].sort_values("fold")
        cells = [f"{int(r['positive'])}/{int(r['negative'])}" for _, r in g.iterrows()]
        ptot = int(g["positive"].sum())
        ntot = int(g["negative"].sum())
        rows.append(f"{gene} & {' & '.join(cells)} & {ptot}/{ntot} ({ptot+ntot}) \\\\")

    return rf"""
\begin{{table}}[htbp]
\centering
\caption{{Per-fold patient class counts (Pos./Neg.) across locked TCGA-COAD/READ outer test folds. Outer training per fold equals the complementary four folds (split 85\%/15\% into inner-train/inner-val). All methods share identical patient folds.}}
\scriptsize
\begin{{tabular}}{{lcccccc}}
\toprule
Endpoint & Fold 0 & Fold 1 & Fold 2 & Fold 3 & Fold 4 & Total Pos./Neg. ($n$) \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}
"""


def build_table_s3_tmb() -> str:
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

    cal_rows = []
    for _, r in cal.iterrows():
        c_name = r["cohort"]
        m_name = r["method"]
        pc = pcorr[(pcorr["cohort"] == c_name) & (pcorr["method"] == m_name)]
        pr_str = "--"
        if len(pc):
            pr_val = fmt(pc["partial_r_controlling_msi"].iloc[0])
            pp_val = fmt_p(pc["partial_r_p_value"].iloc[0])
            n_pc = int(pc["n_complete_msi"].iloc[0])
            pr_str = f"{pr_val} ($p$={pp_val}, $n$={n_pc})"
        sl = fmt(r["calibration_slope_observed_on_predicted"])
        ic = fmt(r["calibration_intercept_observed_on_predicted"])
        mse = fmt(r["mean_signed_error_prediction_minus_observed"])
        cal_rows.append(f"{esc(c_name)} & {esc(m_name)} & {int(r['n'])} & {sl} & {ic} & {mse} & {pr_str} \\\\")

    return rf"""
\begin{{table}}[htbp]
\centering
\caption{{Continuous-TMB subgroup diagnostics on TCGA (pooled OOF) and CPTAC-COAD (zero-shot ensemble), computed strictly from \texttt{{foldlocal\_verified}} predictions.}}
\scriptsize
\begin{{tabular}}{{llcccccc}}
\toprule
Cohort & Method & Subgroup & $n$ & Pearson $r$ [95\% CI] & $\rho$ & RMSE & MAE \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{table}}[htbp]
\centering
\caption{{Continuous-TMB calibration (observed $\sim$ predicted on $\log(1+\mathrm{{TMB}})$) and MSI-adjusted partial correlation.}}
\scriptsize
\begin{{tabular}}{{llccccc}}
\toprule
Cohort & Method & $n$ & Cal. Slope & Cal. Intercept & Mean Signed Err. & MSI-Adjusted Partial $r$ ($p$) \\
\midrule
{chr(10).join(cal_rows)}
\bottomrule
\end{{tabular}}
\end{{table}}
"""


def build_table_s4_strata_cal() -> str:
    ms = pd.read_csv(REV_DIR / "wave1_local_stats/1A_3_mutation_msi_strata/metrics.csv")
    # Compact side-by-side: TCGA ALL/MSS + CPTAC 6-gene
    cp_data = [
        ("APC (80)", r"\textbf{0.716}", "0.665", "0.712", "0.693"),
        ("BRAF (16)", "0.731", r"\textbf{0.788}", "0.703", "0.715"),
        ("KRAS (35)", r"\textbf{0.703}", "0.697", "0.600", "0.658"),
        ("PIK3CA (23)", r"\textbf{0.662}", "0.628", "0.630", "0.652"),
        ("SMAD4 (15)", r"\textbf{0.679}", "0.676", "0.657", "0.646"),
        ("TP53 (57)", "0.581", "0.584", "0.566", r"\textbf{0.588}"),
    ]
    combined_rows = []
    for gene, cp_row in zip(["APC", "BRAF", "KRAS", "PIK3CA", "SMAD4", "TP53"], cp_data):
        def gv(m, s):
            sub = ms[(ms["gene"] == gene) & (ms["method"] == m) & (ms["subgroup"] == s)]
            return fmt(sub["auc"].iloc[0]) if len(sub) else "--"
        combined_rows.append(
            f"{gene} & {gv('R2P-MIL','ALL')}/{gv('R2P-MIL','MSS')}/{gv('R2P-MIL','MSI-H')} & "
            f"{gv('TANGLE','ALL')}/{gv('TANGLE','MSS')}/{gv('TANGLE','MSI-H')} & "
            f"{gv('WSI-only','ALL')}/{gv('WSI-only','MSS')}/{gv('WSI-only','MSI-H')} & "
            f"{cp_row[0]} & {cp_row[1]} & {cp_row[2]} & {cp_row[3]} & {cp_row[4]} \\\\"
        )

    # Programmatic calibration from 1A_4_inner_validation_calibration_retry_20261215 & 1A_4_all_calibration_20261216_attempt1
    fsum = pd.read_csv(REV_DIR / "wave1_local_stats/1A_4_inner_validation_calibration_retry_20261215/five_fold_metric_summary.csv")
    psum = pd.read_csv(REV_DIR / "wave1_local_stats/1A_4_all_calibration_20261216_attempt1/pooled_metrics.csv")
    psum_r2p = psum[psum["method"] == "R2P-MIL"]

    cal_rows = []
    for cal_name in ["Raw", "Platt", "Isotonic"]:
        def gf(m):
            s = fsum[(fsum["calibrator"] == cal_name) & (fsum["metric"] == m)]
            return fmt(s["five_fold_mean"].iloc[0]) if len(s) else "--"
        def gp(m):
            s = psum_r2p[(psum_r2p["calibrator"] == cal_name) & (psum_r2p["metric"] == m)]
            return fmt(s["value"].iloc[0]) if len(s) else "--"
        cal_rows.append(
            f"TCGA R2P-MIL ({cal_name}) & {gf('AUROC')} & {gp('AUROC')} & {gf('Brier')} & {gf('ECE10')} / {gp('ECE10')} & -- \\\\"
        )
    cal_rows.append(r"CPTAC R2P-MIL (Target ROC / Source Thr.) & 0.897 & -- & 0.113 & -- & 63.0\% / 98.1\% (Source thr.: 0\% spec.) \\")
    cal_rows.append(r"PAIP 2020 R2P-MIL (Target ROC / Source Thr.) & 0.945 & -- & 0.145 & -- & 57.1\% / 100\% (Source thr.: 0\% spec.) \\")

    return rf"""
\begin{{table}}[htbp]
\centering
\caption{{Left: TCGA six-gene pooled AUROC (ALL $n=323$ / MSS $n=270$ / MSI-H $n=51$). Right: Zero-shot CPTAC six-gene AUROC ($n=106$; no Bonferroni-adjusted paired R2P contrast excluded zero).}}
\scriptsize
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lccc@{{\hspace{{10pt}}}}lcccc}}
\toprule
Gene & R2P ALL/MSS/MSI-H & TANGLE ALL/MSS/MSI-H & WSI ALL/MSS/MSI-H & CPTAC ($n_{{\mathrm{{pos}}}}$) & R2P & TANGLE & ABMIL & WSI \\
\midrule
{chr(10).join(combined_rows)}
\bottomrule
\end{{tabular}}%
}}
\end{{table}}

\begin{{table}}[htbp]
\centering
\caption{{TCGA MSI calibration audit (raw vs. inner-validation Platt/Isotonic; inner-val was also used for early stopping, so calibration gains may carry mild optimistic bias) and external operating points achieving at least 95\% sensitivity on target-cohort ROC curves (CPTAC: 95.8\% sensitivity; PAIP 2020: 100\% sensitivity). TCGA values represent five-fold mean AUROCs and Brier scores, whereas external AUROCs and Brier scores were computed from patient-level predictions averaged across five frozen source models.}}
\scriptsize
\resizebox{{\textwidth}}{{!}}{{%
\begin{{tabular}}{{lccccc}}
\toprule
Evaluation Setting & AUROC & Pooled OOF AUC & Brier score & Fold / Pooled ECE$_{{10}}$ & Spec.@$\ge$95\%Sens / NPV \\
\midrule
{chr(10).join(cal_rows)}
\bottomrule
\end{{tabular}}%
}}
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
\caption{{Per-seed five-fold results across three independent seeds (20260715, 20260716, 20260717). R2P-MIL exceeded WSI-only, ABMIL, and TANGLE on 3/3 seeds for MSI AUROC and TMB Pearson $r$ (and w/o Pathway on 3/3 seeds for TMB $r$, 2/3 for MSI).}}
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
            f"{esc(pname)} & {cov} & {fmt(r['fold_mean_pearson_r'])} & {fmt(r['rmse'])} ({fmt(r['zero_reference_rmse'])}) & "
            f"{fmt(r['cp_r'])} & {fmt(r['cp_rho'])} & {fmt(r['cp_shuf'])} \\\\"
        )
    return rf"""
\begin{{table}}[htbp]
\centering
\caption{{Complete 20-Hallmark pathway prediction metrics on held-out TCGA folds and zero-shot CPTAC-COAD (CPTAC-native z-score targets). Targets use all measured genes in each MSigDB set (96.2\% mean TCGA coverage, 100\% CPTAC).}}
\scriptsize
\begin{{tabular}}{{lcccccc}}
\toprule
Hallmark Pathway & TCGA Cov. & TCGA $r$ & TCGA RMSE (Zero) & CPTAC $r$ & CPTAC $\rho$ & CPTAC Shuf. $r$ \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}
"""


def build_table_s7_cms() -> str:
    cms = pd.read_csv(REV_DIR / "wave2_subtypes/w2_2_official_cms_20261216_attempt1/summary.csv")
    order = ["R2P-MIL (bag+20-pathway)", "R2P-MIL (bag)", "w/o Pathway", "TANGLE", "Shuffled RNA"]
    rows = []
    for m in order:
        sub = cms[cms["method"] == m]
        if len(sub) == 0:
            continue
        r = sub.iloc[0]
        rows.append(
            f"{esc(m)} & {fmt(r['macro_auroc_fold_mean'])} $\\pm$ {fmt(r['macro_auroc_fold_sd'])} & "
            f"{fmt(r['auc_CMS1_fold_mean'])} & {fmt(r['auc_CMS2_fold_mean'])} & "
            f"{fmt(r['auc_CMS3_fold_mean'])} & {fmt(r['auc_CMS4_fold_mean'])} \\\\"
        )
    return rf"""
\begin{{table}}[htbp]
\centering
\caption{{Official Synapse TCGA CMS1--4 frozen-embedding linear probes ($n=269/344$ paired patients; five-fold mean $\pm$ SD).}}
\scriptsize
\begin{{tabular}}{{lccccc}}
\toprule
Model / Representation & Macro AUROC & CMS1 & CMS2 & CMS3 & CMS4 \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}
"""


def build_table_s8_routing_hest() -> str:
    rp = pd.read_csv(REV_DIR / "wave2_zero_shot/W2_1_cosine_route_sensitivity/routing_patient_fold_metrics.csv")
    hp = pd.read_csv(REV_DIR / "wave2_zero_shot/W2_1_external_route_evaluation_20261215_attempt3/hest_patient_cluster_summary.csv")
    hz = pd.read_csv(REV_DIR / "wave2_zero_shot/W2_1_external_route_evaluation_20261215_attempt3/hest_zone_patient_cluster_summary.csv")

    vmap = [
        ("learned_dot", r"Learned dot-product ($\tau_p=16$, $\|\mathbf{p}_k\|\approx 0.34$)"),
        ("cosine_tau_0.2", r"Post-hoc cosine routing ($\tau_p=0.2$)"),
        ("cosine_tau_0.1", r"Post-hoc cosine routing ($\tau_p=0.1$)"),
    ]
    rows = []
    for vkey, vlbl in vmap:
        ent = float(rp[rp["route_variant"] == vkey]["mean_normalized_region_entropy"].mean())
        js = float(rp[rp["route_variant"] == vkey]["mean_pairwise_pathway_js"].mean())
        sp_r = float(hp[hp["route_variant"] == vkey]["patient_equal_mean_pearson"].mean())
        emt_auc = float(hz[(hz["route_variant"] == vkey) & (hz["zone"] == "stroma")]["patient_equal_mean_zone_auc"].iloc[0])
        ifn_auc = float(hz[(hz["route_variant"] == vkey) & (hz["zone"] == "immune_rich")]["patient_equal_mean_zone_auc"].iloc[0])
        rows.append(f"{vlbl} & {ent:.3f} & {js:.4f} & {sp_r:.3f} & {emt_auc:.3f} / {ifn_auc:.3f} \\\\")

    return rf"""
\begin{{table}}[htbp]
\centering
\caption{{Prototype diagnostics (mean $|\cos|=0.095$--$0.129$; Jaccard overlap $\rho=0.556$--$0.637$, mean 0.594), TCGA routing entropy/JS, and HEST-1k spatial localization audit (12 CRC Visium slides from \textbf{{4 independent patients}}, 17,392 spots).}}
\scriptsize
\begin{{tabular}}{{lcccc}}
\toprule
Routing Variant & Norm. Entropy & Inter-Pathway JS & HEST Spot $r$ & EMT$\rightarrow$Stroma / IFN-$\gamma\rightarrow$Imm. AUC \\
\midrule
{chr(10).join(rows)}
\bottomrule
\end{{tabular}}
\end{{table}}
"""


def build_table_s9_sensitivity() -> str:
    return r"""
\begin{table}[htbp]
\centering
\caption{Hyperparameter sensitivity (grid scale, $\lambda_{\mathrm{pw}}$, Hallmark-50, batch size via gradient caching) on locked TCGA folds.}
\scriptsize
\resizebox{\textwidth}{!}{%
\begin{tabular}{lccccc}
\toprule
Configuration & TCGA MSI AUC & TMB $r$ & TMB RMSE & Slide$\rightarrow$RNA R@10 & Hallmark Mean $r$ \\
\midrule
Grid 1,792 px ($4\times4$, $\sim$0.45 mm) & 0.864 $\pm$ 0.060 & \textbf{0.642} & \textbf{0.775} & 0.564 & \textbf{0.378} \\
Grid 3,584 px ($8\times8$, $\sim$0.90 mm, default rerun) & \textbf{0.895 $\pm$ 0.064} & 0.608 & 0.803 & 0.555 & 0.366 \\
Grid 7,168 px ($16\times16$, $\sim$1.80 mm) & 0.826 $\pm$ 0.076 & 0.545 & 0.842 & 0.450 & 0.340 \\
$\lambda_{\mathrm{pw}} = 0.05$ / $0.30$ & 0.884 / 0.888 & 0.612 / 0.623 & 0.808 / 0.802 & 0.555 / 0.556 & 0.369 / 0.358 \\
Hallmark-50 / w/o Region RelPos & 0.885 / 0.859 & 0.601 / 0.595 & 0.840 / 0.829 & 0.544 / 0.575 & 0.325 (50) / 0.376 \\
Batch $B=4$ / $16$ / $32$ / $64$ (grad-cached, $\le$40 ep) & \textbf{0.891} / 0.862 / 0.856 / 0.839 & 0.612 / 0.604 / \textbf{0.614} / 0.584 & \textbf{0.805} / 0.816 / 0.811 / 0.850 & 0.558 / 0.567 / 0.526 / \textbf{0.573} & -- \\
\bottomrule
\end{tabular}%
}
\end{table}
"""


def main():
    qc_list = [x.strip() for x in get_20_qc_ids().split(",") if x.strip()]
    qc_lines = " \\\\\n".join(
        r"{\scriptsize\texttt{" + esc(", ".join(qc_list[i:i + 7])) + "}}"
        for i in range(0, len(qc_list), 7)
    )
    tex = rf"""\documentclass[9pt,letterpaper]{{article}}
\usepackage[margin=0.42in]{{geometry}}
\usepackage{{amsmath,amssymb}}
\usepackage{{booktabs}}
\usepackage{{graphicx}}
\usepackage{{placeins}}
\usepackage[hidelinks]{{hyperref}}
\urlstyle{{same}}
\usepackage{{caption}}
\renewcommand{{\thetable}}{{S\arabic{{table}}}}
\renewcommand{{\arraystretch}}{{1.00}}
\captionsetup{{font=scriptsize,labelfont=bf,skip=2pt}}
\setlength{{\textfloatsep}}{{3.5pt}}
\setlength{{\intextsep}}{{3.5pt}}

\begin{{document}}
\begin{{center}}
{{\large\textbf{{Supplementary Material}}}}\\[2pt]
\normalsize Bulk-Transcriptome-Guided Hierarchical Pretraining for Image-Only Molecular Prediction in Colorectal Cancer\\
\footnotesize Yibo Zhang, Weijun Pan, Kaixiang Sun, Yasi Zou, Heng Yang, Liang Zhao, Dexing Zhong, and Yanqing Ding --- IEEE JBHI (JBHI-07180-2026)
\end{{center}}

\noindent\textbf{{Note S1 (Cohort Provenance, Tiling \& QC Exclusions):}} TCGA-COAD/READ contained 616 FFPE patients (625 WSIs); intersecting with legacy HiSeqV2 RNA-seq (380 fresh-frozen primary tumor profiles, TCGA barcode \texttt{{-01}}, $\log_2$-transformed expression as distributed) yielded 364 paired patients (372 WSIs). Twenty paired cases were excluded prior to modeling because their slides lacked native MPP metadata (which would otherwise have required an unverified fallback spacing of $\mathrm{{mpp}}=0.2325$), leaving 344 patients (352 WSIs). TRIDENT v0.3.0 performed automated tissue segmentation and $20\times$ resampling to extract UNI2-h features ($224\times224$ px, level-0 stride 448 px, overlap 0; 3,584-px region side length 0.833--0.944 mm [median 0.903 mm] TCGA, 0.896 mm CPTAC). Official CMS labels used Synapse \texttt{{syn4978511}}; TCGA mutation labels used the supplied gene-level table (wild-type negative, missing retained), while CPTAC-COAD (\texttt{{coad\_cptac\_2019}}) used \texttt{{MSI\_STATUS}} and coded mutation positivity as $\ge 1$ supplied MAF record without additional variant-class filtering (limiting direct cross-cohort comparison); CPTAC STAR RNA-seq used $\log_2(1+\mathrm{{TPM}})$. Excluded 20 paired QC IDs:\\
{qc_lines}.

\begin{{table}}[htbp]
\centering
\caption{{Data provenance, tiling specifications, and cohort filtering summary.}}
\scriptsize
\begin{{tabular}}{{p{{2.35cm}}p{{14.1cm}}}}
\toprule
Item & Specification \\
\midrule
TCGA filtering & 616 FFPE pts (625 WSIs) $\rightarrow$ 364 paired with HiSeqV2 (380 RNA) $\rightarrow$ 344 post-QC (352 WSIs); 328 MSI, 328 TMB (324 overlap) \\
Tiling & TRIDENT v0.3.0, UNI2-h (1,536-d), $20\times$, $224\times224$ px, level-0 stride 448 px, overlap 0; 3,584-px bins ($\sim$0.90 mm) \\
External cohorts & CPTAC-COAD (106 pts / 223 WSIs), PAIP 2020 (47 WSIs), SurGen SR1482 (81 / 118 WSIs, exploratory) \& SR386 (84 / 84), HEST-1k (4 pts / 12 slides) \\
CPTAC limitation & GDC returned no slide-level tissue-type records matchable to TCIA SVS filenames; all 106 cases are Primary Tumor \\
\bottomrule
\end{{tabular}}
\end{{table}}

{build_table_s2_compact_folds()}
{build_table_s3_tmb()}
{build_table_s4_strata_cal()}
{build_table_s5_seeds()}
{build_table_s6_hallmarks()}
{build_table_s7_cms()}
{build_table_s8_routing_hest()}
{build_table_s9_sensitivity()}

\FloatBarrier
\vspace{{2pt}}
{{\footnotesize\noindent\textbf{{Note S2 (Code Repository \& Compute Accounting):}} Core model (\texttt{{RegionHierPathwayMIL}} in \nolinkurl{{src/core/train_region_molecular_guided.py}}; Fourier/RelPos blocks in \nolinkurl{{src/wsi/habmil.py}}), training, fold-local RNA preprocessing (\nolinkurl{{src/core/prepare_fold_local_rna.py}} reproduces inner splits and scalers from public HiSeqV2 + MSigDB Hallmark v2023.2 GMT \nolinkurl{{8ff1f036f0988c99}}), evaluation, revision-experiment, and figure scripts, outer five-fold manifests, 35-checkpoint inner train/val/test class counts (\nolinkurl{{manifests/tcga_inner_split_counts.csv}}), the 20-case QC audit, \nolinkurl{{fold0.pt}} SHA-256 prefix (\nolinkurl{{5ecf455fb3643961}}), and audited summary CSVs are available at \url{{https://github.com/huo-yan-nan-hai/R2P-MIL}} (release tag \texttt{{jbhi-revision}}). Honoring our original commitment, trained aggregation checkpoints and patient-level predictions will be archived and released upon acceptance (and can be provided on request during review). On one RTX A6000 (48 GiB), R2P-MIL uses 1.89M params, 3.44 GiB peak VRAM, and 8.57 ms/case inference (47 PAIP slides), vs. 1.05M / 0.88 GiB / 4.89 ms for ABMIL, 1.89M / 1.17 GiB / 9.18 ms for WSI-only, 7.09M / 9.35 GiB / 24.95 ms for TANGLE, and 22.55 ms for TransMIL.\par}}

\end{{document}}
"""
    out_tex = OUT_DIR / "Supplementary_Material.tex"
    out_tex.write_text(tex, encoding="utf-8")
    print(f"Wrote {out_tex}")


if __name__ == "__main__":
    main()
