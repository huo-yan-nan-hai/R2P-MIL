import os
﻿#!/usr/bin/env python3
from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


CRC_ROOT = Path(os.environ.get("DATA_ROOT", ".")) / "CRC"
STEP1 = CRC_ROOT / "data" / "tcga_crc_multimodal_step1_20260707"
BASE_STEP2 = CRC_ROOT / "data" / "tcga_crc_multimodal_step2_20260712_exclude_bad25"
OUT = CRC_ROOT / "data" / "tcga_crc_multimodal_step2_20260714_hallmark_hvg_exclude_bad25"
HALLMARK_GMT = CRC_ROOT / "resources" / "msigdb" / "h.all.v2023.2.Hs.symbols.gmt"


INTERFERENCE_EXACT = {
    "XIST",
    "TSIX",
    "RPS4Y1",
    "DDX3Y",
    "KDM5D",
    "EIF1AY",
    "UTY",
    "ZFY",
    "USP9Y",
    "TMSB4Y",
    "NLGN4Y",
    "PRKY",
    "SRY",
    "AMELY",
    "PCDH11Y",
    "KDM5C",
}
INTERFERENCE_PATTERNS = [
    re.compile(r"^MT-", re.I),
    re.compile(r"^MTRNR", re.I),
    re.compile(r"^RPL\d", re.I),
    re.compile(r"^RPS\d", re.I),
    re.compile(r"^RPLP\d", re.I),
    re.compile(r"^HB[ABDEGQMZ]", re.I),
    re.compile(r"^TTTY", re.I),
    re.compile(r"^CYORF", re.I),
]


def zscore(df: pd.DataFrame) -> pd.DataFrame:
    out = df.astype(float).copy()
    std = out.std(axis=0, ddof=0).replace(0, np.nan)
    out = (out - out.mean(axis=0)) / std
    return out.replace([np.inf, -np.inf], np.nan).fillna(0.0)


def read_gmt(path: Path) -> dict[str, list[str]]:
    gene_sets: dict[str, list[str]] = {}
    with path.open() as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            name = parts[0]
            genes = sorted({g.upper() for g in parts[2:] if g})
            gene_sets[name] = genes
    if not gene_sets:
        raise RuntimeError(f"No gene sets parsed from {path}")
    return gene_sets


def hallmark_scores(expr: pd.DataFrame, gene_sets: dict[str, list[str]]) -> tuple[pd.DataFrame, dict]:
    z = zscore(expr)
    upper_to_col = {c.upper(): c for c in z.columns}
    out = pd.DataFrame(index=expr.index)
    used: dict[str, list[str]] = {}
    for name, genes in gene_sets.items():
        cols = [upper_to_col[g] for g in genes if g in upper_to_col]
        used[name] = cols
        out[name] = z[cols].mean(axis=1) if cols else np.nan
    out.index.name = "case_id"
    return out, used


def is_interference_gene(gene: str) -> bool:
    g = gene.upper()
    if g in INTERFERENCE_EXACT:
        return True
    return any(p.match(g) for p in INTERFERENCE_PATTERNS)


def vst_hvg(expr: pd.DataFrame, n_top: int = 1024, n_bins: int = 20) -> pd.DataFrame:
    """Dependency-free VST-style HVG selection.

    This follows the same idea as Seurat/scanpy HVG selection: remove obvious
    nuisance genes, model expected variance as a function of mean expression by
    mean bins, and rank genes by variance residual rather than raw variance.
    """
    x = expr.astype(float)
    means = x.mean(axis=0)
    vars_ = x.var(axis=0, ddof=1)
    stats = pd.DataFrame({"gene": x.columns, "mean": means.values, "variance": vars_.values})
    stats = stats.replace([np.inf, -np.inf], np.nan).dropna()
    stats = stats[stats["variance"] > 0].copy()
    stats["is_interference"] = stats["gene"].map(is_interference_gene)
    stats = stats[~stats["is_interference"]].copy()
    stats["mean_rank"] = stats["mean"].rank(method="first")
    n_bins = min(n_bins, max(2, len(stats) // 100))
    stats["mean_bin"] = pd.qcut(stats["mean_rank"], q=n_bins, labels=False, duplicates="drop")

    residuals = []
    expected = []
    for _, sub in stats.groupby("mean_bin", sort=True):
        med = float(sub["variance"].median())
        mad = float(np.median(np.abs(sub["variance"] - med)))
        scale = mad * 1.4826 if mad > 0 else float(sub["variance"].std(ddof=0))
        if not np.isfinite(scale) or scale <= 0:
            scale = 1.0
        residuals.append((sub["variance"] - med) / scale)
        expected.append(pd.Series(med, index=sub.index))
    stats["vst_residual"] = pd.concat(residuals).sort_index()
    stats["expected_variance_bin_median"] = pd.concat(expected).sort_index()
    stats = stats.sort_values(["vst_residual", "variance"], ascending=False).reset_index(drop=True)
    stats["rank"] = np.arange(1, len(stats) + 1)
    return stats


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    paired = pd.read_csv(BASE_STEP2 / "paired_wsi_rna_case_manifest.csv")
    case_ids = paired["case_id"].astype(str).tolist()
    expr = pd.read_csv(STEP1 / "rna_case_expression_hiseqv2_log2.tsv.gz", sep="\t", index_col=0)
    expr_paired = expr.loc[case_ids]

    # Copy clean-bad25 manifests/folds first.
    for name in [
        "paired_wsi_rna_case_manifest.csv",
        "wsi_slide_feature_manifest.csv",
        "paired_5fold.csv",
        "paired_pretrain_train_val_test_split.csv",
        "task_case_folds.csv",
        "exclude_bad25_audit.json",
    ]:
        shutil.copy2(BASE_STEP2 / name, OUT / name)

    gene_sets = read_gmt(HALLMARK_GMT)
    hallmark_raw, used = hallmark_scores(expr_paired, gene_sets)
    hallmark_raw.to_csv(OUT / "pathway_targets_paired_raw.csv")
    zscore(hallmark_raw).to_csv(OUT / "pathway_targets_paired_zscore.csv")
    (OUT / "hallmark_gene_intersections.json").write_text(json.dumps(used, indent=2))

    hvg_stats = vst_hvg(expr_paired, n_top=1024)
    top_genes = hvg_stats.head(1024)["gene"].tolist()
    expr_top_z = zscore(expr_paired[top_genes])
    expr_top_z.to_csv(OUT / "rna_hvg_vst_1024_paired_zscore.tsv.gz", sep="\t", compression="gzip")
    expr_top_z.to_csv(OUT / "rna_top_variable_1024_paired_zscore.tsv.gz", sep="\t", compression="gzip")
    hvg_stats.to_csv(OUT / "rna_hvg_vst_gene_stats.csv", index=False)
    hvg_stats.head(1024).to_csv(OUT / "rna_hvg_vst_1024_genes.csv", index=False)

    audit = {
        "source_base_step2": str(BASE_STEP2),
        "out": str(OUT),
        "n_cases": int(len(case_ids)),
        "hallmark_gmt": str(HALLMARK_GMT),
        "n_hallmark_sets": int(len(gene_sets)),
        "n_hallmark_targets": int(hallmark_raw.shape[1]),
        "hvg_method": "dependency-free Seurat-v3/VST-style mean-binned variance residual, not raw variance",
        "n_hvg_selected": int(len(top_genes)),
        "n_genes_input": int(expr_paired.shape[1]),
        "n_genes_after_interference_filter": int(len(hvg_stats)),
        "interference_filter_exact": sorted(INTERFERENCE_EXACT),
        "interference_filter_patterns": [p.pattern for p in INTERFERENCE_PATTERNS],
        "first_20_hvg_genes": top_genes[:20],
    }
    (OUT / "step2_hallmark_hvg_audit.json").write_text(json.dumps(audit, indent=2))
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
