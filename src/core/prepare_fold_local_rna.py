#!/usr/bin/env python3
"""Train-only RNA selection and Hallmark targets for the locked outer folds."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(os.environ.get("DATA_ROOT", ".")) / "CRC"
PROJECT = ROOT / "projects/02_tcga_multimodal_mol_guided"
STEP2 = ROOT / "data/tcga_crc_multimodal_step2_20260717_hallmark20_hvg_exclude_bad25"
OUT = ROOT / "results/jbhi_resubmission/fold_local_rna"
os.environ["TCGA_CRC_STEP2_DIR"] = str(STEP2)
for _p in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[2], PROJECT / "scripts", ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
import train_region_molecular_guided as regional
import prepare_tcga_multimodal_step2_hallmark_hvg as preprocessing


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description="Prepare strictly fold-local TCGA RNA HVGs and 20-Hallmark targets.")
    parser.parse_args()
    fold_file = STEP2 / "paired_5fold.csv"
    expected = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
    if sha256(fold_file) != expected:
        raise ValueError("Locked patient folds changed")
    folds = pd.read_csv(fold_file)
    expression_path = ROOT / "data/tcga_crc_multimodal_step1_20260707/rna_case_expression_hiseqv2_log2.tsv.gz"
    expression = pd.read_csv(expression_path, sep="\t", index_col=0).loc[folds.case_id].astype(float)
    if not np.isfinite(expression.to_numpy()).all():
        raise ValueError("RNA expression contains nonfinite values")
    pathway_names = pd.read_csv(STEP2 / "pathway_targets_paired_raw.csv", nrows=0).columns.tolist()[1:]
    if len(pathway_names) != 20:
        raise ValueError("Expected the fixed 20-pathway panel")
    gene_sets = preprocessing.read_gmt(ROOT / "resources/msigdb/h.all.v2023.2.Hs.symbols.gmt")
    lookup = {name.upper(): name for name in expression.columns}
    intersections = {name: [lookup[g] for g in gene_sets[name] if g in lookup] for name in pathway_names}
    OUT.mkdir(parents=True, exist_ok=True)
    for fold in range(5):
        heldout = folds.loc[folds.fold == fold, "case_id"].tolist()
        outer_train = folds.loc[folds.fold != fold, "case_id"].tolist()
        train, val = regional.split_inner_train_val(outer_train, 0.15, 20260715 + 1009 * fold)
        if set(train) & (set(val) | set(heldout)):
            raise ValueError("Partition overlap")
        directory = OUT / f"fold{fold}"
        directory.mkdir(parents=True, exist_ok=True)
        hvg_stats = preprocessing.vst_hvg(expression.loc[train], n_top=1024)
        genes = hvg_stats.gene.iloc[:1024].tolist()
        mean = expression.loc[train].mean(axis=0)
        std = expression.loc[train].std(axis=0, ddof=0).replace(0, 1.0)
        gene_z = (expression - mean) / std
        rna = gene_z[genes].copy()
        pathways = pd.DataFrame({name: gene_z[columns].mean(axis=1) for name, columns in intersections.items()},
                                index=expression.index)
        p_mean = pathways.loc[train].mean(axis=0)
        p_std = pathways.loc[train].std(axis=0, ddof=0).replace(0, 1.0)
        pathways = (pathways - p_mean) / p_std
        rna.to_csv(directory / "rna_input.tsv.gz", sep="\t", index_label="case_id")
        pathways.to_csv(directory / "pathway_targets.csv", index_label="case_id")
        hvg_stats.to_csv(directory / "hvg_training_statistics.csv", index=False)
        np.savez_compressed(directory / "scalers.npz", genes=expression.columns.to_numpy(str),
                            gene_mean=mean.to_numpy(), gene_std=std.to_numpy(),
                            pathway_names=np.asarray(pathway_names), pathway_mean=p_mean.to_numpy(),
                            pathway_std=p_std.to_numpy(), selected_genes=np.asarray(genes))
        manifest = {
            "fold": fold, "outer_fold_sha256": expected, "train_cases": train, "validation_cases": val,
            "heldout_cases": heldout, "n_selected_genes": 1024, "pathway_names": pathway_names,
            "gene_intersections": intersections, "source_expression_sha256": sha256(expression_path),
            "fit_scope": "pretraining inner-training patients only",
            "hvg_selection_uses_heldout_patients": False, "gene_scaler_uses_heldout_patients": False,
            "pathway_scaler_uses_heldout_patients": False,
            "rna_input_sha256": sha256(directory / "rna_input.tsv.gz"),
            "pathway_targets_sha256": sha256(directory / "pathway_targets.csv"),
            "preparation_script_sha256": sha256(__file__),
        }
        (directory / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print(f"RNA fold={fold}, train={len(train)}, validation={len(val)}, heldout={len(heldout)}, genes=1024", flush=True)
    (OUT / "completion.json").write_text(json.dumps({"status": "completed", "outer_fold_sha256": expected,
                                                    "n_folds": 5, "n_pathways": 20}, indent=2))


if __name__ == "__main__":
    main()
