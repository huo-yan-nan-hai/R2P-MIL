#!/usr/bin/env python
"""Audit fold-local R2P-MIL OOF predictions for 20 Hallmark pathways."""

from __future__ import annotations

import hashlib
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import mean_squared_error


SCRIPT_DIR = Path(__file__).resolve().parent
REVISION_DIR = SCRIPT_DIR.parent
DRAFT_DIR = REVISION_DIR.parent
EVIDENCE_DIR = DRAFT_DIR / "evidence"
OUTPUT_DIR = REVISION_DIR / "wave1_local_stats" / "1A_6_hallmark_specificity"
FOLD_FILE = EVIDENCE_DIR / "patient_reference" / "paired_5fold.csv"
PRED_DIR = EVIDENCE_DIR / "foldlocal_verified" / "r2p_foldlocal" / "pathway_oof"
EXPECTED_FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
GMT_SHA256 = "8ff1f036f0988c99d42cf9e5ea24d355f10b8ece5e0d4f6edf26a0458f480780"
RNA_SHA256 = "034a69358bc1c52463de25dd646739dec04c8110cb9b3249b33a9b0c12353eb6"

GENE_COVERAGE = {
    "HALLMARK_APICAL_JUNCTION": (200, 192),
    "HALLMARK_APOPTOSIS": (161, 158),
    "HALLMARK_COMPLEMENT": (200, 195),
    "HALLMARK_DNA_REPAIR": (150, 139),
    "HALLMARK_E2F_TARGETS": (200, 187),
    "HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION": (200, 194),
    "HALLMARK_G2M_CHECKPOINT": (200, 184),
    "HALLMARK_GLYCOLYSIS": (200, 195),
    "HALLMARK_HYPOXIA": (200, 190),
    "HALLMARK_IL2_STAT5_SIGNALING": (199, 193),
    "HALLMARK_IL6_JAK_STAT3_SIGNALING": (87, 87),
    "HALLMARK_INFLAMMATORY_RESPONSE": (200, 197),
    "HALLMARK_INTERFERON_GAMMA_RESPONSE": (200, 195),
    "HALLMARK_KRAS_SIGNALING_DN": (200, 188),
    "HALLMARK_KRAS_SIGNALING_UP": (200, 193),
    "HALLMARK_MTORC1_SIGNALING": (200, 191),
    "HALLMARK_MYC_TARGETS_V1": (200, 187),
    "HALLMARK_P53_PATHWAY": (200, 190),
    "HALLMARK_PI3K_AKT_MTOR_SIGNALING": (105, 104),
    "HALLMARK_TNFA_SIGNALING_VIA_NFKB": (200, 196),
}


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def correlation(x: np.ndarray, y: np.ndarray, method: str) -> float:
    result = pearsonr(x, y).statistic if method == "pearson" else spearmanr(x, y).statistic
    return float(result)


def calculate_metrics(frame: pd.DataFrame, scope: str) -> dict:
    y = frame["y_true"].to_numpy(dtype=float)
    pred = frame["prediction"].to_numpy(dtype=float)
    zero_rmse = float(np.sqrt(np.mean(y**2)))
    model_rmse = float(np.sqrt(mean_squared_error(y, pred)))
    return {
        "scope": scope,
        "n": int(len(frame)),
        "pearson_r": correlation(y, pred, "pearson"),
        "spearman_rho": correlation(y, pred, "spearman"),
        "rmse": model_rmse,
        "mae": float(np.mean(np.abs(y - pred))),
        "zero_reference_rmse": zero_rmse,
        "rmse_reduction_vs_zero": float(zero_rmse - model_rmse),
        "relative_rmse_reduction_vs_zero": float((zero_rmse - model_rmse) / zero_rmse),
        "r2_vs_fold_training_mean": float(1.0 - np.sum((y - pred) ** 2) / np.sum(y**2)),
        "target_mean": float(np.mean(y)),
        "target_sd": float(np.std(y, ddof=1)),
        "prediction_mean": float(np.mean(pred)),
        "prediction_sd": float(np.std(pred, ddof=1)),
    }


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    status_path = OUTPUT_DIR / "run_status.json"
    input_paths = [FOLD_FILE, *(PRED_DIR / f"fold{fold}_predictions.csv" for fold in range(5))]
    protocol = {
        "experiment": "Wave 1A.6 fold-local 20-Hallmark OOF specificity and zero-reference analysis",
        "created_utc": now_utc(),
        "outer_fold_sha256_expected": EXPECTED_FOLD_SHA256,
        "gene_coverage_source": {
            "msigdb_file": "resources/msigdb/h.all.v2023.2.Hs.symbols.gmt",
            "msigdb_sha256": GMT_SHA256,
            "rna_file": "data/tcga_crc_multimodal_step1_20260707/rna_case_expression_hiseqv2_log2.tsv.gz",
            "rna_sha256": RNA_SHA256,
            "measured_gene_universe_n": 20530,
            "coverage_computation": "per pathway, unique GMT symbols intersected with RNA expression matrix column symbols",
            "coverage_values_read_only_verified_on_remote": True,
        },
        "zero_reference": "prediction=0 on the fold-training-standardized target scale; this corresponds to the pathway mean in the corresponding pretraining inner-training subset, not the held-out-fold mean",
        "cross_pathway_matrix": "Pearson correlation between each true pathway target and every pathway prediction across the pooled outer-fold OOF patients; diagonal entries are matched pathway pairs",
        "validation": "one prediction per (fold, case_id, pathway); each case belongs to its locked outer fold; complete 20 pathways per patient; all five folds represented",
        "input_sha256": {str(path): sha256(path) for path in input_paths},
        "software": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__},
        "gpu_used": False,
        "manuscript_tex_modified": False,
    }
    write_json(OUTPUT_DIR / "protocol.json", protocol)
    write_json(status_path, {"status": "running", "started_utc": now_utc(), "outputs": []})

    try:
        fold_hash = sha256(FOLD_FILE)
        if fold_hash != EXPECTED_FOLD_SHA256:
            raise ValueError(f"Locked outer-fold hash mismatch: {fold_hash}")
        folds = pd.read_csv(FOLD_FILE, dtype={"case_id": str})
        folds["case_id"] = folds["case_id"].str.strip()
        folds["fold"] = pd.to_numeric(folds["fold"], errors="raise").astype(int)
        if folds["case_id"].duplicated().any() or set(folds["fold"].unique()) != set(range(5)):
            raise ValueError("Locked fold manifest has duplicate cases or unexpected fold IDs")
        fold_lookup = folds.set_index("case_id")["fold"]

        predictions = []
        for fold in range(5):
            path = PRED_DIR / f"fold{fold}_predictions.csv"
            frame = pd.read_csv(path, dtype={"case_id": str, "pathway": str})
            required = {"fold", "case_id", "pathway", "y_true", "prediction"}
            if not required.issubset(frame.columns):
                raise ValueError(f"Missing columns in {path}: {sorted(required - set(frame.columns))}")
            frame["case_id"] = frame["case_id"].str.strip()
            frame["fold"] = pd.to_numeric(frame["fold"], errors="raise").astype(int)
            frame["y_true"] = pd.to_numeric(frame["y_true"], errors="raise")
            frame["prediction"] = pd.to_numeric(frame["prediction"], errors="raise")
            if set(frame["fold"].unique()) != {fold}:
                raise ValueError(f"Fold ID mismatch in {path}")
            if frame.duplicated(["fold", "case_id", "pathway"]).any():
                raise ValueError(f"Duplicate fold/case/pathway rows in {path}")
            if not frame["case_id"].isin(fold_lookup.index).all():
                raise ValueError(f"Unknown patient IDs in {path}")
            if not np.array_equal(frame["case_id"].map(fold_lookup).to_numpy(dtype=int), frame["fold"].to_numpy()):
                raise ValueError(f"Patient fold assignment differs from locked manifest in {path}")
            if set(frame["pathway"].unique()) != set(GENE_COVERAGE):
                raise ValueError(f"Pathway set mismatch in {path}")
            per_case = frame.groupby("case_id")["pathway"].agg(list)
            if not per_case.map(lambda names: len(names) == 20 and len(set(names)) == 20).all():
                raise ValueError(f"Incomplete 20-pathway records in {path}")
            predictions.append(frame)

        pred = pd.concat(predictions, ignore_index=True)
        if pred.duplicated(["fold", "case_id", "pathway"]).any():
            raise ValueError("Duplicate OOF key after concatenating folds")
        predicted_cases = set(pred["case_id"])
        if predicted_cases != set(fold_lookup.index):
            raise ValueError(
                f"OOF patient coverage mismatch: prediction={len(predicted_cases)}, manifest={len(fold_lookup)}"
            )
        if len(pred) != len(predicted_cases) * 20:
            raise ValueError("Unexpected OOF row count")

        fold_rows = []
        for (fold, pathway), group in pred.groupby(["fold", "pathway"], sort=True):
            row = calculate_metrics(group, f"fold{int(fold)}")
            row["fold"] = int(fold)
            row["pathway"] = pathway
            row["zero_reference_r2"] = row.pop("r2_vs_fold_training_mean")
            fold_rows.append(row)
        fold_metrics = pd.DataFrame(fold_rows)

        pooled_rows = []
        for pathway, group in pred.groupby("pathway", sort=True):
            pooled = calculate_metrics(group, "pooled_oof")
            per_fold = fold_metrics.loc[fold_metrics["pathway"].eq(pathway)]
            row = {"pathway": pathway, **pooled}
            row["zero_reference_r2"] = row.pop("r2_vs_fold_training_mean")
            for metric in ["pearson_r", "spearman_rho", "rmse", "mae", "zero_reference_rmse", "rmse_reduction_vs_zero", "relative_rmse_reduction_vs_zero", "zero_reference_r2"]:
                row[f"fold_mean_{metric}"] = float(per_fold[metric].mean())
                row[f"fold_sd_{metric}"] = float(per_fold[metric].std(ddof=1))
            row["gmt_gene_count"] = int(GENE_COVERAGE[pathway][0])
            row["measured_gene_count"] = int(GENE_COVERAGE[pathway][1])
            row["measured_gene_coverage"] = float(GENE_COVERAGE[pathway][1] / GENE_COVERAGE[pathway][0])
            pooled_rows.append(row)
        metrics = pd.DataFrame(pooled_rows)

        wide_true = pred.pivot(index="case_id", columns="pathway", values="y_true").sort_index()
        wide_pred = pred.pivot(index="case_id", columns="pathway", values="prediction").sort_index()
        pathways = sorted(GENE_COVERAGE)
        true_pred_matrix = pd.DataFrame(index=pathways, columns=pathways, dtype=float)
        for true_pathway in pathways:
            for pred_pathway in pathways:
                true_pred_matrix.loc[true_pathway, pred_pathway] = correlation(
                    wide_true[true_pathway].to_numpy(dtype=float),
                    wide_pred[pred_pathway].to_numpy(dtype=float),
                    "pearson",
                )
        true_pred_matrix.index.name = "true_pathway"
        true_pred_matrix.to_csv(OUTPUT_DIR / "cross_pathway_pearson_matrix.csv", float_format="%.8f")

        diagonal = np.diag(true_pred_matrix.to_numpy(dtype=float))
        offdiag = true_pred_matrix.to_numpy(dtype=float)[~np.eye(20, dtype=bool)]
        correlation_summary = {
            "matched_diagonal_mean": float(diagonal.mean()),
            "matched_diagonal_median": float(np.median(diagonal)),
            "off_diagonal_mean": float(offdiag.mean()),
            "off_diagonal_mean_absolute": float(np.abs(offdiag).mean()),
            "off_diagonal_max_absolute": float(np.abs(offdiag).max()),
            "diagonal_minus_off_diagonal_mean": float(diagonal.mean() - offdiag.mean()),
            "diagonal_minus_off_diagonal_mean_absolute": float(diagonal.mean() - np.abs(offdiag).mean()),
        }

        coverage = pd.DataFrame([
            {
                "pathway": pathway,
                "gmt_gene_count": gmt_n,
                "measured_gene_count": measured_n,
                "measured_gene_coverage": measured_n / gmt_n,
                "msigdb_gmt_sha256": GMT_SHA256,
                "rna_expression_sha256": RNA_SHA256,
            }
            for pathway, (gmt_n, measured_n) in GENE_COVERAGE.items()
        ]).sort_values("pathway")
        coverage.to_csv(OUTPUT_DIR / "hallmark_gene_coverage.csv", index=False, float_format="%.8f")
        fold_metrics.sort_values(["pathway", "fold"]).to_csv(OUTPUT_DIR / "fold_metrics.csv", index=False, float_format="%.8f")
        metrics.sort_values("pathway").to_csv(OUTPUT_DIR / "metrics.csv", index=False, float_format="%.8f")

        pred["residual"] = pred["prediction"] - pred["y_true"]
        pred["abs_error"] = pred["residual"].abs()
        pred["squared_error"] = pred["residual"] ** 2
        pred["zero_reference_prediction"] = 0.0
        pred.to_csv(OUTPUT_DIR / "predictions.csv", index=False, float_format="%.8f")

        summary = {
            "status": "completed",
            "n_patients": int(len(predicted_cases)),
            "n_folds": 5,
            "n_pathways": 20,
            "n_prediction_rows": int(len(pred)),
            "fold_patient_counts": {str(k): int(v) for k, v in pred.groupby("fold")["case_id"].nunique().items()},
            "mean_pooled_pearson_r": float(metrics["pearson_r"].mean()),
            "mean_fold_pearson_r": float(metrics["fold_mean_pearson_r"].mean()),
            "mean_fold_pearson_sd": float(metrics["fold_sd_pearson_r"].mean()),
            "mean_pooled_spearman_rho": float(metrics["spearman_rho"].mean()),
            "mean_fold_spearman_rho": float(metrics["fold_mean_spearman_rho"].mean()),
            "mean_pooled_rmse": float(metrics["rmse"].mean()),
            "mean_fold_rmse": float(metrics["fold_mean_rmse"].mean()),
            "mean_pooled_zero_reference_rmse": float(metrics["zero_reference_rmse"].mean()),
            "mean_pooled_rmse_reduction_vs_zero": float(metrics["rmse_reduction_vs_zero"].mean()),
            "mean_pooled_relative_rmse_reduction_vs_zero": float(metrics["relative_rmse_reduction_vs_zero"].mean()),
            "mean_pooled_zero_reference_r2": float(metrics["zero_reference_r2"].mean()),
            "cross_pathway_specificity": correlation_summary,
            "top_5_pooled_pearson": metrics.nlargest(5, "pearson_r")["pathway"].tolist(),
            "bottom_5_pooled_pearson": metrics.nsmallest(5, "pearson_r")["pathway"].tolist(),
            "interpretation_caveat": "Fold-mean metrics and pooled OOF metrics are both descriptive and differ in estimand. The zero reference is fold-training-mean prediction under fold-local standardization. Cross-pathway correlations may reflect biological co-expression and are not a causal localization test.",
        }
        write_json(OUTPUT_DIR / "summary.json", summary)
        write_json(status_path, {
            "status": "completed",
            "started_utc": json.loads(status_path.read_text(encoding="utf-8"))["started_utc"],
            "completed_utc": now_utc(),
            "outputs": [
                "protocol.json", "run_status.json", "metrics.csv", "fold_metrics.csv",
                "predictions.csv", "summary.json", "cross_pathway_pearson_matrix.csv",
                "hallmark_gene_coverage.csv",
            ],
        })
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        write_json(status_path, {
            "status": "failed",
            "updated_utc": now_utc(),
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        })
        raise


if __name__ == "__main__":
    raise SystemExit(main())
