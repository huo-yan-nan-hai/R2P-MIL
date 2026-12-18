#!/usr/bin/env python3
"""Post-inference CPTAC Hallmark evaluation using source-fold RNA scalers."""
from __future__ import annotations
import os

import argparse
import hashlib
import json
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(os.environ.get("DATA_ROOT", ".")) / "CRC"
PUBLIC = Path("/home/datasets/public_datasets/CRC_public_dataset/multimodal/CPTAC_COAD_WSI_RNA")
RNA_MANIFEST = PUBLIC / "manifests/cptac_coad_wsi_rna_case_manifest.csv"
RNA_ROOT = PUBLIC / "RNA_Seq_STAR_Counts"
FOLD_LOCAL = ROOT / "results/jbhi_resubmission/fold_local_rna"
INFERENCE = ROOT / "results/jbhi_major_revision_20261214/wave1_zero_shot/1B_3_cptac_hallmark_frozen"
OUT_DIR = ROOT / "results/jbhi_major_revision_20261214/wave1_zero_shot/1B_3_cptac_hallmark_evaluation"
BOOTSTRAP_REPLICATES = 5000
BOOTSTRAP_SEED = 20261214
METHODS = ["R2P-MIL", "w/o Global", "w/o Region", "Shuffled RNA"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path: Path, payload: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(json_safe(payload), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def spearman(x: np.ndarray, y: np.ndarray) -> float:
    return pearson(pd.Series(x).rank(method="average").to_numpy(), pd.Series(y).rank(method="average").to_numpy())


def rmse(x: np.ndarray, y: np.ndarray) -> float:
    return float(np.sqrt(np.mean((x - y) ** 2)))


def safe_mean(values) -> float | None:
    array = np.asarray(list(values), dtype=np.float64)
    finite = array[np.isfinite(array)]
    return float(finite.mean()) if len(finite) else None


def validate_inference() -> tuple[pd.DataFrame, pd.DataFrame, dict, dict]:
    required = ["protocol.json", "run_status.json", "summary.json", "feature_manifest.csv", "fold_predictions.csv", "predictions.csv"]
    if any(not (INFERENCE / name).is_file() for name in required):
        raise FileNotFoundError("A required label-free frozen-inference artifact is missing")
    protocol = json.loads((INFERENCE / "protocol.json").read_text(encoding="utf-8"))
    status = json.loads((INFERENCE / "run_status.json").read_text(encoding="utf-8"))
    summary = json.loads((INFERENCE / "summary.json").read_text(encoding="utf-8"))
    expected_status = "CPTAC_HALLMARK_FROZEN_INFERENCE_COMPLETE_NO_RNA_NO_LABELS"
    if status.get("status") != expected_status or summary.get("status") != expected_status:
        raise ValueError("Frozen inference is not marked complete")
    if status.get("rna_read") is not False or status.get("labels_read") is not False or summary.get("rna_read") is not False or summary.get("labels_read") is not False:
        raise ValueError("Inference artifact violates the no-RNA/no-labels contract")
    if protocol.get("status") != "LOCKED_BEFORE_FROZEN_INFERENCE" or protocol.get("target_rna_read") is not False or protocol.get("outcome_labels_read") is not False:
        raise ValueError("Inference protocol lock is invalid")
    for name, expected in summary.get("output_sha256", {}).items():
        if sha256(INFERENCE / name) != expected:
            raise ValueError(f"Frozen inference output hash mismatch: {name}")
    manifest = pd.read_csv(INFERENCE / "feature_manifest.csv", dtype={"case_id": str, "patient_id": str})
    predictions = pd.read_csv(INFERENCE / "fold_predictions.csv", dtype={"case_id": str, "patient_id": str, "method": str, "pathway": str})
    if len(manifest) != 106 or manifest["case_id"].duplicated().any() or manifest["patient_id"].duplicated().any():
        raise ValueError("Frozen feature manifest has invalid patient coverage")
    pathways = protocol.get("pathway_names", [])
    if len(pathways) != 20 or len(predictions) != 106 * 5 * len(METHODS) * 20:
        raise ValueError("Frozen pathway prediction row count/pathway panel is invalid")
    if predictions.duplicated(["case_id", "fold", "method", "pathway"]).any():
        raise ValueError("Duplicate frozen pathway predictions")
    if set(predictions["case_id"]) != set(manifest["case_id"]) or set(predictions["method"]) != set(METHODS):
        raise ValueError("Frozen prediction case/method set differs from the inference lock")
    if set(pd.to_numeric(predictions["fold"], errors="raise").astype(int)) != set(range(5)):
        raise ValueError("Frozen prediction folds differ from the five-fold lock")
    if set(predictions["pathway"]) != set(pathways):
        raise ValueError("Frozen prediction pathways differ from the locked order")
    if not np.isfinite(pd.to_numeric(predictions["prediction"], errors="raise").to_numpy(dtype=np.float64)).all():
        raise ValueError("Nonfinite frozen pathway prediction")
    return manifest, predictions, protocol, summary


def load_source_scalers(pathway_names: list[str], expected_hashes: dict[str, str]):
    sources = []
    for fold in range(5):
        scaler_path = FOLD_LOCAL / f"fold{fold}" / "scalers.npz"
        manifest_path = FOLD_LOCAL / f"fold{fold}" / "manifest.json"
        expected = expected_hashes.get(str(scaler_path))
        if not expected or sha256(scaler_path) != expected:
            raise ValueError(f"Fold-local source scaler hash changed: fold{fold}")
        source_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if int(source_manifest.get("fold", -1)) != fold or source_manifest.get("pathway_names") != pathway_names:
            raise ValueError(f"Source scaler/manifest pathway contract mismatch in fold {fold}")
        with np.load(scaler_path, allow_pickle=False) as data:
            genes = data["genes"].astype(str)
            means = data["gene_mean"].astype(np.float64)
            stds = data["gene_std"].astype(np.float64)
            saved_pathways = data["pathway_names"].astype(str).tolist()
            pathway_mean = data["pathway_mean"].astype(np.float64)
            pathway_std = data["pathway_std"].astype(np.float64)
        if saved_pathways != pathway_names or len(genes) != len(means) or len(genes) != len(stds):
            raise ValueError(f"Malformed source scaler arrays in fold {fold}")
        gene_index = {gene.upper(): i for i, gene in enumerate(genes)}
        if len(gene_index) != len(genes) or np.any(stds <= 0) or np.any(pathway_std <= 0):
            raise ValueError(f"Invalid/duplicate source scaler values in fold {fold}")
        intersections = source_manifest.get("gene_intersections", {})
        if set(intersections) != set(pathway_names):
            raise ValueError(f"Source gene intersections differ in fold {fold}")
        pathway_genes = {}
        for pathway in pathway_names:
            symbols = [str(g).upper() for g in intersections[pathway]]
            if not symbols or any(gene not in gene_index for gene in symbols):
                raise ValueError(f"Source pathway genes absent from the locked scaler: {pathway}/fold{fold}")
            pathway_genes[pathway] = symbols
        sources.append({"fold": fold, "genes": genes, "means": means, "stds": stds,
                        "gene_index": gene_index, "pathway_mean": pathway_mean,
                        "pathway_std": pathway_std, "pathway_genes": pathway_genes,
                        "manifest_sha256": sha256(manifest_path), "scaler_sha256": sha256(scaler_path)})
    return sources


def read_star_tpm(path: Path) -> tuple[dict[str, float], int]:
    raw = pd.read_csv(path, sep="\t", comment="#", usecols=["gene_id", "gene_name", "tpm_unstranded"],
                      dtype={"gene_id": str, "gene_name": str})
    raw = raw[~raw["gene_id"].astype(str).str.startswith("N_")].copy()
    raw["gene_name"] = raw["gene_name"].fillna("").astype(str).str.strip().str.upper()
    raw["tpm_unstranded"] = pd.to_numeric(raw["tpm_unstranded"], errors="coerce")
    raw = raw[(raw["gene_name"] != "") & raw["tpm_unstranded"].notna()]
    if (raw["tpm_unstranded"] < 0).any() or not np.isfinite(raw["tpm_unstranded"].to_numpy(dtype=float)).all():
        raise ValueError(f"Invalid STAR TPM values in {path}")
    duplicate_rows = int(raw["gene_name"].duplicated(keep=False).sum())
    gene_tpm = raw.groupby("gene_name", sort=False)["tpm_unstranded"].sum()
    log_expr = np.log2(1.0 + gene_tpm.astype(np.float64))
    return log_expr.to_dict(), duplicate_rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", action="store_true", help="Validate inference and RNA manifest metadata without reading expression matrices")
    args = parser.parse_args()
    if OUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite evaluation output: {OUT_DIR}")
    feature_manifest, predictions, inference_protocol, inference_summary = validate_inference()
    manifest = pd.read_csv(RNA_MANIFEST, dtype={"case_id": str, "patient_id": str, "sample_id": str,
                                                "rna_file_name": str, "sample_type": str})
    required = {"case_id", "patient_id", "sample_type", "rna_file_name", "wsi_count"}
    if not required.issubset(manifest.columns):
        raise ValueError(f"CPTAC RNA manifest lacks columns: {sorted(required - set(manifest.columns))}")
    if len(manifest) != 106 or manifest["case_id"].duplicated().any() or manifest["patient_id"].duplicated().any():
        raise ValueError("CPTAC RNA manifest must contain 106 unique case/patient rows")
    if not manifest["sample_type"].eq("Primary Tumor").all():
        raise ValueError("CPTAC RNA manifest contains a non-primary-tumor sample")
    manifest["wsi_count"] = pd.to_numeric(manifest["wsi_count"], errors="raise").astype(int)
    if int(manifest["wsi_count"].sum()) != 223:
        raise ValueError("CPTAC RNA/WSI manifest slide total differs from 223")
    feature_by_case = feature_manifest.set_index("case_id")
    if set(manifest["case_id"]) != set(feature_manifest["case_id"]):
        raise ValueError("RNA and frozen WSI prediction case IDs do not match exactly")
    if not manifest.set_index("case_id")["patient_id"].eq(feature_by_case["patient_id"]).all():
        raise ValueError("RNA and WSI manifests have a patient-ID mismatch")
    if not manifest.set_index("case_id")["wsi_count"].eq(feature_by_case["n_slides"]).all():
        raise ValueError("RNA manifest WSI counts differ from frozen feature manifest")
    rna_paths = {}
    for row in manifest.itertuples(index=False):
        path = RNA_ROOT / str(row.patient_id) / str(row.rna_file_name)
        if not path.is_file():
            raise FileNotFoundError(path)
        rna_paths[str(row.case_id)] = path
    if args.preflight_only:
        print(json.dumps({"status": "CPTAC_HALLMARK_EVALUATION_PREFLIGHT_PASS",
                          "n_cases": len(manifest), "n_primary_tumor_rna_files": len(rna_paths),
                          "n_slides": int(manifest["wsi_count"].sum()), "rna_matrices_read": False,
                          "frozen_predictions_hash": sha256(INFERENCE / "fold_predictions.csv")}, indent=2), flush=True)
        return

    source_scalers = load_source_scalers(inference_protocol["pathway_names"], inference_protocol["scaler_hashes_source_only"])
    case_ids = sorted(manifest["case_id"].astype(str).tolist())
    pathways = list(inference_protocol["pathway_names"])
    method_order = list(METHODS)
    rna_manifest_hash = sha256(RNA_MANIFEST)
    protocol = {
        "status": "LOCKED_BEFORE_CPTAC_RNA_TARGET_EVALUATION",
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "analysis": "post-inference external evaluation of frozen CPTAC Hallmark predictions",
        "n_cases": 106, "n_primary_tumor_rna_files": 106, "n_wsi_slides": 223,
        "case_ids": case_ids, "methods": method_order, "pathway_names": pathways,
        "inference_protocol_sha256": sha256(INFERENCE / "protocol.json"),
        "inference_summary_sha256": sha256(INFERENCE / "summary.json"),
        "inference_fold_predictions_sha256": sha256(INFERENCE / "fold_predictions.csv"),
        "rna_case_manifest_sha256": rna_manifest_hash,
        "target_definition": "For each CPTAC primary tumor, sum duplicate gene_name TPM rows, compute log2(1+TPM), standardize each gene with the corresponding source fold's inner-training TCGA gene mean/SD, average the fixed source gene intersection for each Hallmark, then apply that source fold's pathway mean/SD.",
        "source_normalization_hashes": {str(source["fold"]): source["scaler_sha256"] for source in source_scalers},
        "source_gene_intersection_manifest_hashes": {str(source["fold"]): source["manifest_sha256"] for source in source_scalers},
        "evaluation_unit": "patient/case; same 106 CPTAC cases for all methods and five source folds",
        "primary_summary": "mean and SD across five source folds; additionally report the arithmetic-mean prediction/target correlation across folds as pooled patient-level descriptive summary",
        "paired_comparison": "R2P-MIL minus Shuffled RNA for fold-mean Pearson correlation; resample CPTAC patients with replacement and preserve all five folds in each draw",
        "bootstrap_replicates": BOOTSTRAP_REPLICATES, "bootstrap_seed": BOOTSTRAP_SEED,
        "bootstrap_confidence_interval": "percentile 95% patient-level paired bootstrap",
        "outcome_labels_read": False, "target_fitting": False, "target_calibration": False,
        "claim_boundary": "Hallmark targets are source-standardized gene-set mean expression scores, not GSVA/ssGSEA estimates; results test cross-cohort pathway-score recovery and do not establish spatial pathway localization.",
    }
    OUT_DIR.mkdir(parents=True, exist_ok=False)
    protocol_path = OUT_DIR / "protocol.json"
    write_json(protocol_path, protocol)
    write_json(OUT_DIR / "run_status.json", {"status": "FROZEN_PREDICTIONS_VALIDATED_RNA_READ_PENDING",
                                               "updated_at_utc": datetime.now(timezone.utc).isoformat(),
                                               "rna_read": False, "outcome_labels_read": False,
                                               "n_cases": 106, "n_predictions": len(predictions),
                                               "protocol_sha256": sha256(protocol_path)})
    rna_read_started = False
    try:
        case_lookup = manifest.set_index("case_id")
        targets = np.empty((5, len(case_ids), len(pathways)), dtype=np.float64)
        coverage_rows, target_rows, rna_hash_rows = [], [], []
        case_index = {case_id: index for index, case_id in enumerate(case_ids)}
        for case_id in case_ids:
            row = case_lookup.loc[case_id]
            path = rna_paths[case_id]
            rna_read_started = True
            rna_hash = sha256(path)
            log_expr, duplicate_rows = read_star_tpm(path)
            rna_hash_rows.append({"case_id": case_id, "patient_id": str(row["patient_id"]),
                                  "rna_file": str(path), "sha256": rna_hash,
                                  "duplicate_gene_name_rows_summed": duplicate_rows,
                                  "n_gene_symbols": len(log_expr)})
            for fold, source in enumerate(source_scalers):
                gindex = source["gene_index"]
                means, stds = source["means"], source["stds"]
                for pathway_index, pathway in enumerate(pathways):
                    symbols = source["pathway_genes"][pathway]
                    available = [symbol for symbol in symbols if symbol in log_expr]
                    if not available:
                        raise ValueError(f"No CPTAC genes available for {pathway}, case {case_id}")
                    source_indices = np.fromiter((gindex[symbol] for symbol in available), dtype=np.int64)
                    expression_values = np.fromiter((log_expr[symbol] for symbol in available), dtype=np.float64)
                    standardized_gene_values = (expression_values - means[source_indices]) / stds[source_indices]
                    pathway_raw = float(standardized_gene_values.mean())
                    target = (pathway_raw - source["pathway_mean"][pathway_index]) / source["pathway_std"][pathway_index]
                    if not np.isfinite(target):
                        raise ValueError(f"Nonfinite target score for {case_id}/{pathway}/fold{fold}")
                    targets[fold, case_index[case_id], pathway_index] = target
                    coverage_rows.append({"case_id": case_id, "patient_id": str(row["patient_id"]), "fold": fold,
                                          "pathway": pathway, "n_source_genes": len(symbols),
                                          "n_genes_available": len(available), "coverage_fraction": len(available) / len(symbols)})
                    target_rows.append({"case_id": case_id, "patient_id": str(row["patient_id"]), "fold": fold,
                                        "pathway": pathway, "target_score": float(target)})
            if (case_index[case_id] + 1) % 20 == 0:
                print(json.dumps({"rna_cases_processed": case_index[case_id] + 1, "total": len(case_ids)}), flush=True)
        coverage = pd.DataFrame(coverage_rows)
        if coverage.groupby("pathway")["coverage_fraction"].min().min() < 0.90:
            raise ValueError("At least one Hallmark has <90% CPTAC gene-set coverage")
        pd.DataFrame(rna_hash_rows).to_csv(OUT_DIR / "rna_input_hashes.csv", index=False)
        pd.DataFrame(target_rows).to_csv(OUT_DIR / "targets_by_fold.csv", index=False, float_format="%.12g")
        coverage.to_csv(OUT_DIR / "gene_coverage.csv", index=False, float_format="%.8g")

        n_cases, n_pathways = len(case_ids), len(pathways)
        predictions_by_fold = predictions.copy()
        predictions_by_fold["fold"] = pd.to_numeric(predictions_by_fold["fold"], errors="raise").astype(int)
        prediction_array = np.empty((5, n_cases, len(method_order), n_pathways), dtype=np.float64)
        case_pos = {case_id: index for index, case_id in enumerate(case_ids)}
        method_pos = {method: index for index, method in enumerate(method_order)}
        pathway_pos = {pathway: index for index, pathway in enumerate(pathways)}
        for row in predictions_by_fold.itertuples(index=False):
            prediction_array[int(row.fold), case_pos[str(row.case_id)], method_pos[str(row.method)], pathway_pos[str(row.pathway)]] = float(row.prediction)
        if not np.isfinite(prediction_array).all():
            raise ValueError("Incomplete/nonfinite prediction tensor")
        target_pool = targets.mean(axis=0)
        prediction_pool = prediction_array.mean(axis=0)
        patient_rows = []
        for case_i, case_id in enumerate(case_ids):
            patient_id = str(case_lookup.loc[case_id, "patient_id"])
            for method_i, method in enumerate(method_order):
                for pathway_i, pathway in enumerate(pathways):
                    patient_rows.append({"case_id": case_id, "patient_id": patient_id, "method": method,
                                         "pathway": pathway, "mean_prediction_across_folds": float(prediction_pool[case_i, method_i, pathway_i]),
                                         "mean_target_across_fold_scalers": float(target_pool[case_i, pathway_i])})
        patient_frame = pd.DataFrame(patient_rows)
        patient_frame.to_csv(OUT_DIR / "predictions.csv", index=False, float_format="%.12g")

        fold_metric_rows, metric_rows = [], []
        for method_i, method in enumerate(method_order):
            for pathway_i, pathway in enumerate(pathways):
                fold_stats = []
                for fold in range(5):
                    y = targets[fold, :, pathway_i]
                    pred = prediction_array[fold, :, method_i, pathway_i]
                    stat = {"pearson": pearson(y, pred), "spearman": spearman(y, pred), "rmse": rmse(y, pred)}
                    fold_stats.append(stat)
                    fold_metric_rows.append({"method": method, "fold": fold, "pathway": pathway,
                                             "n_patients": n_cases, **stat})
                pooled_stat = {"pearson": pearson(target_pool[:, pathway_i], prediction_pool[:, method_i, pathway_i]),
                               "spearman": spearman(target_pool[:, pathway_i], prediction_pool[:, method_i, pathway_i]),
                               "rmse": rmse(target_pool[:, pathway_i], prediction_pool[:, method_i, pathway_i])}
                metric_rows.append({
                    "method": method, "pathway": pathway, "n_patients": n_cases,
                    "fold_mean_pearson": safe_mean(s["pearson"] for s in fold_stats),
                    "fold_sd_pearson": float(np.nanstd([s["pearson"] for s in fold_stats], ddof=1)),
                    "fold_mean_spearman": safe_mean(s["spearman"] for s in fold_stats),
                    "fold_sd_spearman": float(np.nanstd([s["spearman"] for s in fold_stats], ddof=1)),
                    "fold_mean_rmse": safe_mean(s["rmse"] for s in fold_stats),
                    "fold_sd_rmse": float(np.nanstd([s["rmse"] for s in fold_stats], ddof=1)),
                    "mean_prediction_pooled_pearson": pooled_stat["pearson"],
                    "mean_prediction_pooled_spearman": pooled_stat["spearman"],
                    "mean_prediction_pooled_rmse": pooled_stat["rmse"],
                    "zero_prediction_rmse": rmse(target_pool[:, pathway_i], np.zeros(n_cases)),
                })
        fold_metrics = pd.DataFrame(fold_metric_rows)
        metrics = pd.DataFrame(metric_rows)
        fold_metrics.to_csv(OUT_DIR / "metrics_by_fold.csv", index=False, float_format="%.12g")
        metrics.to_csv(OUT_DIR / "metrics.csv", index=False, float_format="%.12g")

        matrix_rows, specificity_rows = [], []
        for method_i, method in enumerate(method_order):
            matrices = []
            for fold in range(5):
                matrix = np.empty((n_pathways, n_pathways), dtype=np.float64)
                for true_i in range(n_pathways):
                    for pred_i in range(n_pathways):
                        matrix[true_i, pred_i] = pearson(targets[fold, :, true_i], prediction_array[fold, :, method_i, pred_i])
                matrices.append(matrix)
            mean_matrix = np.nanmean(np.stack(matrices), axis=0)
            for true_i, true_name in enumerate(pathways):
                for pred_i, pred_name in enumerate(pathways):
                    matrix_rows.append({"method": method, "true_pathway": true_name,
                                        "predicted_pathway": pred_name, "mean_fold_pearson": float(mean_matrix[true_i, pred_i])})
            diagonal = np.diag(mean_matrix)
            off_diagonal = mean_matrix[~np.eye(n_pathways, dtype=bool)]
            diag_mean, off_mean = safe_mean(diagonal), safe_mean(off_diagonal)
            specificity_rows.append({"method": method, "mean_diagonal_pearson": diag_mean,
                                     "mean_off_diagonal_pearson": off_mean,
                                     "mean_absolute_off_diagonal_pearson": safe_mean(np.abs(off_diagonal)),
                                     "diagonal_minus_off_diagonal": (diag_mean - off_mean) if diag_mean is not None and off_mean is not None else None,
                                     "maximum_absolute_off_diagonal_pearson": float(np.nanmax(np.abs(off_diagonal)))})
        pd.DataFrame(matrix_rows).to_csv(OUT_DIR / "cross_pathway_matrix.csv", index=False, float_format="%.12g")
        specificity = pd.DataFrame(specificity_rows)
        specificity.to_csv(OUT_DIR / "cross_pathway_specificity.csv", index=False, float_format="%.12g")

        r2p_i, shuffled_i = method_pos["R2P-MIL"], method_pos["Shuffled RNA"]
        rng = np.random.default_rng(BOOTSTRAP_SEED)
        paired_rows, bootstrap_rows = [], []
        for pathway_i, pathway in enumerate(pathways):
            delta_fold_draws, delta_pooled_draws = [], []
            for replicate in range(BOOTSTRAP_REPLICATES):
                sample = rng.integers(0, n_cases, size=n_cases)
                r2p_fold, shuffled_fold = [], []
                for fold in range(5):
                    r2p_fold.append(pearson(targets[fold, sample, pathway_i], prediction_array[fold, sample, r2p_i, pathway_i]))
                    shuffled_fold.append(pearson(targets[fold, sample, pathway_i], prediction_array[fold, sample, shuffled_i, pathway_i]))
                mean_r2p, mean_shuffled = safe_mean(r2p_fold), safe_mean(shuffled_fold)
                delta_fold = mean_r2p - mean_shuffled if mean_r2p is not None and mean_shuffled is not None else float("nan")
                delta_pooled = pearson(target_pool[sample, pathway_i], prediction_pool[sample, r2p_i, pathway_i]) - pearson(target_pool[sample, pathway_i], prediction_pool[sample, shuffled_i, pathway_i])
                if np.isfinite(delta_fold):
                    delta_fold_draws.append(delta_fold)
                    bootstrap_rows.append({"pathway": pathway, "replicate": replicate, "estimand": "fold_mean_pearson_delta",
                                           "method_a": "R2P-MIL", "method_b": "Shuffled RNA", "value": delta_fold})
                if np.isfinite(delta_pooled):
                    delta_pooled_draws.append(delta_pooled)
                    bootstrap_rows.append({"pathway": pathway, "replicate": replicate, "estimand": "pooled_patient_pearson_delta",
                                           "method_a": "R2P-MIL", "method_b": "Shuffled RNA", "value": delta_pooled})
            fold_delta_point = safe_mean([pearson(targets[f, :, pathway_i], prediction_array[f, :, r2p_i, pathway_i]) -
                                          pearson(targets[f, :, pathway_i], prediction_array[f, :, shuffled_i, pathway_i]) for f in range(5)])
            pooled_delta_point = pearson(target_pool[:, pathway_i], prediction_pool[:, r2p_i, pathway_i]) - pearson(target_pool[:, pathway_i], prediction_pool[:, shuffled_i, pathway_i])
            f_ci = np.percentile(delta_fold_draws, [2.5, 97.5]) if delta_fold_draws else [np.nan, np.nan]
            p_ci = np.percentile(delta_pooled_draws, [2.5, 97.5]) if delta_pooled_draws else [np.nan, np.nan]
            paired_rows.append({"pathway": pathway, "n_patients": n_cases,
                                "fold_mean_pearson_delta_r2p_minus_shuffled": fold_delta_point,
                                "fold_mean_ci_low": float(f_ci[0]), "fold_mean_ci_high": float(f_ci[1]),
                                "fold_mean_valid_bootstrap": len(delta_fold_draws),
                                "pooled_patient_pearson_delta_r2p_minus_shuffled": pooled_delta_point,
                                "pooled_ci_low": float(p_ci[0]), "pooled_ci_high": float(p_ci[1]),
                                "pooled_valid_bootstrap": len(delta_pooled_draws)})
        paired = pd.DataFrame(paired_rows)
        paired.to_csv(OUT_DIR / "paired_r2p_vs_shuffled.csv", index=False, float_format="%.12g")
        pd.DataFrame(bootstrap_rows).to_csv(OUT_DIR / "bootstrap_draws.csv", index=False, float_format="%.12g")

        metrics_pivot = metrics.pivot(index="pathway", columns="method", values="fold_mean_pearson")
        summary = {
            "status": "CPTAC_HALLMARK_ZERO_SHOT_EVALUATION_COMPLETE",
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "n_cases": n_cases, "n_primary_tumor_rna_files": len(rna_hash_rows), "n_wsi_slides": int(manifest["wsi_count"].sum()),
            "n_methods": len(method_order), "n_pathways": n_pathways, "n_fold_metrics": len(fold_metrics),
            "outcome_labels_read": False, "target_fitting_or_calibration": False,
            "bootstrap_replicates": BOOTSTRAP_REPLICATES, "bootstrap_seed": BOOTSTRAP_SEED,
            "mean_fold_pearson_by_method": {method: safe_mean(metrics_pivot[method]) for method in method_order},
            "mean_fold_spearman_by_method": {method: safe_mean(metrics.loc[metrics["method"] == method, "fold_mean_spearman"]) for method in method_order},
            "mean_fold_rmse_by_method": {method: safe_mean(metrics.loc[metrics["method"] == method, "fold_mean_rmse"]) for method in method_order},
            "r2p_fold_mean_pearson_delta_positive_pathways": int((paired["fold_mean_pearson_delta_r2p_minus_shuffled"] > 0).sum()),
            "r2p_fold_mean_pearson_delta_ci_excludes_zero_pathways": int(((paired["fold_mean_ci_low"] > 0) | (paired["fold_mean_ci_high"] < 0)).sum()),
            "cross_pathway_specificity": specificity.to_dict(orient="records"),
            "input_rna_manifest_sha256": rna_manifest_hash,
            "input_rna_file_hash_table_sha256": sha256(OUT_DIR / "rna_input_hashes.csv"),
            "claim_boundary": protocol["claim_boundary"],
        }
        output_names = ["targets_by_fold.csv", "gene_coverage.csv", "predictions.csv", "metrics_by_fold.csv", "metrics.csv",
                        "cross_pathway_matrix.csv", "cross_pathway_specificity.csv", "paired_r2p_vs_shuffled.csv", "bootstrap_draws.csv"]
        summary["output_sha256"] = {name: sha256(OUT_DIR / name) for name in output_names}
        write_json(OUT_DIR / "summary.json", summary)
        write_json(OUT_DIR / "run_status.json", {"status": summary["status"],
                                                  "finished_at_utc": summary["finished_at_utc"],
                                                  "rna_read": True, "outcome_labels_read": False,
                                                  "n_cases": n_cases, "n_metrics": len(metrics),
                                                  "n_paired_pathways": len(paired), "protocol_sha256": sha256(protocol_path)})
        print(json.dumps({"status": summary["status"], "cases": n_cases, "metrics": len(metrics),
                          "paired_pathways": len(paired), "mean_fold_pearson_by_method": summary["mean_fold_pearson_by_method"],
                          "r2p_delta_positive_pathways": summary["r2p_fold_mean_pearson_delta_positive_pathways"],
                          "delta_ci_excludes_zero_pathways": summary["r2p_fold_mean_pearson_delta_ci_excludes_zero_pathways"]}, indent=2), flush=True)
    except Exception:
        write_json(OUT_DIR / "run_status.json", {"status": "FAILED_CPTAC_HALLMARK_TARGET_EVALUATION",
                                                  "failed_at_utc": datetime.now(timezone.utc).isoformat(),
                                                  "rna_read": rna_read_started, "outcome_labels_read": False,
                                                  "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
