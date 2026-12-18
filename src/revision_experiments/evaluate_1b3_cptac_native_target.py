import os
#!/usr/bin/env python3
"""Evaluate frozen CPTAC pathway predictions against cohort-native RNA targets."""
from __future__ import annotations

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
REVISION_ROOT = ROOT / "results/jbhi_major_revision_20261214"
INFERENCE = REVISION_ROOT / "wave1_zero_shot/1B_3_cptac_hallmark_frozen"
OUT_DIR = REVISION_ROOT / "wave1_zero_shot/1B_3_cptac_native_target"
EXPECTED_CASES = 106
METHODS = ["R2P-MIL", "w/o Global", "w/o Region", "Shuffled RNA"]


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe(value):
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path: Path, value: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(safe(value), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, index=False, float_format="%.12g")
    temp.replace(path)


def read_star_tpm(path: Path) -> tuple[dict[str, float], int]:
    raw = pd.read_csv(path, sep="\t", comment="#", usecols=["gene_id", "gene_name", "tpm_unstranded"],
                      dtype={"gene_id": str, "gene_name": str})
    raw = raw[~raw["gene_id"].astype(str).str.startswith("N_")].copy()
    raw["gene_name"] = raw["gene_name"].fillna("").astype(str).str.strip().str.upper()
    raw["tpm_unstranded"] = pd.to_numeric(raw["tpm_unstranded"], errors="coerce")
    raw = raw[(raw["gene_name"] != "") & raw["tpm_unstranded"].notna()]
    values = raw["tpm_unstranded"].to_numpy(dtype=np.float64)
    if (values < 0).any() or not np.isfinite(values).all():
        raise ValueError(f"Invalid STAR TPM values: {path}")
    duplicate_rows = int(raw["gene_name"].duplicated(keep=False).sum())
    gene_tpm = raw.groupby("gene_name", sort=False)["tpm_unstranded"].sum()
    log_expr = np.log2(1.0 + gene_tpm.astype(np.float64))
    return log_expr.to_dict(), duplicate_rows


def corr(x: np.ndarray, y: np.ndarray, rank: bool = False) -> float:
    if rank:
        x = pd.Series(x).rank(method="average").to_numpy(dtype=np.float64)
        y = pd.Series(y).rank(method="average").to_numpy(dtype=np.float64)
    if np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def main() -> None:
    if OUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite native-target output: {OUT_DIR}")
    for name in ("protocol.json", "summary.json", "run_status.json", "fold_predictions.csv", "predictions.csv"):
        if not (INFERENCE / name).is_file():
            raise FileNotFoundError(INFERENCE / name)
    inference_protocol = json.loads((INFERENCE / "protocol.json").read_text(encoding="utf-8"))
    inference_summary = json.loads((INFERENCE / "summary.json").read_text(encoding="utf-8"))
    inference_status = json.loads((INFERENCE / "run_status.json").read_text(encoding="utf-8"))
    if inference_status.get("status") != "CPTAC_HALLMARK_FROZEN_INFERENCE_COMPLETE_NO_RNA_NO_LABELS":
        raise ValueError("Frozen inference did not complete under the no-RNA/no-label contract")
    for name, expected in inference_summary.get("output_sha256", {}).items():
        if sha256(INFERENCE / name) != expected:
            raise ValueError(f"Frozen inference output hash mismatch: {name}")

    pathways = list(inference_protocol["pathway_names"])
    predictions = pd.read_csv(INFERENCE / "fold_predictions.csv",
                              dtype={"case_id": str, "patient_id": str, "method": str, "pathway": str})
    predictions["fold"] = pd.to_numeric(predictions["fold"], errors="raise").astype(int)
    predictions["prediction"] = pd.to_numeric(predictions["prediction"], errors="raise")
    if len(pathways) != 20 or len(predictions) != EXPECTED_CASES * 5 * len(METHODS) * 20:
        raise ValueError("Frozen CPTAC predictions do not match the 106 x 5 x 4 x 20 contract")
    if predictions.duplicated(["case_id", "fold", "method", "pathway"]).any():
        raise ValueError("Duplicate case-fold-method-pathway predictions")
    if set(predictions["method"]) != set(METHODS) or set(predictions["pathway"]) != set(pathways):
        raise ValueError("Method or pathway set differs from the frozen inference protocol")
    if set(predictions["fold"]) != set(range(5)) or not np.isfinite(predictions["prediction"]).all():
        raise ValueError("Invalid fold IDs or nonfinite frozen predictions")

    manifest = pd.read_csv(RNA_MANIFEST, dtype={"case_id": str, "patient_id": str, "rna_file_name": str,
                                                "sample_type": str})
    if len(manifest) != EXPECTED_CASES or manifest["case_id"].duplicated().any() or manifest["patient_id"].duplicated().any():
        raise ValueError("CPTAC RNA manifest must contain 106 unique cases and patients")
    if not manifest["sample_type"].eq("Primary Tumor").all():
        raise ValueError("Unexpected CPTAC RNA sample type")
    case_ids = sorted(manifest["case_id"].astype(str))
    if set(case_ids) != set(predictions["case_id"].astype(str)):
        raise ValueError("CPTAC RNA cases do not match frozen prediction cases")
    manifest_by_case = manifest.set_index("case_id")
    input_paths = {str(RNA_MANIFEST): sha256(RNA_MANIFEST), str(INFERENCE / "fold_predictions.csv"): sha256(INFERENCE / "fold_predictions.csv"),
                   str(INFERENCE / "protocol.json"): sha256(INFERENCE / "protocol.json")}
    pathways_by_fold: dict[int, dict[str, list[str]]] = {}
    source_manifest_hashes = {}
    all_source_genes: set[str] = set()
    for fold in range(5):
        path = FOLD_LOCAL / f"fold{fold}" / "manifest.json"
        source = json.loads(path.read_text(encoding="utf-8"))
        if source.get("pathway_names") != pathways or int(source.get("fold", -1)) != fold:
            raise ValueError(f"Source gene-set pathway order/fold mismatch at fold {fold}")
        intersection = source.get("gene_intersections", {})
        if set(intersection) != set(pathways):
            raise ValueError(f"Incomplete source pathway genes in fold {fold}")
        pathways_by_fold[fold] = {p: sorted(set(str(g).strip().upper() for g in intersection[p]) - {""}) for p in pathways}
        if any(not pathways_by_fold[fold][p] for p in pathways):
            raise ValueError(f"Empty source gene intersection in fold {fold}")
        all_source_genes.update(g for genes in pathways_by_fold[fold].values() for g in genes)
        source_manifest_hashes[str(fold)] = sha256(path)
        input_paths[str(path)] = source_manifest_hashes[str(fold)]

    rna_paths = {case: RNA_ROOT / str(manifest_by_case.loc[case, "patient_id"]) / str(manifest_by_case.loc[case, "rna_file_name"])
                 for case in case_ids}
    missing = [str(path) for path in rna_paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing CPTAC RNA file(s): " + "; ".join(missing[:5]))
    OUT_DIR.mkdir(parents=True, exist_ok=False)
    started = now()
    protocol = {
        "status": "LOCKED_BEFORE_CPTAC_NATIVE_TARGET_EVALUATION", "locked_at_utc": started,
        "analysis": "Frozen pathway predictions versus CPTAC-native gene-z-score pathway reference",
        "n_cases": EXPECTED_CASES, "methods": METHODS, "pathway_names": pathways,
        "target_reference": "For each CPTAC case, sum duplicated gene_name TPM rows, compute log2(1+TPM), z-score each gene across the 106 CPTAC cases (population SD), then average the fixed fold-specific source gene intersection for each pathway.",
        "model_fit_or_calibration": False,
        "target_cohort_statistics": "CPTAC cohort gene means/SDs are used only to define the external biological reference; they are not used to fit, tune, or calibrate model predictions.",
        "prediction_scale_caveat": "Frozen model outputs retain the source-fold pathway scaling, whereas targets use CPTAC-native gene z-scores. RMSE is descriptive across these stated scales and is not a calibrated source-scale zero-shot error.",
        "source_manifest_sha256": source_manifest_hashes,
        "input_sha256": input_paths,
        "rna_files": {case: {"path": str(path), "sha256": sha256(path)} for case, path in rna_paths.items()},
        "outcome_labels_read": False, "gpu_used": False, "manuscript_tex_modified": False,
        "claim_boundary": "This analysis tests whether frozen pathway readouts covary with CPTAC-native transcriptomic pathway references; it is not local spatial-expression validation or target-cohort calibration.",
    }
    write_json(OUT_DIR / "protocol.json", protocol)
    status_path = OUT_DIR / "run_status.json"
    write_json(status_path, {"status": "RNA_READ_PENDING", "started_at_utc": started,
                             "rna_read": False, "outcome_labels_read": False,
                             "inference_prediction_sha256": sha256(INFERENCE / "fold_predictions.csv")})
    rna_read_started = False
    try:
        expr: dict[str, dict[str, float]] = {}
        rna_file_rows = []
        gene_union = sorted(all_source_genes)
        gene_pos = {gene: i for i, gene in enumerate(gene_union)}
        matrix = np.full((len(case_ids), len(gene_union)), np.nan, dtype=np.float64)
        for case_idx, case in enumerate(case_ids):
            path = rna_paths[case]
            rna_read_started = True
            log_expr, duplicate_rows = read_star_tpm(path)
            expr[case] = log_expr
            found = 0
            for gene, value in log_expr.items():
                pos = gene_pos.get(gene)
                if pos is not None:
                    matrix[case_idx, pos] = value
                    found += 1
            rna_file_rows.append({"case_id": case, "patient_id": str(manifest_by_case.loc[case, "patient_id"]),
                                  "rna_file": str(path), "sha256": sha256(path),
                                  "duplicate_gene_name_rows_summed": duplicate_rows,
                                  "n_gene_symbols": len(log_expr), "n_source_genes_observed": found})
            if (case_idx + 1) % 20 == 0:
                print(f"CPTAC RNA cases: {case_idx + 1}/{len(case_ids)}", flush=True)
        gene_mean = np.nanmean(matrix, axis=0)
        gene_sd = np.nanstd(matrix, axis=0, ddof=0)
        finite_gene = np.isfinite(gene_mean) & np.isfinite(gene_sd)
        if not finite_gene.all():
            raise ValueError("At least one fixed source pathway gene has no CPTAC expression values")
        constant_gene = gene_sd <= 1e-12
        gene_sd[constant_gene] = 1.0
        z_matrix = (matrix - gene_mean[None, :]) / gene_sd[None, :]
        z_matrix[:, constant_gene] = 0.0
        target_by_fold = np.empty((5, len(case_ids), len(pathways)), dtype=np.float64)
        target_rows = []
        coverage_rows = []
        for fold in range(5):
            for pathway_idx, pathway in enumerate(pathways):
                genes = pathways_by_fold[fold][pathway]
                positions = [gene_pos[g] for g in genes if g in gene_pos]
                if not positions:
                    raise ValueError(f"No cohort-native genes available for {pathway}/fold{fold}")
                values = z_matrix[:, positions]
                score = np.nanmean(values, axis=1)
                observed_counts = np.isfinite(values).sum(axis=1)
                coverage_rows.append({"fold": fold, "pathway": pathway, "n_source_genes": len(genes),
                                      "n_genes_in_native_panel": len(positions),
                                      "min_case_gene_coverage": int(observed_counts.min()),
                                      "mean_case_gene_coverage": float(observed_counts.mean()),
                                      "constant_genes_set_to_zero": int(constant_gene[positions].sum())})
                if not np.isfinite(score).all():
                    raise ValueError(f"Nonfinite cohort-native target: {pathway}/fold{fold}")
                target_by_fold[fold, :, pathway_idx] = score
                for case_idx, case in enumerate(case_ids):
                    target_rows.append({"case_id": case, "patient_id": str(manifest_by_case.loc[case, "patient_id"]),
                                        "fold": fold, "pathway": pathway, "target_native_score": float(score[case_idx]),
                                        "n_genes_in_native_panel": len(positions),
                                        "n_genes_observed": int(observed_counts[case_idx])})
        if min(row["min_case_gene_coverage"] / row["n_source_genes"] for row in coverage_rows) < 0.90:
            raise ValueError("A source-fold pathway has <90% case-level CPTAC native-gene coverage")

        case_pos = {case: i for i, case in enumerate(case_ids)}
        method_pos = {method: i for i, method in enumerate(METHODS)}
        pathway_pos = {pathway: i for i, pathway in enumerate(pathways)}
        pred_array = np.full((5, len(case_ids), len(METHODS), len(pathways)), np.nan, dtype=np.float64)
        for row in predictions.itertuples(index=False):
            pred_array[int(row.fold), case_pos[str(row.case_id)], method_pos[str(row.method)], pathway_pos[str(row.pathway)]] = float(row.prediction)
        if not np.isfinite(pred_array).all():
            raise ValueError("Incomplete frozen prediction tensor")

        metric_rows, cross_rows = [], []
        matrices_by_method: dict[str, list[np.ndarray]] = {method: [] for method in METHODS}
        for method_i, method in enumerate(METHODS):
            for fold in range(5):
                target = target_by_fold[fold]
                pred = pred_array[fold, :, method_i, :]
                for pathway_i, pathway in enumerate(pathways):
                    metric_rows.append({"method": method, "fold": fold, "pathway": pathway,
                                        "n_patients": len(case_ids), "pearson": corr(target[:, pathway_i], pred[:, pathway_i]),
                                        "spearman": corr(target[:, pathway_i], pred[:, pathway_i], rank=True),
                                        "rmse": float(np.sqrt(np.mean((target[:, pathway_i] - pred[:, pathway_i]) ** 2)))})
                matrix_corr = np.empty((len(pathways), len(pathways)), dtype=np.float64)
                for true_i, true_pathway in enumerate(pathways):
                    for pred_i, predicted_pathway in enumerate(pathways):
                        value = corr(target[:, true_i], pred[:, pred_i])
                        matrix_corr[true_i, pred_i] = value
                        cross_rows.append({"method": method, "fold": fold, "true_pathway": true_pathway,
                                           "predicted_pathway": predicted_pathway, "pearson": value})
                matrices_by_method[method].append(matrix_corr)

        fold_metrics = pd.DataFrame(metric_rows)
        metric_summary_rows, pathway_summary_rows, specificity_rows = [], [], []
        for method in METHODS:
            group = fold_metrics.loc[fold_metrics["method"].eq(method)]
            means = group.groupby("fold", sort=True)[["pearson", "spearman", "rmse"]].mean()
            metric_summary_rows.append({"method": method, "macro_pathway_fold_mean_pearson": float(means["pearson"].mean()),
                                        "macro_pathway_fold_sd_pearson": float(means["pearson"].std(ddof=1)),
                                        "macro_pathway_fold_mean_spearman": float(means["spearman"].mean()),
                                        "macro_pathway_fold_sd_spearman": float(means["spearman"].std(ddof=1)),
                                        "macro_pathway_fold_mean_rmse": float(means["rmse"].mean()),
                                        "macro_pathway_fold_sd_rmse": float(means["rmse"].std(ddof=1)),
                                        "n_pathways": len(pathways), "n_patients_per_fold": len(case_ids)})
            for pathway in pathways:
                sub = group.loc[group["pathway"].eq(pathway)]
                pathway_summary_rows.append({"method": method, "pathway": pathway,
                                             **{f"{metric}_fold_mean": float(sub[metric].mean()) for metric in ("pearson", "spearman", "rmse")},
                                             **{f"{metric}_fold_sd": float(sub[metric].std(ddof=1)) for metric in ("pearson", "spearman", "rmse")}})
            mean_matrix = np.nanmean(np.stack(matrices_by_method[method]), axis=0)
            diag = np.diag(mean_matrix)
            offdiag = mean_matrix[~np.eye(len(pathways), dtype=bool)]
            specificity_rows.append({"method": method, "mean_diagonal_pearson": float(np.nanmean(diag)),
                                     "mean_off_diagonal_pearson": float(np.nanmean(offdiag)),
                                     "diagonal_minus_off_diagonal": float(np.nanmean(diag) - np.nanmean(offdiag)),
                                     "mean_absolute_off_diagonal_pearson": float(np.nanmean(np.abs(offdiag))),
                                     "n_diagonal_pairs": len(pathways), "n_off_diagonal_pairs": len(pathways) * (len(pathways) - 1)})

        write_csv(OUT_DIR / "cptac_native_targets_by_fold.csv", pd.DataFrame(target_rows))
        write_csv(OUT_DIR / "cptac_native_gene_coverage.csv", pd.DataFrame(coverage_rows))
        write_csv(OUT_DIR / "cptac_rna_input_hashes.csv", pd.DataFrame(rna_file_rows))
        write_csv(OUT_DIR / "metrics_by_fold_pathway.csv", fold_metrics)
        write_csv(OUT_DIR / "metrics_by_pathway.csv", pd.DataFrame(pathway_summary_rows))
        write_csv(OUT_DIR / "metrics_summary_by_method.csv", pd.DataFrame(metric_summary_rows))
        write_csv(OUT_DIR / "cross_pathway_matrix_by_fold.csv", pd.DataFrame(cross_rows))
        write_csv(OUT_DIR / "cross_pathway_specificity.csv", pd.DataFrame(specificity_rows))
        outputs = {p.name: sha256(p) for p in sorted(OUT_DIR.iterdir()) if p.is_file() and p.name not in {"summary.json", "run_status.json"}}
        summary = {"status": "CPTAC_NATIVE_HALLMARK_TARGET_EVALUATION_COMPLETE",
                   "finished_at_utc": now(), "n_cases": len(case_ids), "n_rna_files": len(rna_file_rows),
                   "n_methods": len(METHODS), "n_pathways": len(pathways), "n_fold_pathway_metrics": len(fold_metrics),
                   "n_cross_pathway_rows": len(cross_rows), "n_target_rows": len(target_rows),
                   "outcome_labels_read": False, "target_cohort_gene_standardization": True,
                   "model_fit_or_calibration": False, "gpu_used": False,
                   "metric_summary": metric_summary_rows, "cross_pathway_specificity": specificity_rows,
                   "constant_gene_count": int(constant_gene.sum()), "output_sha256": outputs,
                   "claim_boundary": protocol["claim_boundary"],
                   "rmse_caveat": protocol["prediction_scale_caveat"]}
        write_json(OUT_DIR / "summary.json", summary)
        write_json(status_path, {"status": summary["status"], "finished_at_utc": summary["finished_at_utc"],
                                 "rna_read": True, "outcome_labels_read": False,
                                 "n_target_rows": len(target_rows), "n_fold_pathway_metrics": len(fold_metrics),
                                 "n_cross_pathway_rows": len(cross_rows), "protocol_sha256": sha256(OUT_DIR / "protocol.json"),
                                 "output_sha256": outputs})
        print(json.dumps({"status": summary["status"], "n_cases": len(case_ids),
                          "metrics_summary": metric_summary_rows,
                          "cross_pathway_specificity": specificity_rows}, indent=2), flush=True)
    except Exception:
        write_json(status_path, {"status": "FAILED_CPTAC_NATIVE_TARGET_EVALUATION", "failed_at_utc": now(),
                                 "rna_read": rna_read_started, "outcome_labels_read": False,
                                 "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
