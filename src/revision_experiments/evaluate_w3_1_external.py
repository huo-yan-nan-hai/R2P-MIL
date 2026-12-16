#!/usr/bin/env python3
"""Post-inference evaluation of W3-1 label-blind external predictions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

REVISION = Path(__file__).resolve().parents[1]
DRAFT = REVISION.parent
EVIDENCE = DRAFT / "evidence"
DEFAULT_INPUT = REVISION / "wave3" / "W3_1" / "external_zero_shot_20261215_attempt1"
DEFAULT_OUT = REVISION / "wave3" / "W3_1" / "external_evaluation_20261215_attempt2"
CPTAC_MSI_LABELS = EVIDENCE / "cptac_binary_comparator_eval_20261013" / "predictions_patient_average.csv"
CPTAC_TMB_LABELS = EVIDENCE / "patient_reference" / "cptac_patient_labels.csv"
PAIP_LABELS = REVISION / "wave1_zero_shot" / "1B_1_paip2020_msi" / "labels_joined_predictions.csv"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def source_threshold(arm: str) -> tuple[float, dict]:
    source_dir = REVISION / "wave3" / "W3_1" / {
        "flat_abmil_r2p_global": "flat_abmil_r2p_global_20261215_attempt2",
        "r2p_hier_tangle_schedule": "r2p_hier_tangle_schedule_20261215_attempt1",
    }[arm]
    frame = pd.read_csv(source_dir / "predictions.csv", dtype={"case_id": str})
    frame = frame.loc[frame.task.eq("msi_mantis")].copy()
    required = {"case_id", "y_true", "score", "fold"}
    if not required.issubset(frame.columns) or frame.case_id.duplicated().any():
        raise ValueError(f"Invalid locked source OOF predictions: {source_dir}")
    y = pd.to_numeric(frame.y_true, errors="raise").to_numpy(dtype=int)
    score = pd.to_numeric(frame.score, errors="raise").to_numpy(dtype=float)
    if len(frame) != 328 or set(np.unique(y)) != {0, 1} or not np.isfinite(score).all():
        raise ValueError(f"Unexpected source OOF class/coverage for {arm}")
    candidates = np.unique(score)
    eligible = [float(thr) for thr in candidates if float(np.mean(score[y == 1] >= thr)) >= 0.95]
    if not eligible:
        raise ValueError(f"No OOF threshold reaches 95% sensitivity for {arm}")
    threshold = max(eligible)
    return threshold, {"threshold": threshold, "oof_n": len(frame),
                       "oof_sensitivity": float(np.mean(score[y == 1] >= threshold)),
                       "oof_specificity": float(np.mean(score[y == 0] < threshold)),
                       "oof_predictions_sha256": sha256(source_dir / "predictions.csv")}


def operating_metrics(y: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    pred = score >= threshold
    tp = int(np.sum((y == 1) & pred))
    fp = int(np.sum((y == 0) & pred))
    tn = int(np.sum((y == 0) & ~pred))
    fn = int(np.sum((y == 1) & ~pred))
    return {
        "sensitivity": tp / (tp + fn) if tp + fn else np.nan,
        "specificity": tn / (tn + fp) if tn + fp else np.nan,
        "npv": tn / (tn + fn) if tn + fn else np.nan,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def roc_95_sensitivity_point(y: np.ndarray, score: np.ndarray) -> tuple[float, dict]:
    candidates = np.unique(score)
    eligible = [float(thr) for thr in candidates if float(np.mean(score[y == 1] >= thr)) >= 0.95]
    if not eligible:
        raise ValueError("No target ROC threshold reaches 95% sensitivity")
    threshold = max(eligible)
    return threshold, operating_metrics(y, score, threshold)


def binary_labels() -> tuple[pd.DataFrame, pd.DataFrame]:
    cptac = pd.read_csv(CPTAC_MSI_LABELS, dtype={"patient_id": str})
    cptac = cptac.loc[cptac.task.eq("msi_mantis"), ["patient_id", "y_true"]].drop_duplicates()
    if cptac.patient_id.duplicated().any() or cptac.y_true.isna().any():
        raise ValueError("CPTAC MSI reference has duplicate or missing patient labels")
    cptac = cptac.rename(columns={"y_true": "truth"})
    cptac["cohort"] = "CPTAC-COAD"

    paip = pd.read_csv(PAIP_LABELS, dtype={"case_id": str})
    if not {"case_id", "y_true"}.issubset(paip.columns):
        raise ValueError("PAIP audited joined predictions lack the case-level truth fields")
    paip = paip[["case_id", "y_true"]].drop_duplicates()
    if paip.case_id.duplicated().any() or paip.y_true.isna().any() or len(paip) != 47:
        raise ValueError("PAIP label reference is not 47 unique labeled cases")
    paip = paip.rename(columns={"y_true": "truth"})
    paip["cohort"] = "PAIP-2020"
    return cptac, paip


def evaluate_binary(predictions: pd.DataFrame, cohort: str, labels: pd.DataFrame) -> tuple[list[dict], pd.DataFrame]:
    rows, merged_all = [], []
    join_key = "patient_id" if cohort == "CPTAC-COAD" else "case_id"
    for arm in sorted(predictions.arm.unique()):
        pred = predictions.loc[
            predictions.cohort.eq(cohort) & predictions.arm.eq(arm) & predictions.task.eq("msi_mantis"),
            ["case_id", "patient_id", "prediction", "n_source_folds"],
        ].copy()
        merged = pred.merge(labels[[join_key, "truth"]], on=join_key, how="inner", validate="one_to_one")
        if len(merged) != len(labels) or merged[join_key].duplicated().any():
            raise ValueError(f"{cohort}/{arm} patient-label coverage mismatch: {len(merged)} != {len(labels)}")
        merged["task"] = "msi_mantis"
        y = merged.truth.to_numpy(dtype=int)
        score = merged.prediction.to_numpy(dtype=float)
        if set(np.unique(y)) != {0, 1} or not np.isfinite(score).all():
            raise ValueError(f"Invalid binary target values: {cohort}/{arm}")
        oof_threshold, source_info = source_threshold(arm)
        roc_threshold, roc_metrics = roc_95_sensitivity_point(y, score)
        source_metrics = operating_metrics(y, score, oof_threshold)
        rows.append({
            "cohort": cohort, "arm": arm, "task": "msi_mantis", "n": len(y),
            "n_positive": int(y.sum()), "n_negative": int(len(y) - y.sum()),
            "auroc": float(roc_auc_score(y, score)),
            "source_oof_95sens_threshold": oof_threshold,
            "source_oof_sensitivity": source_info["oof_sensitivity"],
            "source_oof_specificity": source_info["oof_specificity"],
            "target_sensitivity_at_source_threshold": source_metrics["sensitivity"],
            "target_specificity_at_source_threshold": source_metrics["specificity"],
            "target_npv_at_source_threshold": source_metrics["npv"],
            "target_roc_95sens_threshold": roc_threshold,
            "target_roc_sensitivity_at_95": roc_metrics["sensitivity"],
            "target_roc_specificity_at_95": roc_metrics["specificity"],
            "target_roc_npv_at_95": roc_metrics["npv"],
            "target_roc_tp": roc_metrics["tp"], "target_roc_fp": roc_metrics["fp"],
            "target_roc_tn": roc_metrics["tn"], "target_roc_fn": roc_metrics["fn"],
        })
        merged.insert(0, "arm", arm)
        merged.insert(0, "cohort", cohort)
        merged_all.append(merged)
    return rows, pd.concat(merged_all, ignore_index=True)


def evaluate_tmb(predictions: pd.DataFrame, labels: pd.DataFrame) -> tuple[list[dict], pd.DataFrame]:
    rows, merged_all = [], []
    for arm in sorted(predictions.arm.unique()):
        pred = predictions.loc[
            predictions.cohort.eq("CPTAC-COAD") & predictions.arm.eq(arm) & predictions.task.eq("tmb_continuous"),
            ["case_id", "patient_id", "prediction", "n_source_folds"],
        ].copy()
        merged = pred.merge(labels, on="patient_id", how="inner", validate="one_to_one")
        if len(merged) != len(labels) or merged.patient_id.duplicated().any():
            raise ValueError(f"CPTAC TMB patient-label coverage mismatch for {arm}")
        merged["task"] = "tmb_continuous"
        y = merged.tmb_continuous.to_numpy(dtype=float)
        score = merged.prediction.to_numpy(dtype=float)
        if len(y) != 106 or not np.isfinite(y).all() or not np.isfinite(score).all():
            raise ValueError(f"Invalid CPTAC TMB values for {arm}")
        rows.append({"cohort": "CPTAC-COAD", "arm": arm, "task": "tmb_continuous",
                     "n": len(y), "pearson_r": float(pearsonr(y, score)[0]),
                     "spearman_rho": float(spearmanr(y, score)[0]),
                     "rmse_log1p": float(np.sqrt(np.mean((y - score) ** 2)))})
        merged.insert(0, "arm", arm)
        merged.insert(0, "cohort", "CPTAC-COAD")
        merged_all.append(merged)
    return rows, pd.concat(merged_all, ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    args = parser.parse_args()
    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite evaluation output: {args.out_dir}")
    status = json.loads((args.input_dir / "run_status.json").read_text(encoding="utf-8"))
    summary = json.loads((args.input_dir / "summary.json").read_text(encoding="utf-8"))
    if status.get("status") != "W3_1_EXTERNAL_LABEL_FREE_INFERENCE_COMPLETE" or summary.get("target_labels_read") is not False:
        raise RuntimeError("External inference must be complete and label-blind before evaluation")
    pred_path = args.input_dir / "predictions.csv"
    predictions = pd.read_csv(pred_path, dtype={"case_id": str})
    required = {"cohort", "arm", "task", "case_id", "prediction", "n_source_folds"}
    if not required.issubset(predictions.columns) or predictions.duplicated(["cohort", "arm", "task", "case_id"]).any():
        raise ValueError("Invalid patient-level external prediction table")
    if not predictions.n_source_folds.eq(5).all() or not np.isfinite(predictions.prediction).all():
        raise ValueError("Predictions do not contain five-fold finite averages")

    feature_manifest = pd.read_csv(args.input_dir / "feature_manifest.csv", dtype={"case_id": str, "patient_id": str})
    cptac_map = feature_manifest.loc[feature_manifest.cohort.eq("CPTAC-COAD"), ["case_id", "patient_id"]].copy()
    if len(cptac_map) != 106 or cptac_map.case_id.duplicated().any() or cptac_map.patient_id.duplicated().any():
        raise ValueError("CPTAC feature manifest does not provide a one-to-one case/patient map")
    predictions = predictions.merge(cptac_map, on="case_id", how="left", validate="many_to_one")
    predictions.loc[predictions.cohort.eq("PAIP-2020"), "patient_id"] = predictions.loc[
        predictions.cohort.eq("PAIP-2020"), "case_id"
    ]
    if predictions.loc[predictions.cohort.eq("CPTAC-COAD"), "patient_id"].isna().any():
        raise ValueError("CPTAC UUID case IDs did not map to patient IDs")

    cptac_msi, paip_msi = binary_labels()
    cptac_tmb = pd.read_csv(CPTAC_TMB_LABELS, dtype={"case_id": str})[["case_id", "tmb_continuous"]]
    cptac_tmb = cptac_tmb.rename(columns={"case_id": "patient_id"})
    if cptac_tmb.patient_id.duplicated().any() or cptac_tmb.tmb_continuous.isna().any() or len(cptac_tmb) != 106:
        raise ValueError("CPTAC continuous-TMB label reference is not 106 unique patients")
    msi_rows_c, joined_c = evaluate_binary(predictions, "CPTAC-COAD", cptac_msi)
    msi_rows_p, joined_p = evaluate_binary(predictions, "PAIP-2020", paip_msi)
    tmb_rows, joined_t = evaluate_tmb(predictions, cptac_tmb)
    metrics = pd.DataFrame(msi_rows_c + msi_rows_p + tmb_rows)
    joined = pd.concat([joined_c, joined_p, joined_t], ignore_index=True, sort=False)
    args.out_dir.mkdir(parents=True, exist_ok=False)
    label_hashes = {str(path): sha256(path) for path in (CPTAC_MSI_LABELS, CPTAC_TMB_LABELS, PAIP_LABELS)}
    protocol = {
        "experiment": "W3-1 source-only CPTAC-COAD and PAIP 2020 external evaluation",
        "external_inference_dir": str(args.input_dir),
        "external_inference_summary_sha256": sha256(args.input_dir / "summary.json"),
        "target_metrics": {"CPTAC-COAD": ["MSI AUROC", "source-OOF fixed-threshold sensitivity/specificity/NPV",
                                             "descriptive target ROC operating point at >=95% sensitivity",
                                             "continuous TMB Pearson/Spearman/RMSE on log1p scale"],
                           "PAIP-2020": ["MSI AUROC", "source-OOF fixed-threshold sensitivity/specificity/NPV",
                                         "descriptive target ROC operating point at >=95% sensitivity"]},
        "source_threshold": "For each arm, maximum probability threshold achieving at least 95% sensitivity on pooled locked source OOF predictions.",
        "external_roc_threshold": "Descriptive target-cohort ROC point; not a deployment threshold and not used to modify predictions.",
        "label_sources_sha256": label_hashes,
        "no_target_model_fit": True, "no_target_calibration": True,
    }
    write_json(args.out_dir / "protocol.json", protocol)
    write_json(args.out_dir / "run_status.json", {"status": "running", "labels_joined": True,
                                                      "n_input_patient_predictions": len(predictions)})
    metrics.to_csv(args.out_dir / "metrics.csv", index=False, float_format="%.12g")
    joined.to_csv(args.out_dir / "evaluation_predictions.csv", index=False, float_format="%.12g")
    provenance = {
        "status": "W3_1_EXTERNAL_EVALUATION_COMPLETE",
        "prediction_file": str(pred_path), "prediction_sha256": sha256(pred_path),
        "source_inference_summary_sha256": sha256(args.input_dir / "summary.json"),
        "label_sources_sha256": label_hashes,
        "n_metric_rows": len(metrics), "n_joined_rows": len(joined),
        "label_use_boundary": "Labels were loaded only after the separate frozen external-inference artifact passed its label-blind completion checks.",
        "threshold_boundary": "The source threshold uses locked source OOF predictions; target ROC 95%-sensitivity thresholds are descriptive operating points, not deployment thresholds.",
        "output_sha256": {name: sha256(args.out_dir / name) for name in
                          ("protocol.json", "metrics.csv", "evaluation_predictions.csv")},
    }
    write_json(args.out_dir / "evaluation_manifest.json", provenance)
    summary = {"status": provenance["status"], "n_metric_rows": len(metrics),
               "n_joined_rows": len(joined),
               "metrics": json.loads(metrics.to_json(orient="records")),
               "output_sha256": provenance["output_sha256"]}
    write_json(args.out_dir / "summary.json", summary)
    write_json(args.out_dir / "run_status.json", {"status": summary["status"],
               "labels_joined": True, "n_metric_rows": len(metrics),
               "n_joined_rows": len(joined)})
    print(metrics.to_string(index=False))
    print(json.dumps(provenance, indent=2))


if __name__ == "__main__":
    main()
