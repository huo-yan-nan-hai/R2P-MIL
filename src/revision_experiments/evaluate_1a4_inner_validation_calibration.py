#!/usr/bin/env python3
"""Fit fold-specific MSI calibrators on inner validation and evaluate on outer OOF."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, log_loss,
                             roc_auc_score)


SCRIPT_DIR = Path(__file__).resolve().parent
REVISION = SCRIPT_DIR.parent
DRAFT = REVISION.parent
EVIDENCE = DRAFT / "evidence"
REFERENCE = EVIDENCE / "patient_reference"
VALIDATION_DIR = REVISION / "wave1_local_stats" / "1A_4_inner_validation_logits_retry_20261215"
FOLD_OUTPUTS = EVIDENCE / "foldlocal_verified" / "r2p_foldlocal" / "fold_outputs"
OUT_DIR = REVISION / "wave1_local_stats" / "1A_4_inner_validation_calibration_retry_20261215"
FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
N_ECE_BINS = 10
EPS = 1e-7


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def ece(y: np.ndarray, p: np.ndarray) -> float:
    edges = np.linspace(0.0, 1.0, N_ECE_BINS + 1)
    bin_ids = np.minimum(np.digitize(p, edges[1:-1], right=False), N_ECE_BINS - 1)
    total = 0.0
    for index in range(N_ECE_BINS):
        mask = bin_ids == index
        if mask.any():
            total += float(mask.mean()) * abs(float(y[mask].mean()) - float(p[mask].mean()))
    return total


def metrics(y: np.ndarray, p: np.ndarray) -> dict[str, float]:
    p = np.clip(p.astype(float), EPS, 1.0 - EPS)
    return {"AUROC": float(roc_auc_score(y, p)),
            "AUPRC": float(average_precision_score(y, p)),
            "Brier": float(brier_score_loss(y, p)),
            "Log_loss": float(log_loss(y, p, labels=[0, 1])),
            "ECE10": float(ece(y, p))}


def main() -> None:
    if OUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite calibration output: {OUT_DIR}")
    val_summary_path = VALIDATION_DIR / "summary.json"
    val_status_path = VALIDATION_DIR / "run_status.json"
    val_protocol_path = VALIDATION_DIR / "protocol.json"
    for path in (val_summary_path, val_status_path, val_protocol_path, VALIDATION_DIR / "inner_validation_logits.csv",
                 REFERENCE / "paired_5fold.csv", REFERENCE / "tcga_patient_labels_and_folds.csv"):
        if not path.is_file():
            raise FileNotFoundError(path)
    val_summary = json.loads(val_summary_path.read_text(encoding="utf-8"))
    val_status = json.loads(val_status_path.read_text(encoding="utf-8"))
    val_protocol = json.loads(val_protocol_path.read_text(encoding="utf-8"))
    if val_status.get("status") != "R2P_MSI_INNER_VALIDATION_FORWARD_COMPLETE" or val_status.get("labels_read") is not False:
        raise ValueError("Inner-validation forward is incomplete or read labels")
    if val_status.get("outer_test_predictions_or_labels_read") is not False:
        raise ValueError("Forward process accessed outer-test data")
    for name, expected in val_summary.get("output_sha256", {}).items():
        if sha256(VALIDATION_DIR / name) != expected:
            raise ValueError(f"Validation-forward hash mismatch: {name}")
    fold_file = REFERENCE / "paired_5fold.csv"
    if sha256(fold_file) != FOLD_SHA256:
        raise ValueError("Locked fold manifest SHA-256 mismatch")
    folds = pd.read_csv(fold_file, dtype={"case_id": str})
    folds["case_id"] = folds["case_id"].astype(str).str.strip()
    folds["fold"] = pd.to_numeric(folds["fold"], errors="raise").astype(int)
    labels = pd.read_csv(REFERENCE / "tcga_patient_labels_and_folds.csv", dtype={"case_id": str})
    labels["case_id"] = labels["case_id"].astype(str).str.strip()
    labels["fold"] = pd.to_numeric(labels["fold"], errors="raise").astype(int)
    labels["msi_mantis"] = pd.to_numeric(labels["msi_mantis"], errors="coerce")
    label_map = labels.set_index("case_id")["msi_mantis"]

    validation = pd.read_csv(VALIDATION_DIR / "inner_validation_logits.csv", dtype={"case_id": str})
    validation["case_id"] = validation["case_id"].astype(str).str.strip()
    validation["source_fold"] = pd.to_numeric(validation["source_fold"], errors="raise").astype(int)
    validation["patient_outer_fold"] = pd.to_numeric(validation["patient_outer_fold"], errors="raise").astype(int)
    validation["raw_logit"] = pd.to_numeric(validation["raw_logit"], errors="raise")
    validation["raw_probability"] = pd.to_numeric(validation["raw_probability"], errors="raise")
    validation["y_true"] = validation["case_id"].map(label_map)
    if validation["y_true"].isna().any() or validation.duplicated(["source_fold", "case_id"]).any():
        raise ValueError("Missing validation MSI labels or duplicate cases")
    validation["y_true"] = validation["y_true"].astype(int)
    if not np.isfinite(validation[["raw_logit", "raw_probability"]].to_numpy()).all():
        raise ValueError("Nonfinite validation predictions")
    if not (validation["source_fold"] != validation["patient_outer_fold"]).all():
        raise ValueError("A calibration patient overlaps the corresponding source fold's outer test set")

    input_paths = [fold_file, REFERENCE / "tcga_patient_labels_and_folds.csv", val_protocol_path,
                   val_summary_path, val_status_path, VALIDATION_DIR / "inner_validation_logits.csv"]
    input_paths += [FOLD_OUTPUTS / f"msi_mantis_fold{fold}_predictions.csv" for fold in range(5)]
    if any(not p.is_file() for p in input_paths):
        raise FileNotFoundError("A fold-local official OOF prediction is missing")
    protocol = {"status": "LOCKED_INNER_VALIDATION_CALIBRATION_EVALUATION",
                "locked_at_utc": datetime.now(timezone.utc).isoformat(),
                "calibrators": {"Platt": "unweighted LogisticRegression on validation raw logits, C=1e6, lbfgs",
                                "Isotonic": "IsotonicRegression(out_of_bounds=clip) on validation probabilities"},
                "outer_test_rule": "For each fold, fit the calibration map using only that source fold's stored inner-validation patients; apply it only to that fold's official held-out OOF patients.",
                "metrics": ["AUROC", "AUPRC", "Brier", "Log_loss", "ECE10"],
                "validation_selection_caveat": "The same inner-validation split was used to select the downstream checkpoint epoch. No outer-test label is used to fit calibration, but calibration estimates may retain inner-validation selection optimism.",
                "calibrator_fit_patient_counts": {str(f): int((validation["source_fold"] == f).sum()) for f in range(5)},
                "input_sha256": {str(p): sha256(p) for p in input_paths}, "gpu_used": False,
                "manuscript_tex_modified": False}
    OUT_DIR.mkdir(parents=True, exist_ok=False)
    write_json(OUT_DIR / "protocol.json", protocol)
    status_path = OUT_DIR / "run_status.json"
    write_json(status_path, {"status": "RUNNING", "started_at_utc": protocol["locked_at_utc"]})
    try:
        calibration_rows, knot_rows, prediction_rows, fold_metric_rows = [], [], [], []
        models = {}
        for fold in range(5):
            val = validation.loc[validation["source_fold"].eq(fold)].copy()
            yv = val["y_true"].to_numpy(dtype=int)
            if set(np.unique(yv)) != {0, 1}:
                raise ValueError(f"Fold {fold} inner validation lacks one MSI class")
            platt = LogisticRegression(C=1e6, solver="lbfgs", max_iter=2000)
            platt.fit(val["raw_logit"].to_numpy().reshape(-1, 1), yv)
            isotonic = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
            isotonic.fit(val["raw_probability"].to_numpy(dtype=float), yv)
            models[fold] = (platt, isotonic)
            calibration_rows.extend([
                {"source_fold": fold, "calibrator": "Platt", "n_validation": len(val),
                 "n_positive": int(yv.sum()), "n_negative": int(len(yv) - yv.sum()),
                 "coefficient_on_logit": float(platt.coef_[0, 0]), "intercept": float(platt.intercept_[0]),
                 "selection_metric": "inner-validation AUROC checkpoint; calibration fit uses same split"},
                {"source_fold": fold, "calibrator": "Isotonic", "n_validation": len(val),
                 "n_positive": int(yv.sum()), "n_negative": int(len(yv) - yv.sum()),
                 "coefficient_on_logit": None, "intercept": None,
                 "selection_metric": "inner-validation AUROC checkpoint; calibration fit uses same split"},
            ])
            for index, (x, y) in enumerate(zip(isotonic.X_thresholds_, isotonic.y_thresholds_)):
                knot_rows.append({"source_fold": fold, "x_probability": float(x), "y_calibrated": float(y)})

        for fold in range(5):
            path = FOLD_OUTPUTS / f"msi_mantis_fold{fold}_predictions.csv"
            test = pd.read_csv(path, dtype={"case_id": str})
            required = {"fold", "case_id", "y_true", "score", "method", "task"}
            if not required.issubset(test.columns):
                raise ValueError(f"Unexpected OOF prediction schema in {path}")
            test = test.loc[test["task"].eq("msi_mantis")].copy()
            test["case_id"] = test["case_id"].astype(str).str.strip()
            test["fold"] = pd.to_numeric(test["fold"], errors="raise").astype(int)
            test["y_true"] = pd.to_numeric(test["y_true"], errors="raise").astype(int)
            test["score"] = pd.to_numeric(test["score"], errors="raise").astype(float)
            if set(test["fold"]) != {fold} or test["case_id"].duplicated().any():
                raise ValueError(f"Invalid official held-out prediction rows for fold {fold}")
            if not np.array_equal(test["fold"].to_numpy(), test["case_id"].map(folds.set_index("case_id")["fold"]).to_numpy()):
                raise ValueError(f"OOF patient-fold mismatch for fold {fold}")
            truth_ref = test["case_id"].map(label_map)
            if truth_ref.isna().any() or not np.array_equal(test["y_true"].to_numpy(), truth_ref.to_numpy(dtype=int)):
                raise ValueError(f"OOF labels differ from locked patient reference for fold {fold}")
            if set(test["case_id"]) & set(validation.loc[validation["source_fold"].eq(fold), "case_id"]):
                raise ValueError(f"Fold {fold} calibrator includes its outer test cases")
            score = np.clip(test["score"].to_numpy(dtype=float), EPS, 1.0 - EPS)
            logits = np.log(score / (1.0 - score))
            platt, isotonic = models[fold]
            calibrated = {"Raw": score,
                          "Platt": platt.predict_proba(logits.reshape(-1, 1))[:, 1],
                          "Isotonic": isotonic.transform(score)}
            for name, values in calibrated.items():
                test_values = metrics(test["y_true"].to_numpy(dtype=int), values)
                fold_metric_rows.extend({"cohort": "TCGA-OOF", "source_fold": fold,
                                         "calibrator": name, "n": len(test), "metric": metric, "value": value}
                                        for metric, value in test_values.items())
                prediction_rows.extend({"case_id": case, "fold": fold, "y_true": int(y),
                                        "raw_probability": float(raw), "calibrator": name,
                                        "calibrated_probability": float(pred)}
                                       for case, y, raw, pred in zip(test["case_id"], test["y_true"], score, values))

        pred_frame = pd.DataFrame(prediction_rows)
        pooled_rows = []
        for name, group in pred_frame.groupby("calibrator", sort=False):
            # One row per patient is preserved for each calibration strategy.
            group = group.sort_values(["fold", "case_id"])
            pooled = metrics(group["y_true"].to_numpy(dtype=int), group["calibrated_probability"].to_numpy(dtype=float))
            pooled_rows.extend({"cohort": "TCGA-pooled-OOF", "calibrator": name, "n": len(group),
                                "metric": metric, "value": value}
                               for metric, value in pooled.items())
        fold_metric_frame = pd.DataFrame(fold_metric_rows)
        fold_mean_rows = []
        for name, group in fold_metric_frame.groupby("calibrator", sort=False):
            for metric, values in group.groupby("metric", sort=False):
                arr = values["value"].to_numpy(dtype=float)
                fold_mean_rows.append({"calibrator": name, "metric": metric, "five_fold_mean": float(arr.mean()),
                                       "five_fold_sample_sd": float(arr.std(ddof=1)), "n_folds": len(arr)})
        write_json(OUT_DIR / "calibrator_parameters.json", {"platt": [row for row in calibration_rows if row["calibrator"] == "Platt"],
                                                            "isotonic_knot_file": "isotonic_knots.csv"})
        pd.DataFrame(calibration_rows).to_csv(OUT_DIR / "calibrator_fit_by_fold.csv", index=False, float_format="%.12g")
        pd.DataFrame(knot_rows).to_csv(OUT_DIR / "isotonic_knots.csv", index=False, float_format="%.12g")
        pred_frame.to_csv(OUT_DIR / "calibrated_oof_predictions.csv", index=False, float_format="%.12g")
        fold_metric_frame.to_csv(OUT_DIR / "metrics_by_fold.csv", index=False, float_format="%.12g")
        pd.DataFrame(pooled_rows).to_csv(OUT_DIR / "pooled_oof_metrics.csv", index=False, float_format="%.12g")
        pd.DataFrame(fold_mean_rows).to_csv(OUT_DIR / "five_fold_metric_summary.csv", index=False, float_format="%.12g")
        outputs = {p.name: sha256(p) for p in sorted(OUT_DIR.iterdir())
                   if p.is_file() and p.name not in {"summary.json", "run_status.json"}}
        summary = {"status": "INNER_VALIDATION_CALIBRATION_OOF_EVALUATION_COMPLETE",
                   "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                   "n_validation_rows": len(validation), "n_outer_oof_patients": int(pred_frame.loc[pred_frame["calibrator"].eq("Raw"), "case_id"].nunique()),
                   "n_pooled_metric_rows": len(pooled_rows), "calibrators": ["Raw", "Platt", "Isotonic"],
                   "pooled_oof_metrics": pooled_rows, "five_fold_metric_summary": fold_mean_rows,
                   "outer_test_labels_used_to_fit_calibrator": False,
                   "validation_selection_caveat": protocol["validation_selection_caveat"],
                   "output_sha256": outputs}
        write_json(OUT_DIR / "summary.json", summary)
        write_json(status_path, {**summary, "started_at_utc": protocol["locked_at_utc"],
                                 "protocol_sha256": sha256(OUT_DIR / "protocol.json")})
        print(json.dumps(summary, indent=2), flush=True)
    except Exception as exc:
        write_json(status_path, {"status": "FAILED_INNER_VALIDATION_CALIBRATION",
                                 "failed_at_utc": datetime.now(timezone.utc).isoformat(),
                                 "error_type": type(exc).__name__, "error": str(exc)})
        raise


if __name__ == "__main__":
    main()
