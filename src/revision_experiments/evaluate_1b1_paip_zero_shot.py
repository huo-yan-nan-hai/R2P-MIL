#!/usr/bin/env python3
"""Post-inference PAIP label evaluation for the locked six-method predictions."""
from __future__ import annotations

import hashlib
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


SCRIPT_DIR = Path(__file__).resolve().parent
REVISION_DIR = SCRIPT_DIR.parent
OUT_DIR = Path("/home/datasets/public_datasets/zyb_data/CRC/results/jbhi_major_revision_20261214/wave1_zero_shot/1B_1_paip2020_msi")
PREDICTION_FILE = OUT_DIR / "predictions.csv"
LABEL_FILE = Path("/home/datasets/public_datasets/CRC_public_dataset/morphology/PAIP2020/traning_data_MSI.csv")
METHODS = ["R2P-MIL", "w/o Pathway", "TANGLE", "ABMIL", "WSI-only", "Shuffled RNA"]
N_BOOT = 10000
SEED = 20261214
POSITIVE = {"MSI-H", "MSI", "MSI-HIGH", "MSI HIGH", "MSI_H"}
NEGATIVE = {"MSS", "MSI-LOW", "MSI LOW", "STABLE"}
NUMERIC_LABEL_MAPPING = {"0": "MSI-LOW", "0.0": "MSI-LOW", "1": "MSI-H", "1.0": "MSI-H"}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def score_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict[str, float | None]:
    predicted = p >= threshold
    tp = int(np.sum(predicted & (y == 1)))
    fp = int(np.sum(predicted & (y == 0)))
    tn = int(np.sum(~predicted & (y == 0)))
    fn = int(np.sum(~predicted & (y == 1)))
    return {
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "sensitivity_at_source_threshold": tp / (tp + fn) if tp + fn else None,
        "specificity_at_source_threshold": tn / (tn + fp) if tn + fp else None,
        "npv_at_source_threshold": tn / (tn + fn) if tn + fn else None,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def bootstrap_indices(y: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    pos = np.flatnonzero(y == 1)
    neg = np.flatnonzero(y == 0)
    return np.concatenate([rng.choice(pos, size=len(pos), replace=True), rng.choice(neg, size=len(neg), replace=True)])


def as_number(value):
    if value is None or not np.isfinite(value):
        return None
    return float(value)


def main() -> None:
    status_path = OUT_DIR / "run_status.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    inference_completed_utc = status.get("inference_completed_utc") or status.get("completed_utc")
    pending_inference = (
        status.get("status") == "inference_complete_pending_label_evaluation"
        and status.get("target_labels_read") is False
    )
    completed_inference = (
        status.get("status") == "completed"
        and status.get("target_labels_read_after_inference") is True
        and bool(inference_completed_utc)
        and status.get("completed_folds") == 5
    )
    if not (pending_inference or completed_inference):
        raise RuntimeError("Refusing evaluation unless frozen inference completed before any target-label read")
    if not PREDICTION_FILE.is_file() or not LABEL_FILE.is_file():
        raise FileNotFoundError("Missing frozen prediction output or read-only PAIP label source")
    protocol = json.loads((OUT_DIR / "protocol.json").read_text(encoding="utf-8"))
    if protocol.get("training") or protocol.get("target_fitting") or protocol.get("target_calibration") or protocol.get("target_threshold_selection"):
        raise RuntimeError("Inference protocol is not a frozen zero-shot evaluation")
    if protocol.get("target_case_count") != 47 or protocol.get("feature_contract", {}).get("target_labels_read") is not False:
        raise RuntimeError("Unexpected target case scope or label-read marker in locked inference protocol")
    predictions = pd.read_csv(PREDICTION_FILE, dtype={"case_id": str, "method": str})
    if predictions.duplicated(["case_id", "method"]).any() or set(predictions["method"].unique()) != set(METHODS):
        raise ValueError("Prediction keys or method set are invalid")
    if predictions["case_id"].nunique() != 47 or len(predictions) != 47 * len(METHODS):
        raise ValueError("Frozen predictions do not cover 47 cases for all six methods")
    if not predictions["probability"].between(0, 1).all():
        raise ValueError("Non-probability predictions found")

    labels = pd.read_csv(LABEL_FILE, dtype=str)
    required = {"Sample ID", "Challenge_ID", "MSI status"}
    if not required.issubset(labels.columns):
        raise ValueError(f"PAIP label schema mismatch: {list(labels.columns)}")
    labels = labels[["Sample ID", "MSI status"]].copy()
    labels["case_id"] = labels["Sample ID"].astype(str).str.strip()
    raw_status = labels["MSI status"].astype(str).str.strip().str.upper()
    labels["status_normalized"] = raw_status.map(NUMERIC_LABEL_MAPPING).fillna(raw_status)
    if labels["case_id"].duplicated().any():
        raise ValueError("Duplicate PAIP sample IDs in label source")
    numeric_counts = raw_status.value_counts().to_dict()
    if numeric_counts != {"0": 35, "1": 12}:
        raise ValueError(f"Unexpected numeric PAIP label counts; refusing the documented mapping: {numeric_counts}")
    unknown = sorted(set(labels["status_normalized"]) - POSITIVE - NEGATIVE)
    if unknown:
        raise ValueError(f"Unrecognized PAIP MSI labels; no mapping inferred: {unknown}")
    labels["y_true"] = labels["status_normalized"].isin(POSITIVE).astype(int)
    joined = predictions.merge(labels[["case_id", "MSI status", "y_true"]], on="case_id", how="left", validate="many_to_one")
    if joined["y_true"].isna().any() or joined["case_id"].nunique() != 47:
        raise ValueError("PAIP label-prediction patient coverage mismatch")
    if labels["case_id"].nunique() != 47 or joined["y_true"].nunique() != 2:
        raise ValueError("Expected 47 labeled PAIP cases and both MSI classes")
    y = joined.loc[joined["method"].eq(METHODS[0]), "y_true"].to_numpy(dtype=int)
    if int(y.sum()) != 12 or int(len(y) - y.sum()) != 35:
        raise ValueError(f"Mapped class counts are not the published PAIP2020 training distribution: {int(y.sum())}/{int(len(y) - y.sum())}")
    case_order = joined.loc[joined["method"].eq(METHODS[0]), "case_id"].tolist()
    if len(set(case_order)) != 47:
        raise ValueError("Duplicate case set in R2P-MIL predictions")
    joined.to_csv(OUT_DIR / "labels_joined_predictions.csv", index=False, float_format="%.10g")

    rng = np.random.default_rng(SEED)
    bootstrap_values = {method: {name: [] for name in ["auroc", "auprc", "brier", "sensitivity_at_source_threshold", "specificity_at_source_threshold", "npv_at_source_threshold"]} for method in METHODS}
    paired_values = {method: {name: [] for name in ["auroc", "auprc", "brier"]} for method in METHODS if method != "R2P-MIL"}
    method_arrays = {}
    threshold_by_method = {}
    point = {}
    for method in METHODS:
        group = joined.loc[joined["method"].eq(method)].set_index("case_id").loc[case_order]
        p = group["probability"].to_numpy(dtype=float)
        threshold = float(group["source_threshold"].iloc[0])
        if not np.allclose(group["source_threshold"].to_numpy(dtype=float), threshold):
            raise ValueError(f"Method-specific source threshold varies across patients: {method}")
        method_arrays[method] = p
        threshold_by_method[method] = threshold
        point[method] = score_metrics(y, p, threshold)

    for _ in range(N_BOOT):
        idx = bootstrap_indices(y, rng)
        yb = y[idx]
        per_method = {}
        for method in METHODS:
            values = score_metrics(yb, method_arrays[method][idx], threshold_by_method[method])
            per_method[method] = values
            for name in bootstrap_values[method]:
                bootstrap_values[method][name].append(values[name] if values[name] is not None else np.nan)
        for method in paired_values:
            for name in paired_values[method]:
                paired_values[method][name].append(per_method["R2P-MIL"][name] - per_method[method][name])

    metric_rows = []
    for method in METHODS:
        for metric, estimate in point[method].items():
            if metric in {"tp", "fp", "tn", "fn"}:
                continue
            values = np.asarray(bootstrap_values[method][metric], dtype=float)
            valid = values[np.isfinite(values)]
            low, high = np.percentile(valid, [2.5, 97.5]) if len(valid) else (np.nan, np.nan)
            metric_rows.append({"method": method, "metric": metric, "estimate": as_number(estimate),
                                "ci95_low": as_number(low), "ci95_high": as_number(high),
                                "valid_bootstrap_replicates": int(len(valid)), "n": int(len(y)),
                                "positive": int(y.sum()), "negative": int(len(y) - y.sum()),
                                "source_threshold": threshold_by_method[method]})
        metric_rows.append({"method": method, "metric": "confusion_TP", "estimate": int(point[method]["tp"]), "n": int(len(y)), "positive": int(y.sum()), "negative": int(len(y) - y.sum()), "source_threshold": threshold_by_method[method]})
        for metric in ("confusion_FP", "confusion_TN", "confusion_FN"):
            base_key = metric.split("_")[1].lower()
            metric_rows.append({"method": method, "metric": metric, "estimate": int(point[method][base_key]), "n": int(len(y)), "positive": int(y.sum()), "negative": int(len(y) - y.sum()), "source_threshold": threshold_by_method[method]})
    pd.DataFrame(metric_rows).to_csv(OUT_DIR / "metrics.csv", index=False, float_format="%.10g")

    paired_rows = []
    for method, metrics in paired_values.items():
        for metric, values in metrics.items():
            arr = np.asarray(values, dtype=float)
            low, high = np.percentile(arr, [2.5, 97.5])
            delta = point["R2P-MIL"][metric] - point[method][metric]
            paired_rows.append({"contrast": f"R2P-MIL - {method}", "metric": metric,
                                "delta": float(delta), "ci95_low": float(low), "ci95_high": float(high),
                                "bootstrap_replicates": N_BOOT, "n": int(len(y))})
    pd.DataFrame(paired_rows).to_csv(OUT_DIR / "paired_differences.csv", index=False, float_format="%.10g")
    summary = {
        "status": "complete",
        "n": int(len(y)), "positive": int(y.sum()), "negative": int(len(y) - y.sum()),
        "methods": point,
        "source_thresholds_fixed_before_target_evaluation": threshold_by_method,
        "paired_differences_r2p_minus_comparators": paired_rows,
        "bootstrap": {"replicates": N_BOOT, "seed": SEED, "sampling": "paired patient bootstrap, stratified by observed MSI class; source thresholds held fixed"},
        "label_source_sha256": sha256(LABEL_FILE),
        "numeric_label_mapping": {
            "0": "MSI-L / non-MSI-H",
            "1": "MSI-H",
            "mapping_basis": "A PAIP2020 methods paper reports MSI-L=0 and MSI-H=1; the source CSV has 35 zeros and 12 ones, matching the published 35 MSI-L and 12 MSI-H cohort counts. No official numeric codebook was found, so this is a cross-source verified mapping rather than a direct codebook lookup.",
            "published_encoding_source": "Two-Stage Classification Method for MSI Status Prediction Based on Deep Learning Approach, Applied Sciences 2021, 11(1):254, doi:10.3390/app11010254",
            "published_cohort_count_source": "PAIP2020 training set: 47 slides, 12 MSI-H and 35 MSI-L",
            "observed_source_csv_counts": numeric_counts,
            "mapping_status": "cross_source_verified_no_official_numeric_codebook",
        },
        "prediction_sha256": sha256(PREDICTION_FILE),
        "deterministic_re_evaluation": completed_inference,
        "interpretation_boundary": "CIs quantify descriptive uncertainty in this small external cohort; target labels were accessed only after frozen predictions and thresholds were locked. No target fitting, calibration, model selection, or threshold adjustment occurred.",
    }
    write_json(OUT_DIR / "evaluation_protocol.json", {
        "analysis": "post-inference PAIP MSI evaluation",
        "evaluated_at_utc": now(),
        "label_file": str(LABEL_FILE),
        "label_file_sha256": sha256(LABEL_FILE),
        "prediction_file_sha256": sha256(PREDICTION_FILE),
        "inference_completed_utc": inference_completed_utc,
        "labels_opened_after_inference_complete": True,
        "target_fitting_or_calibration": False,
        "target_threshold_selection": False,
        "bootstrap": summary["bootstrap"],
        "status_mapping": {"positive": sorted(POSITIVE), "negative": sorted(NEGATIVE)},
        "numeric_status_mapping": {
            "0": "MSI-L / non-MSI-H",
            "1": "MSI-H",
            "mapping_status": "cross_source_verified_no_official_numeric_codebook",
            "observed_counts": numeric_counts,
        },
    })
    write_json(OUT_DIR / "summary.json", summary)
    evaluation_status = {
        "status": "completed",
        "inference_started_utc": status.get("started_utc"),
        "inference_completed_utc": inference_completed_utc,
        "label_evaluation_completed_utc": now(),
        "completed_folds": 5,
        "n_cases": len(y),
        "positive": int(y.sum()),
        "negative": int(len(y) - y.sum()),
        "n_rows": len(predictions),
        "target_labels_read_after_inference": True,
        "target_fitting_or_calibration": False,
        "target_threshold_selection": False,
        "metrics_bootstrap_replicates": N_BOOT,
        "label_source_sha256": sha256(LABEL_FILE),
        "prediction_sha256": sha256(PREDICTION_FILE),
        "gpu_peak_memory_bytes": status.get("gpu_peak_memory_bytes"),
        "deterministic_re_evaluation": completed_inference,
    }
    write_json(OUT_DIR / "evaluation_status.json", evaluation_status)
    write_json(status_path, {
        "status": "completed",
        "started_utc": status.get("started_utc"),
        "inference_completed_utc": inference_completed_utc,
        "label_evaluation_completed_utc": evaluation_status["label_evaluation_completed_utc"],
        "completed_folds": 5,
        "n_cases": len(y),
        "n_rows": len(predictions),
        "gpu_peak_memory_bytes": status.get("gpu_peak_memory_bytes"),
        "target_labels_read_during_inference": protocol.get("feature_contract", {}).get("target_labels_read") is False,
        "target_labels_read_after_inference": True,
        "target_fitting_or_calibration": False,
        "target_threshold_selection": False,
        "metrics_bootstrap_replicates": N_BOOT,
        "label_source_sha256": sha256(LABEL_FILE),
        "prediction_sha256": sha256(PREDICTION_FILE),
        "deterministic_re_evaluation": completed_inference,
    })
    print(json.dumps({"n": len(y), "positive": int(y.sum()), "metrics": point,
                      "paired": paired_rows, "label_sha256": sha256(LABEL_FILE)}, indent=2))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        out = Path("/home/datasets/public_datasets/zyb_data/CRC/results/jbhi_major_revision_20261214/wave1_zero_shot/1B_1_paip2020_msi")
        if out.exists():
            write_json(out / "evaluation_status.json", {"status": "failed", "updated_utc": now(), "traceback": traceback.format_exc()})
        raise
