#!/usr/bin/env python3
"""Validate PAIP outputs and restore inference metadata after evaluation."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


OUT_DIR = Path("/home/datasets/public_datasets/zyb_data/CRC/results/jbhi_major_revision_20261214/wave1_zero_shot/1B_1_paip2020_msi")
LABEL_FILE = Path("/home/datasets/public_datasets/CRC_public_dataset/morphology/PAIP2020/traning_data_MSI.csv")
METHODS = {"R2P-MIL", "w/o Pathway", "TANGLE", "ABMIL", "WSI-only", "Shuffled RNA"}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    snapshot_path = OUT_DIR / "inference_status_snapshot_before_labels.json"
    snapshot = read_json(snapshot_path)
    if snapshot.get("status") != "inference_complete_pending_label_evaluation" or snapshot.get("target_labels_read") is not False:
        raise RuntimeError("Invalid pre-label inference snapshot")

    protocol = read_json(OUT_DIR / "protocol.json")
    evaluation_protocol = read_json(OUT_DIR / "evaluation_protocol.json")
    summary = read_json(OUT_DIR / "summary.json")
    current_run = read_json(OUT_DIR / "run_status.json")
    current_eval = read_json(OUT_DIR / "evaluation_status.json")
    predictions = pd.read_csv(OUT_DIR / "predictions.csv")
    joined = pd.read_csv(OUT_DIR / "labels_joined_predictions.csv")
    fold_predictions = pd.read_csv(OUT_DIR / "fold_predictions.csv")
    metrics = pd.read_csv(OUT_DIR / "metrics.csv")
    paired = pd.read_csv(OUT_DIR / "paired_differences.csv")

    expected_prediction_hash = "bfacff71365c7a6cfcd546cc4c96bb048ae6d7358da6e9488cca4fbc0821f8d2"
    expected_label_hash = "7ab73e33b64c31384da64e33655dd4ce1ed0f75414c9f49fafc32b63a19d0384"
    if sha256(OUT_DIR / "predictions.csv") != expected_prediction_hash or sha256(LABEL_FILE) != expected_label_hash:
        raise RuntimeError("Frozen prediction or read-only label source hash changed")
    if protocol.get("training") or protocol.get("target_fitting") or protocol.get("target_calibration") or protocol.get("target_threshold_selection"):
        raise RuntimeError("Inference protocol violates frozen zero-shot evaluation")
    if protocol.get("feature_contract", {}).get("target_labels_read") is not False:
        raise RuntimeError("Target labels were marked as read during inference")
    if current_run.get("status") != "completed" or current_eval.get("status") != "completed":
        raise RuntimeError("Inference/evaluation is not currently complete")
    if summary.get("n") != 47 or summary.get("positive") != 12 or summary.get("negative") != 35:
        raise RuntimeError("Unexpected audited PAIP cohort counts")
    if len(predictions) != 282 or len(joined) != 282 or len(fold_predictions) != 1410:
        raise RuntimeError("PAIP prediction coverage does not match 47 cases x six methods x five folds")
    if set(predictions["method"].unique()) != METHODS or predictions["case_id"].nunique() != 47:
        raise RuntimeError("Patient-averaged prediction cohort or methods are incomplete")
    if len(metrics) != 60 or len(paired) != 15:
        raise RuntimeError("Metrics or paired comparison table is incomplete")
    if evaluation_protocol.get("target_fitting_or_calibration") is not False or evaluation_protocol.get("target_threshold_selection") is not False:
        raise RuntimeError("External labels were used for prohibited adaptation")

    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    inference_started = snapshot["started_utc"]
    inference_completed = snapshot["completed_utc"]
    gpu_peak = int(snapshot["gpu_peak_memory_bytes"])
    label_eval_completed = current_eval.get("label_evaluation_completed_utc")
    prediction_hash = sha256(OUT_DIR / "predictions.csv")
    label_hash = sha256(LABEL_FILE)

    evaluation_protocol["inference_started_utc"] = inference_started
    evaluation_protocol["inference_completed_utc"] = inference_completed
    evaluation_protocol["inference_status_snapshot_sha256"] = sha256(snapshot_path)
    write_json(OUT_DIR / "evaluation_protocol.json", evaluation_protocol)

    evaluation_status = {
        **current_eval,
        "status": "completed",
        "inference_started_utc": inference_started,
        "inference_completed_utc": inference_completed,
        "label_evaluation_completed_utc": label_eval_completed,
        "gpu_peak_memory_bytes": gpu_peak,
        "label_source_sha256": label_hash,
        "prediction_sha256": prediction_hash,
        "status_integrity_checked_utc": now,
    }
    run_status = {
        "status": "completed",
        "started_utc": inference_started,
        "inference_completed_utc": inference_completed,
        "label_evaluation_completed_utc": label_eval_completed,
        "completed_folds": 5,
        "n_cases": 47,
        "n_rows": 1410,
        "n_patient_method_predictions": 282,
        "gpu_peak_memory_bytes": gpu_peak,
        "target_labels_read_during_inference": False,
        "target_labels_read_after_inference": True,
        "target_fitting_or_calibration": False,
        "target_threshold_selection": False,
        "metrics_bootstrap_replicates": 10000,
        "label_source_sha256": label_hash,
        "prediction_sha256": prediction_hash,
        "deterministic_re_evaluation": True,
        "status_integrity_checked_utc": now,
    }
    write_json(OUT_DIR / "evaluation_status.json", evaluation_status)
    write_json(OUT_DIR / "run_status.json", run_status)
    write_json(OUT_DIR / "status_repair_audit.json", {
        "status": "completed",
        "repaired_at_utc": now,
        "reason": "Restore inference timestamps and GPU peak captured before label evaluation; prior evaluator status serialization had omitted these inference fields.",
        "snapshot_file": str(snapshot_path),
        "snapshot_sha256": sha256(snapshot_path),
        "validated": {
            "prediction_sha256": prediction_hash,
            "label_source_sha256": label_hash,
            "patient_method_predictions": len(predictions),
            "joined_predictions": len(joined),
            "fold_predictions": len(fold_predictions),
            "metrics_rows": len(metrics),
            "paired_difference_rows": len(paired),
            "method_set": sorted(METHODS),
            "n": 47,
            "positive": 12,
            "negative": 35,
        },
        "inference_run_status": run_status,
    })
    print(json.dumps({"run_status": run_status, "evaluation_status": evaluation_status}, indent=2))


if __name__ == "__main__":
    main()
