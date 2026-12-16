#!/usr/bin/env python3
"""Independent CPU audit for locked-fold W3-5 TransMIL source training."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

REVISION = Path("/home/datasets/public_datasets/zyb_data/CRC/results/jbhi_major_revision_20261214")
DEFAULT_OUT = REVISION / "wave3/W3_5/transmil_tcga_20261215_attempt1"
sys.path.insert(0, str(REVISION / "scripts"))
import run_w3_5_transmil_tcga as training

METRIC_TOL = 1e-7


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def close(observed: float, expected: float, label: str) -> None:
    require(math.isfinite(observed) and math.isfinite(expected) and
            abs(observed - expected) <= METRIC_TOL,
            f"Metric mismatch {label}: observed={observed}, expected={expected}")


def write_json_exclusive(path: Path, value: dict) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite audit output: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--audit-output", type=Path)
    args = parser.parse_args()
    root = args.out_root
    status = json.loads((root / "run_status.json").read_text(encoding="utf-8"))
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
    integrity = json.loads((root / "integrity_audit.json").read_text(encoding="utf-8"))
    require(status.get("status") == "completed", "W3-5 source training is not complete")
    require(protocol.get("method") == "TransMIL", "Unexpected source method")
    require(protocol.get("outer_fold_sha256") == training.FOLD_SHA256, "Locked-fold hash differs")
    require(protocol.get("transmil_source_sha256") == training.TRANSMIL_SHA256, "TransMIL source hash differs")
    protocol_payload = dict(protocol)
    protocol_id = protocol_payload.pop("protocol_id", None)
    expected_protocol_id = hashlib.sha256(json.dumps(protocol_payload, sort_keys=True).encode()).hexdigest()
    require(protocol_id == expected_protocol_id == status.get("protocol_id"), "Protocol ID mismatch")
    require(status.get("completed") == [
        {"task": task, "fold": fold} for task in protocol["tasks"] for fold in range(5)
    ], "Completed task/fold list is incomplete or out of locked order")
    require(tuple(protocol["tasks"]) == training.TASKS, "Task list differs from locked W3-5 scope")
    require(integrity.get("status") == "CREATED", "Missing output integrity manifest")
    expected_files = integrity.get("file_sha256", {})
    require(len(expected_files) == int(integrity.get("n_files", -1)), "Integrity file count mismatch")
    for relative, expected_hash in expected_files.items():
        path = root / relative
        require(path.is_file() and sha256(path) == expected_hash, f"Output hash mismatch: {relative}")

    folds, _, master, data_report = training.load_data()
    require(data_report.get("status") == "PASS", "W3-5 source data preflight no longer passes")
    require(data_report.get("fold_sha256") == training.FOLD_SHA256, "Preflight fold hash mismatch")
    require(protocol.get("data_contract") == data_report, "Training protocol data contract mismatch")
    folds = folds.copy()
    folds["case_id"] = folds.case_id.astype(str)
    require(len(folds) == 344 and not folds.case_id.duplicated().any(), "Unexpected locked fold roster")

    predictions = pd.read_csv(root / "predictions.csv", dtype={"case_id": str})
    metrics = pd.read_csv(root / "metrics.csv")
    require(set(predictions.method.unique()) == {"TransMIL"}, "Unexpected method label")
    require(not predictions.duplicated(["task", "fold", "case_id"]).any(), "Duplicate OOF prediction rows")
    expected_metric_rows = 50
    require(len(metrics) == expected_metric_rows, f"Expected {expected_metric_rows} fold metric rows, got {len(metrics)}")

    checked_predictions = 0
    checked_metrics = 0
    checkpoint_hashes = {}
    for task in training.TASKS:
        labels = training.task_label_series(master, task).copy()
        labels.index = labels.index.astype(str)
        regression = task == "tmb_continuous"
        expected_oof = set()
        for fold in range(5):
            test_all = folds.loc[folds.fold.astype(int).eq(fold), "case_id"].tolist()
            test = [case for case in test_all if case in labels.index and pd.notna(labels.loc[case])]
            outer_train = [case for case in folds.loc[~folds.fold.astype(int).eq(fold), "case_id"].tolist()
                           if case in labels.index and pd.notna(labels.loc[case])]
            expected_oof.update(test)
            part = predictions.loc[predictions.task.eq(task) & predictions.fold.astype(int).eq(fold)].copy()
            require(set(part.case_id) == set(test) and len(part) == len(test),
                    f"OOF test-case coverage mismatch: {task}/fold{fold}")
            require(np.isfinite(part.prediction.to_numpy(float)).all(), f"Non-finite predictions: {task}/fold{fold}")
            truth = labels.loc[part.case_id].to_numpy(float)
            close(float(np.max(np.abs(truth - part.truth.to_numpy(float)))), 0.0,
                  f"truth alignment {task}/fold{fold}")
            ckpt_path = root / "fold_checkpoints" / f"{task}_fold{fold}.pt"
            payload = torch.load(ckpt_path, map_location="cpu", weights_only=True)
            checkpoint_hashes[str(ckpt_path)] = sha256(ckpt_path)
            require(payload.get("method") == "TransMIL" and payload.get("task") == task and
                    int(payload.get("fold", -1)) == fold, f"Checkpoint identity mismatch: {task}/fold{fold}")
            require(payload.get("outer_fold_sha256") == training.FOLD_SHA256 and
                    payload.get("transmil_source_sha256") == training.TRANSMIL_SHA256,
                    f"Checkpoint provenance mismatch: {task}/fold{fold}")
            expected_seed = int(protocol["seed"]) + 100003 * fold + 7919 * training.TASKS.index(task)
            require(int(payload.get("seed", -1)) == expected_seed,
                    f"Checkpoint seed mismatch: {task}/fold{fold}")
            ckpt_test = set(map(str, payload.get("test_cases", [])))
            ckpt_train = set(map(str, payload.get("train_cases", [])))
            ckpt_val = set(map(str, payload.get("validation_cases", [])))
            require(ckpt_test == set(test), f"Checkpoint test IDs differ from locked fold: {task}/fold{fold}")
            require(not (ckpt_train & ckpt_val or ckpt_train & ckpt_test or ckpt_val & ckpt_test),
                    f"Train/validation/test leakage: {task}/fold{fold}")
            require(ckpt_train | ckpt_val == set(outer_train),
                    f"Inner split does not partition outer training cases: {task}/fold{fold}")

            if regression:
                observed_metrics = {
                    "pearson": float(pearsonr(truth, part.prediction.to_numpy(float))[0]),
                    "spearman": float(spearmanr(truth, part.prediction.to_numpy(float))[0]),
                    "rmse_log1p": float(np.sqrt(np.mean((truth - part.prediction.to_numpy(float)) ** 2))),
                }
                close(float(np.max(np.abs(np.expm1(truth) - part.truth_raw.to_numpy(float)))), 0.0,
                      f"raw TMB truth alignment fold{fold}")
                close(float(np.max(np.abs(np.expm1(part.prediction.to_numpy(float)) - part.prediction_raw.to_numpy(float)))),
                      0.0, f"raw TMB prediction transform fold{fold}")
            else:
                values = part.prediction.to_numpy(float)
                require(((values >= 0) & (values <= 1)).all(), f"Invalid probability: {task}/fold{fold}")
                require(set(np.unique(truth)) == {0.0, 1.0}, f"Missing class in test fold: {task}/fold{fold}")
                observed_metrics = {"auroc": float(roc_auc_score(truth, values))}
            for metric_name, value in observed_metrics.items():
                row = metrics.loc[metrics.task.eq(task) & metrics.fold.astype(int).eq(fold) &
                                  metrics.metric.eq(metric_name)]
                require(len(row) == 1, f"Missing/duplicate metric {task}/fold{fold}/{metric_name}")
                close(float(row.iloc[0].value), value, f"{task}/fold{fold}/{metric_name}")
                checked_metrics += 1
            checked_predictions += len(part)

        full = predictions.loc[predictions.task.eq(task)]
        require(full.case_id.nunique() == len(expected_oof) and set(full.case_id) == expected_oof,
                f"Task OOF coverage mismatch: {task}")

    require(len(predictions) == checked_predictions, "Unexpected prediction rows outside the audited task/fold set")
    require(len(metrics) == checked_metrics, "Unexpected metric rows outside the recomputed metric set")
    require(int(summary.get("n_prediction_rows", -1)) == len(predictions), "Summary prediction count mismatch")
    require(int(summary.get("n_metric_rows", -1)) == len(metrics), "Summary metric count mismatch")
    fold_summary = pd.DataFrame(summary.get("fold_averaged", []))
    for (task, metric), group in metrics.groupby(["task", "metric"], sort=True):
        entry = fold_summary.loc[fold_summary.task.eq(task) & fold_summary.metric.eq(metric)]
        require(len(entry) == 1 and int(entry.iloc[0].n_valid_folds) == 5,
                f"Missing fold summary: {task}/{metric}")
        close(float(entry.iloc[0].fold_mean), float(group.value.mean()), f"summary mean {task}/{metric}")
        close(float(entry.iloc[0].fold_sd), float(group.value.std(ddof=1)), f"summary SD {task}/{metric}")

    report = {
        "status": "PASS", "experiment": protocol.get("experiment"),
        "protocol_id": protocol_id, "outer_fold_sha256": training.FOLD_SHA256,
        "transmil_source_sha256": training.TRANSMIL_SHA256,
        "n_locked_patients": len(folds), "n_tasks": len(training.TASKS),
        "n_prediction_rows": len(predictions), "n_metric_rows": len(metrics),
        "n_predictions_recomputed": checked_predictions, "n_metrics_recomputed": checked_metrics,
        "n_output_hashes_verified": len(expected_files),
        "n_checkpoints_verified": len(checkpoint_hashes),
        "checkpoint_sha256": checkpoint_hashes,
        "leakage_checks": "For every task/fold, checkpoint train and inner-validation cases are disjoint from the locked held-out test fold and partition the outer training patients.",
    }
    destination = args.audit_output or root / "independent_audit.json"
    write_json_exclusive(destination, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
