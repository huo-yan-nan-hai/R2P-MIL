#!/usr/bin/env python3
"""Independent CPU audit for completed W3-4 full-label arms."""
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
DEFAULT_ROOT = REVISION / "wave3/W3_4/full_label_20261215_attempt1"
sys.path.insert(0, str(REVISION / "scripts"))
import run_w3_4_full_label as training

METRIC_TOL = 1e-8
ARMS = ("wsi_only", "abmil", "transmil", "r2p_pretrained")
TASKS = ("msi_mantis", "tmb_continuous")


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


def write_json_exclusive(path: Path, payload: dict) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite independent audit: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def audit_arm(root: Path, method: str, data_report: dict,
              folds: pd.DataFrame, clean: pd.DataFrame) -> dict:
    arm = root / method
    status = json.loads((arm / "run_status.json").read_text(encoding="utf-8"))
    protocol = json.loads((arm / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((arm / "summary.json").read_text(encoding="utf-8"))
    integrity = json.loads((arm / "integrity_audit.json").read_text(encoding="utf-8"))
    require(status.get("status") == "completed", f"W3-4 arm is not completed: {method}")
    require(status.get("method") == method and protocol.get("method") == method,
            f"W3-4 arm identity mismatch: {method}")
    require(protocol.get("outer_fold_sha256") == training.FOLD_SHA256,
            f"Locked fold SHA mismatch: {method}")
    require(protocol.get("master_sha256") == data_report["master_sha256"],
            f"Master label source changed: {method}")
    require(protocol.get("missing_slide_manifest_sha256") == data_report["missing_slide_manifest_sha256"],
            f"Missing-slide exclusion manifest changed: {method}")
    require(protocol.get("feature_manifest_sha256") == data_report["feature_manifest_sha256"],
            f"Feature manifest changed: {method}")
    require(protocol.get("test_partitions") == data_report["task_fold_coverage"],
            f"Locked test partitions differ from the independently rebuilt cohort: {method}")
    protocol_payload = dict(protocol)
    protocol_id = protocol_payload.pop("protocol_id", None)
    expected_protocol_id = hashlib.sha256(json.dumps(protocol_payload, sort_keys=True).encode()).hexdigest()
    require(protocol_id == expected_protocol_id == status.get("protocol_id"),
            f"Protocol ID mismatch: {method}")
    expected_completed = [{"fold": fold, "task": task} for fold in range(5) for task in TASKS]
    require(status.get("completed") == expected_completed, f"Completed fold/task roster mismatch: {method}")

    hashes = integrity.get("files_sha256", {})
    require(integrity.get("status") == "PASS" and int(integrity.get("verified_file_count", -1)) == len(hashes),
            f"Trainer's integrity manifest is incomplete: {method}")
    for relative, expected_hash in hashes.items():
        path = arm / relative
        require(path.is_file() and sha256(path) == expected_hash,
                f"W3-4 arm artifact hash mismatch {method}/{relative}")

    predictions = pd.read_csv(arm / "predictions.csv", dtype={"case_id": str})
    metrics = pd.read_csv(arm / "metrics.csv")
    require(len(predictions) == 656 and not predictions.duplicated(["task", "case_id"]).any(),
            f"Prediction count/uniqueness mismatch: {method}")
    require(len(metrics) == 20, f"Metric row count mismatch: {method}")
    folds = folds.copy()
    folds["case_id"] = folds.case_id.astype(str)
    checked_predictions, checked_metrics = 0, 0
    checkpoint_hashes = {}
    for task in TASKS:
        labels = training.task_labels(clean, task).copy()
        labels.index = labels.index.astype(str)
        regression = task == "tmb_continuous"
        expected_all = set()
        for fold in range(5):
            test_roster = folds.loc[folds.fold.astype(int).eq(fold), "case_id"].tolist()
            test = [case for case in test_roster if case in labels.index and pd.notna(labels.loc[case])]
            outer_train = [case for case in clean.index.astype(str)
                           if case in labels.index and pd.notna(labels.loc[case]) and case not in set(test)]
            expected_all.update(test)
            part = predictions.loc[predictions.task.eq(task) & predictions.fold.astype(int).eq(fold)].copy()
            require(len(part) == len(test) and set(part.case_id) == set(test),
                    f"Locked held-out OOF coverage mismatch {method}/{task}/fold{fold}")
            truth = labels.loc[part.case_id].to_numpy(float)
            pred = part.prediction.to_numpy(float)
            require(np.isfinite(pred).all(), f"Non-finite predictions {method}/{task}/fold{fold}")
            close(float(np.max(np.abs(truth - part.truth.to_numpy(float)))), 0.0,
                  f"truth alignment {method}/{task}/fold{fold}")

            checkpoint = arm / "fold_checkpoints" / f"{task}_fold{fold}.pt"
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            checkpoint_hashes[str(checkpoint)] = sha256(checkpoint)
            require(payload.get("method") == method and payload.get("task") == task and
                    int(payload.get("fold", -1)) == fold, f"Checkpoint identity mismatch {method}/{task}/fold{fold}")
            require(payload.get("outer_fold_sha256") == training.FOLD_SHA256,
                    f"Checkpoint fold hash mismatch {method}/{task}/fold{fold}")
            expected_seed = int(protocol["seed"]) + 100003 * fold + 7919 * (1 if regression else 0)
            require(int(payload.get("seed", -1)) == expected_seed,
                    f"Checkpoint seed mismatch {method}/{task}/fold{fold}")
            ckpt_test = set(map(str, payload.get("test_cases", [])))
            ckpt_train = set(map(str, payload.get("train_cases", [])))
            ckpt_val = set(map(str, payload.get("validation_cases", [])))
            require(ckpt_test == set(test), f"Checkpoint held-out IDs mismatch {method}/{task}/fold{fold}")
            require(not (ckpt_train & ckpt_val or ckpt_train & ckpt_test or ckpt_val & ckpt_test),
                    f"Train/validation/test patient overlap {method}/{task}/fold{fold}")
            require((ckpt_train | ckpt_val) == set(outer_train),
                    f"Inner split does not partition all eligible non-test patients {method}/{task}/fold{fold}")
            if method == "wsi_only":
                require(payload.get("pretraining_checkpoint") is None and payload.get("pretrain_sha256") is None,
                        f"WSI-only arm unexpectedly references molecular pretraining {task}/fold{fold}")
            if method == "r2p_pretrained":
                pretrain_path = Path(str(payload.get("pretraining_checkpoint")))
                require(pretrain_path.is_file() and sha256(pretrain_path) == payload.get("pretrain_sha256"),
                        f"Fold-matched R2P pretraining checkpoint mismatch {task}/fold{fold}")

            if regression:
                recomputed = {
                    "pearson": float(pearsonr(truth, pred)[0]),
                    "spearman": float(spearmanr(truth, pred)[0]),
                    "rmse_log1p": float(np.sqrt(np.mean((truth - pred) ** 2))),
                }
                close(float(np.max(np.abs(np.expm1(truth) - part.truth_raw.to_numpy(float)))), 0.0,
                      f"raw TMB truth transform {method}/fold{fold}")
                close(float(np.max(np.abs(np.expm1(pred) - part.prediction_raw.to_numpy(float)))), 0.0,
                      f"raw TMB prediction transform {method}/fold{fold}")
            else:
                require(set(np.unique(truth)) == {0.0, 1.0}, f"Missing MSI class {method}/fold{fold}")
                require(((pred >= 0.0) & (pred <= 1.0)).all(), f"Invalid MSI probability {method}/fold{fold}")
                recomputed = {"auroc": float(roc_auc_score(truth, pred))}
            for metric_name, value in recomputed.items():
                row = metrics.loc[metrics.task.eq(task) & metrics.fold.astype(int).eq(fold) &
                                  metrics.metric.eq(metric_name)]
                require(len(row) == 1, f"Missing/duplicate metric {method}/{task}/fold{fold}/{metric_name}")
                close(float(row.iloc[0].value), value, f"{method}/{task}/fold{fold}/{metric_name}")
                checked_metrics += 1
            checked_predictions += len(part)
        full = predictions.loc[predictions.task.eq(task)]
        require(len(full) == len(expected_all) and set(full.case_id) == expected_all,
                f"Five-fold OOF union mismatch {method}/{task}")

    require(checked_predictions == len(predictions) and checked_metrics == len(metrics),
            f"Unexpected unverified rows: {method}")
    require(int(summary.get("n_prediction_rows", -1)) == len(predictions) and
            int(summary.get("n_metric_rows", -1)) == len(metrics), f"Summary row counts mismatch: {method}")
    fold_summary = pd.DataFrame(summary.get("fold_averaged", []))
    for (task, metric), group in metrics.groupby(["task", "metric"], sort=True):
        row = fold_summary.loc[fold_summary.task.eq(task) & fold_summary.metric.eq(metric)]
        require(len(row) == 1 and int(row.iloc[0].n_folds) == 5, f"Summary coverage mismatch: {method}/{task}/{metric}")
        close(float(row.iloc[0].fold_mean), float(group.value.mean()), f"summary mean {method}/{task}/{metric}")
        close(float(row.iloc[0].fold_sd), float(group.value.std(ddof=1)), f"summary SD {method}/{task}/{metric}")

    return {
        "status": "PASS", "method": method, "protocol_id": protocol_id,
        "outer_fold_sha256": training.FOLD_SHA256,
        "n_prediction_rows": checked_predictions, "n_metric_rows_recomputed": checked_metrics,
        "n_output_hashes_verified": len(hashes), "n_checkpoints_verified": len(checkpoint_hashes),
        "checkpoint_sha256": checkpoint_hashes,
        "leakage_check": "All checkpoint train and validation patients are disjoint from the locked test fold and partition all eligible labeled non-test patients.",
        "metrics_summary": fold_summary.to_dict(orient="records"),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--arms", nargs="+", choices=ARMS, required=True)
    parser.add_argument("--audit-suffix", default="independent_audit.json")
    args = parser.parse_args()
    if len(set(args.arms)) != len(args.arms):
        raise ValueError("Duplicate arm requested")
    data_report, folds, clean, _ = training.make_full_cohort()
    require(data_report.get("status") == "PASS", "W3-4 source data contract failed")
    results = [audit_arm(args.out_root, method, data_report, folds, clean) for method in args.arms]
    for result in results:
        output = args.out_root / result["method"] / args.audit_suffix
        write_json_exclusive(output, result)
    print(json.dumps({"status": "PASS", "audited_arms": args.arms, "results": results}, indent=2))


if __name__ == "__main__":
    main()
