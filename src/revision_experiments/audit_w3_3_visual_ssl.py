#!/usr/bin/env python3
"""Independent CPU audit for completed W3-3 visual-SSL folds."""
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
DEFAULT_ROOT = REVISION / "wave3/W3_3/visual_ssl_20261215_attempt1"
sys.path.insert(0, str(REVISION / "scripts"))
import run_w3_3_visual_ssl as training

METRIC_TOL = 1e-8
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


def write_exclusive(path: Path, value: dict) -> None:
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite audit report: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def audit(root: Path, requested_folds: list[int] | None) -> dict:
    status = json.loads((root / "run_status.json").read_text(encoding="utf-8"))
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    completed = list(map(int, status.get("completed_folds", [])))
    require(completed == sorted(set(completed)) and set(completed).issubset(set(range(5))),
            "Invalid completed-fold status list")
    folds_to_audit = completed if requested_folds is None else requested_folds
    if not folds_to_audit or len(set(folds_to_audit)) != len(folds_to_audit):
        raise ValueError("No folds selected or duplicate fold IDs requested")
    require(set(folds_to_audit).issubset(set(completed)),
            f"Requested fold is not marked complete: requested={folds_to_audit}, completed={completed}")
    require(protocol.get("outer_fold_sha256") == training.FOLD_SHA256,
            "Locked five-fold hash mismatch")
    require(protocol.get("rna_inputs_loaded") is False and protocol.get("pathway_targets_loaded") is False,
            "Protocol does not attest RNA/pathway-free pretraining")
    require(status.get("protocol_id") == protocol.get("protocol_id") and
            status.get("rna_inputs_loaded") is False,
            "Run status/protocol mismatch or RNA input flag is not false")
    protocol_payload = dict(protocol)
    protocol_id = protocol_payload.pop("protocol_id", None)
    expected_protocol_id = hashlib.sha256(json.dumps(protocol_payload, sort_keys=True).encode()).hexdigest()
    require(protocol_id == expected_protocol_id, "Protocol ID mismatch")

    if status.get("status") == "completed":
        require(completed == list(range(5)), "Completed run does not list all five folds")
        integrity = json.loads((root / "integrity_audit.json").read_text(encoding="utf-8"))
        require(integrity.get("status") == "W3_3_OUTPUT_HASHED" and
                integrity.get("protocol_id") == protocol_id, "Full-run integrity manifest mismatch")
        hashes = integrity.get("artifact_sha256", {})
        require(len(hashes) == int(integrity.get("n_artifacts", -1)), "Integrity artifact count mismatch")
        for relative, expected_hash in hashes.items():
            path = root / relative
            require(path.is_file() and sha256(path) == expected_hash, f"Output hash mismatch: {relative}")
    else:
        require(status.get("status") == "running", f"Unexpected run state: {status.get('status')}")
        hashes = {}

    predictions = pd.read_csv(root / "predictions.csv", dtype={"case_id": str})
    metrics = pd.read_csv(root / "metrics.csv")
    require(set(predictions.arm.unique()) == {"r2p_visual_ssl"}, "Unexpected arm in prediction table")
    require(set(metrics.arm.unique()) == {"r2p_visual_ssl"}, "Unexpected arm in metric table")
    folds, _, _ = training.load_image_only_fold_inputs(0)
    folds = folds.copy()
    folds["case_id"] = folds.case_id.astype(str)
    master = training.load_downstream_labels(folds)
    master.index = master.index.astype(str)
    checked_predictions, checked_metrics = 0, 0
    checkpoint_hashes = {}
    for fold in folds_to_audit:
        source_folds, fold_manifest, _ = training.load_image_only_fold_inputs(fold)
        outer_test_all = set(source_folds.loc[source_folds.fold.astype(int).eq(fold), "case_id"].astype(str))
        pretrain_path = root / "pretraining" / f"fold{fold}.pt"
        completion = json.loads((root / "pretraining" / f"fold{fold}_completion.json").read_text(encoding="utf-8"))
        pretrain_hash = sha256(pretrain_path)
        require(completion.get("status") == "completed" and int(completion.get("fold", -1)) == fold and
                completion.get("checkpoint_sha256") == pretrain_hash and
                completion.get("no_rna_inputs_loaded") is True,
                f"Visual pretraining completion/hash contract mismatch at fold {fold}")
        pretrain = torch.load(pretrain_path, map_location="cpu", weights_only=True)
        require(int(pretrain.get("fold", -1)) == fold and pretrain.get("protocol_id") == protocol_id,
                f"Pretraining checkpoint identity mismatch at fold {fold}")
        require(pretrain.get("gene_encoder_status") == "initialized but unused; no RNA inputs or pathway targets loaded",
                f"Gene/RNA encoder was not declared unused at fold {fold}")
        expected_pretrain_train = set(map(str, fold_manifest["train_cases"]))
        expected_pretrain_val = set(map(str, fold_manifest["validation_cases"]))
        pretrain_train = set(map(str, pretrain.get("train_cases", [])))
        pretrain_val = set(map(str, pretrain.get("validation_cases", [])))
        require(pretrain_train == expected_pretrain_train and pretrain_val == expected_pretrain_val,
                f"Pretraining inner split differs from fold-local manifest at fold {fold}")
        require(not (pretrain_train & pretrain_val or pretrain_train & outer_test_all or
                     pretrain_val & outer_test_all), f"Pretraining split leakage at fold {fold}")
        checkpoint_hashes[str(pretrain_path)] = pretrain_hash

        for task in TASKS:
            regression = task == "tmb_continuous"
            if regression:
                label_values = np.log1p(pd.to_numeric(master[training.base.continuous.TARGET_COL], errors="coerce"))
            else:
                label_values = pd.to_numeric(master[training.base.strict_eval.BINARY_TASKS[task]], errors="coerce")
            labels = pd.Series(label_values.to_numpy(), index=master.index)
            test_ids = [case for case in sorted(outer_test_all)
                        if case in labels.index and pd.notna(labels.loc[case])]
            part = predictions.loc[predictions.task.eq(task) & predictions.fold.astype(int).eq(fold)].copy()
            require(len(part) == len(test_ids) and set(part.case_id) == set(test_ids),
                    f"Locked OOF coverage mismatch for {task}/fold{fold}")
            truth = labels.loc[part.case_id].to_numpy(float)
            pred = part.prediction.to_numpy(float)
            require(np.isfinite(pred).all(), f"Non-finite prediction for {task}/fold{fold}")
            close(float(np.max(np.abs(truth - part.truth.to_numpy(float)))), 0.0,
                  f"truth alignment {task}/fold{fold}")
            checkpoint = root / "fold_checkpoints" / f"{task}_fold{fold}.pt"
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            checkpoint_hashes[str(checkpoint)] = sha256(checkpoint)
            require(payload.get("arm") == "r2p_visual_ssl" and payload.get("task") == task and
                    int(payload.get("fold", -1)) == fold and payload.get("protocol_id") == protocol_id,
                    f"Downstream checkpoint identity mismatch {task}/fold{fold}")
            require(payload.get("pretrain_sha256") == pretrain_hash and
                    Path(str(payload.get("pretrain_checkpoint"))).resolve() == pretrain_path.resolve(),
                    f"Downstream-to-visual-pretraining checkpoint link mismatch {task}/fold{fold}")
            ckpt_train = set(map(str, payload.get("train_cases", [])))
            ckpt_val = set(map(str, payload.get("validation_cases", [])))
            ckpt_test = set(map(str, payload.get("test_cases", [])))
            eligible_train = set(map(str, source_folds.loc[source_folds.fold.astype(int).ne(fold), "case_id"]))
            eligible_train = {case for case in eligible_train if case in labels.index and pd.notna(labels.loc[case])}
            require(ckpt_test == set(test_ids), f"Downstream checkpoint test IDs mismatch {task}/fold{fold}")
            require(not (ckpt_train & ckpt_val or ckpt_train & ckpt_test or ckpt_val & ckpt_test),
                    f"Downstream train/validation/test leakage {task}/fold{fold}")
            require((ckpt_train | ckpt_val) == eligible_train,
                    f"Downstream inner split does not partition source-training cases {task}/fold{fold}")
            if regression:
                recomputed = {
                    "pearson": float(pearsonr(truth, pred)[0]),
                    "spearman": float(spearmanr(truth, pred)[0]),
                    "rmse": float(np.sqrt(np.mean((truth - pred) ** 2))),
                }
            else:
                require(set(np.unique(truth)) == {0.0, 1.0}, f"Missing MSI class in fold {fold}")
                recomputed = {"auroc": float(roc_auc_score(truth, pred))}
            for metric, value in recomputed.items():
                saved = metrics.loc[metrics.task.eq(task) & metrics.fold.astype(int).eq(fold) & metrics.metric.eq(metric)]
                require(len(saved) == 1, f"Missing/duplicate metric {task}/fold{fold}/{metric}")
                close(float(saved.iloc[0].value), value, f"{task}/fold{fold}/{metric}")
                checked_metrics += 1
            checked_predictions += len(part)

    require(checked_predictions == sum(
        len(predictions.loc[predictions.fold.astype(int).isin(folds_to_audit) & predictions.task.eq(task)])
        for task in TASKS
    ), "Unexpected prediction rows in selected folds")
    selected_metrics = metrics.loc[metrics.fold.astype(int).isin(folds_to_audit)]
    require(len(selected_metrics) == checked_metrics, "Unexpected metric rows in selected folds")
    if status.get("status") == "completed":
        summary = json.loads((root / "summary.json").read_text(encoding="utf-8"))
        require(summary.get("status") == "completed" and
                int(summary.get("n_prediction_rows", -1)) == len(predictions),
                "Full-run summary prediction count mismatch")
        require(int(status.get("n_prediction_rows", -1)) == len(predictions) and
                int(status.get("n_metric_rows", -1)) == len(metrics),
                "Completed status row counts mismatch")
    report = {
        "status": "PASS_PARTIAL" if status.get("status") == "running" else "PASS",
        "experiment": protocol.get("experiment"), "protocol_id": protocol_id,
        "outer_fold_sha256": training.FOLD_SHA256,
        "run_status_at_audit": status.get("status"),
        "completed_folds_at_audit": completed,
        "audited_folds": folds_to_audit,
        "rna_inputs_loaded": False, "pathway_targets_loaded": False,
        "n_prediction_rows_recomputed": checked_predictions,
        "n_fold_metric_rows_recomputed": checked_metrics,
        "n_checkpoints_verified": len(checkpoint_hashes),
        "checkpoint_sha256": checkpoint_hashes,
        "full_run_integrity_hashes_verified": len(hashes),
        "warning": "A partial fold audit does not establish completion or validity of the remaining folds." if status.get("status") == "running" else None,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--folds", nargs="+", type=int, choices=range(5))
    parser.add_argument("--audit-output", type=Path)
    args = parser.parse_args()
    report = audit(args.out_root, args.folds)
    if args.audit_output:
        destination = args.audit_output
    elif report["status"] == "PASS":
        destination = args.out_root / "independent_audit.json"
    else:
        folds_tag = "_".join(map(str, report["audited_folds"]))
        destination = args.out_root / f"partial_independent_audit_folds_{folds_tag}.json"
    write_exclusive(destination, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
