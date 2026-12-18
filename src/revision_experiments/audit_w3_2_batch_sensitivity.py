import os
#!/usr/bin/env python3
"""Independent coverage, metric, checkpoint-link, and hash audit for W3-2."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(os.environ.get("DATA_ROOT", ".")) / "CRC"
STEP2 = ROOT / "data/tcga_crc_multimodal_step2_20260717_hallmark20_hvg_exclude_bad25"
FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
EXPECTED_BATCHES = (4, 16, 32, 64)
METRIC_TOL = 1e-7


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def close(a: float, b: float, label: str) -> None:
    if not (math.isfinite(a) and math.isfinite(b) and abs(a - b) <= METRIC_TOL):
        raise RuntimeError(f"Metric mismatch {label}: observed={a}, recomputed={b}")


def audit_integrity_manifest(batch_dir: Path) -> int:
    integrity = json.loads((batch_dir / "integrity_audit.json").read_text())
    require(integrity.get("status") == "W3_2_BATCH_OUTPUT_HASHED", "Wrong batch integrity status")
    checked = 0
    for relative, expected in integrity["artifact_sha256"].items():
        path = batch_dir / relative
        require(path.is_file(), f"Missing hashed artifact: {relative}")
        actual = sha256(path)
        require(actual == expected, f"Hash mismatch: {relative}")
        checked += 1
    require(checked == int(integrity["n_artifacts"]), "Integrity manifest artifact count mismatch")
    return checked


def audit_batch(root: Path, batch_size: int, folds: pd.DataFrame,
                master: pd.DataFrame, msi_col: str, tmb_col: str) -> dict:
    batch_dir = root / f"batch_{batch_size}"
    protocol = json.loads((batch_dir / "protocol.json").read_text())
    status = json.loads((batch_dir / "run_status.json").read_text())
    require(status.get("status") == "completed", f"Batch {batch_size} is not completed")
    require(status.get("completed_folds") == list(range(5)), f"Batch {batch_size} fold completion mismatch")
    require(status.get("protocol_id") == protocol.get("protocol_id"), "Batch protocol ID mismatch")
    require(int(protocol.get("effective_batch_size", -1)) == batch_size, "Wrong effective batch size")
    expected_hashes = audit_integrity_manifest(batch_dir)

    pred = pd.read_csv(batch_dir / "predictions.csv")
    metrics = pd.read_csv(batch_dir / "metrics.csv")
    retrieval = pd.read_csv(batch_dir / "retrieval_predictions.csv")
    summary = pd.read_csv(batch_dir / "summary.csv")
    require(len(pred) == 656, f"Batch {batch_size} prediction row count is {len(pred)}")
    require(len(retrieval) == 344, f"Batch {batch_size} retrieval row count is {len(retrieval)}")
    require(not pred.duplicated(["task", "case_id"]).any(), "Duplicate downstream OOF rows")
    require(not retrieval.duplicated(["case_id"]).any(), "Duplicate retrieval rows")
    fold_map = folds.set_index("case_id").fold.astype(int)
    master = master.copy()
    master[tmb_col] = pd.to_numeric(master[tmb_col], errors="coerce")
    master["_log1p_tmb"] = np.log1p(master[tmb_col])
    master[msi_col] = pd.to_numeric(master[msi_col], errors="coerce")

    recomputed_metrics = {}
    for task in ("msi_mantis", "tmb_continuous"):
        frame = pred[pred.task.eq(task)].copy()
        require(len(frame) == 328, f"{task}: expected 328 rows, got {len(frame)}")
        require(frame.case_id.isin(fold_map.index).all(), f"{task}: unknown case ID")
        require(frame.fold.astype(int).eq(frame.case_id.map(fold_map)).all(), f"{task}: fold assignment mismatch")
        require(frame.case_id.nunique() == 328, f"{task}: OOF case coverage is not unique")
        truth_col = msi_col if task == "msi_mantis" else "_log1p_tmb"
        expected_cases = {str(case) for case in fold_map.index
                          if case in master.index and pd.notna(master.loc[case, truth_col])}
        require(set(frame.case_id.astype(str)) == expected_cases, f"{task}: OOF case set mismatch")
        true_values = master.loc[frame.case_id.astype(str), truth_col].to_numpy(float)
        close(float(np.max(np.abs(true_values - frame.truth.to_numpy(float)))), 0.0,
              f"{task} truth alignment")
        expected_fold_counts = folds.loc[folds.case_id.isin(frame.case_id)].groupby("fold").size().to_dict()
        observed_fold_counts = frame.groupby("fold").size().to_dict()
        require({int(k): int(v) for k, v in observed_fold_counts.items()} ==
                {int(k): int(v) for k, v in expected_fold_counts.items()}, f"{task}: fold counts mismatch")
        for fold in range(5):
            part = frame[frame.fold.astype(int).eq(fold)]
            y = part.truth.to_numpy(float)
            p = part.prediction.to_numpy(float)
            if task == "msi_mantis":
                values = {"auroc": float(roc_auc_score(y, p))}
            else:
                values = {"pearson": float(pearsonr(y, p)[0]),
                          "spearman": float(spearmanr(y, p)[0]),
                          "rmse": float(np.sqrt(np.mean((y - p) ** 2)))}
            for metric, value in values.items():
                key = (fold, task, metric)
                recomputed_metrics[key] = value
                row = metrics[(metrics.fold.astype(int).eq(fold)) & metrics.task.eq(task) & metrics.metric.eq(metric)]
                require(len(row) == 1, f"Missing or duplicate metrics row: {key}")
                close(float(row.iloc[0].value), value, str(key))

    require(retrieval.case_id.isin(fold_map.index).all(), "Retrieval has unknown case ID")
    require(retrieval.fold.astype(int).eq(retrieval.case_id.map(fold_map)).all(), "Retrieval fold assignment mismatch")
    require(set(retrieval.case_id.astype(str)) == set(fold_map.index.astype(str)), "Retrieval does not cover all 344 cases")
    require(retrieval.correct_rank.ge(1).all(), "Invalid nonpositive retrieval rank")
    for fold in range(5):
        part = retrieval[retrieval.fold.astype(int).eq(fold)]
        n_test = int((folds.fold.astype(int) == fold).sum())
        require(len(part) == n_test, f"Retrieval fold {fold} count mismatch")
        require(part.correct_rank.le(n_test).all(), f"Retrieval rank exceeds fold candidate count in fold {fold}")
        for k in (1, 5, 10):
            value = float(part.correct_rank.le(k).mean())
            key = (fold, "slide_to_rna_retrieval", f"recall@{k}")
            row = metrics[(metrics.fold.astype(int).eq(fold)) & metrics.task.eq(key[1]) & metrics.metric.eq(key[2])]
            require(len(row) == 1, f"Missing retrieval metric row {key}")
            close(float(row.iloc[0].value), value, str(key))
            require(int(row.iloc[0].n_test) == n_test, f"Retrieval n_test mismatch {key}")

    for (task, metric), group in metrics.groupby(["task", "metric"], sort=True):
        values = group.value.to_numpy(float)
        row = summary[(summary.task == task) & (summary.metric == metric)]
        require(len(row) == 1, f"Missing summary row {(task, metric)}")
        close(float(row.iloc[0].fold_mean), float(values.mean()), f"summary mean {task}/{metric}")
        close(float(row.iloc[0].fold_sd), float(values.std(ddof=1)), f"summary SD {task}/{metric}")
        require(int(row.iloc[0].n_folds) == 5, f"Summary fold count mismatch {task}/{metric}")

    pre_root = batch_dir / "pretraining"
    for fold in range(5):
        ckpt = pre_root / f"fold{fold}.pt"
        completion = json.loads((pre_root / f"fold{fold}_completion.json").read_text())
        require(completion.get("status") == "completed", f"Missing pretraining completion fold {fold}")
        require(completion.get("checkpoint_sha256") == sha256(ckpt), f"Pretraining checkpoint hash mismatch fold {fold}")
        pre_hash = sha256(ckpt)
        for task in ("msi_mantis", "tmb_continuous"):
            fine_ckpt = batch_dir / "fold_checkpoints" / f"{task}_fold{fold}.pt"
            payload = torch.load(fine_ckpt, map_location="cpu", weights_only=True)
            require(payload.get("protocol_id") == protocol["protocol_id"], f"Downstream protocol ID mismatch {task}/fold{fold}")
            require(payload.get("pretrain_sha256") == pre_hash, f"Downstream pretraining linkage mismatch {task}/fold{fold}")
            require(set(payload.get("test_cases", [])) == set(pred[(pred.task == task) & pred.fold.astype(int).eq(fold)].case_id),
                    f"Checkpoint test-case set mismatch {task}/fold{fold}")
    return {"batch_size": batch_size, "status": "PASS", "n_predictions": len(pred),
            "n_retrieval_rows": len(retrieval), "n_metric_rows": len(metrics),
            "n_hashes_verified": expected_hashes,
            "fold_metric_rows_recomputed": len(recomputed_metrics)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", required=True, type=Path)
    parser.add_argument("--audit-output", type=Path)
    parser.add_argument("--batch-sizes", nargs="+", type=int, choices=EXPECTED_BATCHES,
                        help="audit completed batches only; omit to require and audit the full four-batch run")
    args = parser.parse_args()
    root = args.out_root
    root_status = json.loads((root / "run_status.json").read_text())
    completed_batches = tuple(root_status.get("completed_batch_sizes", []))
    requested_batches = tuple(args.batch_sizes or EXPECTED_BATCHES)
    require(requested_batches, "No batch sizes selected for audit")
    require(len(set(requested_batches)) == len(requested_batches), "Duplicate batch size requested")
    require(all(batch in completed_batches for batch in requested_batches),
            f"Requested batch has not completed: requested={requested_batches}, completed={completed_batches}")
    if args.batch_sizes is None:
        require(root_status.get("status") == "completed", "W3-2 root run is not completed")
        require(completed_batches == EXPECTED_BATCHES,
                "W3-2 did not complete all four batch sizes in the locked order")
    fold_file = STEP2 / "paired_5fold.csv"
    require(sha256(fold_file) == FOLD_SHA256, "Locked five-fold hash mismatch")
    folds = pd.read_csv(fold_file)
    require(len(folds) == 344 and not folds.case_id.duplicated().any(), "Unexpected fold roster")

    revision = ROOT / "results/jbhi_major_revision_20261214"
    scripts = revision / "scripts"
    sys_path = [str(scripts), str(ROOT / "projects/02_tcga_multimodal_mol_guided/scripts"),
                str(ROOT / "projects/02_tcga_multimodal_mol_guided/scripts/jbhi_resubmission"),
                str(ROOT / "projects/02_tcga_multimodal_mol_guided"), str(ROOT)]
    import sys
    sys.path[:0] = sys_path
    import run_w3_2_batch_sensitivity as w32
    base = w32.base
    msi_col = base.strict_eval.BINARY_TASKS["msi_mantis"]
    tmb_col = base.continuous.TARGET_COL
    master_file = ROOT / "data/tcga_crc_multimodal_step1_20260707/tcga_crc_case_master.csv"
    master = pd.read_csv(master_file, usecols=["case_id", msi_col, tmb_col]).set_index("case_id")

    results = [audit_batch(root, b, folds, master, msi_col, tmb_col) for b in requested_batches]
    report = {"status": "PASS_W3_2_INDEPENDENT_AUDIT" if requested_batches == EXPECTED_BATCHES
              else "PASS_W3_2_PARTIAL_INDEPENDENT_AUDIT",
              "fold_sha256": FOLD_SHA256, "audited_batch_sizes": list(requested_batches),
              "completed_batch_sizes_at_audit": list(completed_batches), "batches": results,
              "experiment": json.loads((root / "protocol.json").read_text()).get("experiment")}
    root_summary = pd.read_csv(root / "summary.csv")
    for batch_size in requested_batches:
        expected_summary = pd.read_csv(root / f"batch_{batch_size}" / "summary.csv")
        observed_summary = root_summary[root_summary.batch_size.astype(int).eq(batch_size)]
        require(len(observed_summary) == len(expected_summary),
                f"Root summary row count mismatch for batch size {batch_size}")
        joined = expected_summary.merge(observed_summary, on=["task", "metric"],
                                        suffixes=("_batch", "_root"), validate="one_to_one")
        for metric in ("fold_mean", "fold_sd"):
            delta = np.abs(joined[f"{metric}_batch"].to_numpy(float) - joined[f"{metric}_root"].to_numpy(float))
            require(np.isfinite(delta).all() and float(delta.max(initial=0.0)) <= METRIC_TOL,
                    f"Root summary {metric} mismatch for batch size {batch_size}")
    default_name = "independent_audit.json" if requested_batches == EXPECTED_BATCHES else (
        "independent_audit_batches_" + "_".join(map(str, requested_batches)) + ".json")
    destination = args.audit_output or (root / default_name)
    write_json(destination, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
