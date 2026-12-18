import os
#!/usr/bin/env python3
"""Independent CPU audit for completed W4-1 seed/method runs."""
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
REVISION = ROOT / "results/jbhi_major_revision_20261214"
STEP2 = ROOT / "data/tcga_crc_multimodal_step2_20260717_hallmark20_hvg_exclude_bad25"
MASTER = ROOT / "data/tcga_crc_multimodal_step1_20260707/tcga_crc_case_master.csv"
FOLD_FILE = STEP2 / "paired_5fold.csv"
FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
TASKS = ("msi_mantis", "tmb_continuous")
METRIC_TOL = 1e-8


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def close(observed: float, expected: float, label: str, tol: float = METRIC_TOL) -> None:
    require(math.isfinite(observed) and math.isfinite(expected) and abs(observed - expected) <= tol,
            f"Mismatch {label}: observed={observed}, expected={expected}, tolerance={tol}")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_checkpoint(path: Path) -> dict:
    safe_numpy_types = [
        np._core.multiarray._reconstruct,
        np._core.multiarray.scalar,
        np.ndarray,
        np.dtype,
        np.dtypes.Float64DType,
    ]
    with torch.serialization.safe_globals(safe_numpy_types):
        return torch.load(path, map_location="cpu", weights_only=True)


def compare_frames(observed: pd.DataFrame, expected: pd.DataFrame, keys: list[str], label: str) -> None:
    require(set(observed.columns) == set(expected.columns), f"Column mismatch {label}")
    columns = list(expected.columns)
    left = observed[columns].sort_values(keys, kind="stable").reset_index(drop=True)
    right = expected[columns].sort_values(keys, kind="stable").reset_index(drop=True)
    require(len(left) == len(right), f"Row count mismatch {label}")
    for column in columns:
        if pd.api.types.is_numeric_dtype(left[column]) or pd.api.types.is_numeric_dtype(right[column]):
            a = pd.to_numeric(left[column], errors="coerce").to_numpy(float)
            b = pd.to_numeric(right[column], errors="coerce").to_numpy(float)
            require(np.allclose(a, b, rtol=0.0, atol=5e-10, equal_nan=True),
                    f"Numeric row mismatch {label}/{column}")
        else:
            a = left[column].fillna("").astype(str).to_numpy()
            b = right[column].fillna("").astype(str).to_numpy()
            require(np.array_equal(a, b), f"String row mismatch {label}/{column}")


def task_labels(master: pd.DataFrame, task: str) -> pd.Series:
    column = "msi_mantis_label" if task == "msi_mantis" else "tmb_continuous_tmb_nonsynonymous"
    labels = master.set_index("case_id")[column]
    labels.index = labels.index.astype(str)
    return pd.to_numeric(labels, errors="coerce").dropna()


def audit_run(method: str, run_root: Path, folds: pd.DataFrame, master: pd.DataFrame,
              source_hashes: dict[str, str]) -> dict:
    status = read_json(run_root / "run_status.json")
    protocol = read_json(run_root / "protocol.json")
    summary = read_json(run_root / "summary.json")
    runner_integrity = read_json(run_root / "integrity_audit.json")
    seed = int(protocol["seed"])
    require(status.get("status") == "completed", f"Run not complete: {method}")
    require(status.get("method") == method and protocol.get("method") == method,
            f"Run identity mismatch: {method}")
    require(int(status.get("seed", -1)) == seed and seed in (20260716, 20260717),
            f"Seed mismatch: {method}")
    require(status.get("completed_folds") == list(range(5)), f"Fold roster mismatch: {method}")
    require(protocol.get("outer_fold_sha256") == FOLD_SHA256, f"Locked fold hash mismatch: {method}")
    require(protocol.get("tasks") == list(TASKS) and protocol.get("folds") == list(range(5)),
            f"Task/fold protocol mismatch: {method}")
    require(protocol.get("compute_device", {}).get("physical_gpu") == 4,
            f"Unexpected GPU in protocol: {method}")
    require(protocol.get("feature_transfer", {}).get("exact_tensor_equality") is True,
            f"Pinned-transfer exact-value check absent: {method}")
    implementation = protocol.get("implementation", {})
    for name, expected_hash in source_hashes.items():
        require(implementation.get(name) == expected_hash,
                f"Source hash mismatch {method}/{name}: {implementation.get(name)} != {expected_hash}")

    predictions = pd.read_csv(run_root / "predictions.csv", dtype={"case_id": str})
    metrics = pd.read_csv(run_root / "metrics.csv")
    require(len(predictions) == 656 and len(metrics) == 20,
            f"Unexpected OOF row counts: {method} predictions={len(predictions)} metrics={len(metrics)}")
    require(not predictions.duplicated(["task", "case_id"]).any(), f"Duplicate OOF patient rows: {method}")
    require(not metrics.duplicated(["task", "fold", "metric"]).any(), f"Duplicate metric rows: {method}")

    fold_ids = set(folds.case_id.astype(str))
    eligible = {task: set(task_labels(master, task).index) & fold_ids for task in TASKS}
    checked_predictions = 0
    checked_metrics = 0
    checkpoint_hashes: dict[str, str] = {}
    expected_entry = protocol.get("training_entrypoint", [None, None, None])
    expected_checkpoint_method = expected_entry[1] if len(expected_entry) > 1 else None

    for fold in range(5):
        fold_root = run_root / f"fold{fold}"
        fold_status = read_json(fold_root / f"status_fold{fold}.json")
        require(fold_status.get("status") == "completed" and int(fold_status.get("fold", -1)) == fold,
                f"Fold status incomplete: {method}/fold{fold}")
        fold_roster = set(folds.loc[folds.fold.astype(int).eq(fold), "case_id"].astype(str))

        pretrain_path = fold_root / "pretraining" / f"fold{fold}.pt"
        if pretrain_path.is_file():
            pretrain_complete = read_json(fold_root / "pretraining" / f"fold{fold}_completion.json")
            require(pretrain_complete.get("status") == "completed" and
                    sha256(pretrain_path) == pretrain_complete.get("sha256"),
                    f"Pretraining checkpoint hash/status mismatch: {method}/fold{fold}")
            pretrain = load_checkpoint(pretrain_path)
            require(int(pretrain.get("fold", -1)) == fold, f"Pretraining fold mismatch: {method}/fold{fold}")
            ptrain = set(map(str, pretrain.get("train_cases", [])))
            pval = set(map(str, pretrain.get("validation_cases", [])))
            require(not (ptrain & pval or ptrain & fold_roster or pval & fold_roster),
                    f"Pretraining patient leakage/overlap: {method}/fold{fold}")
            manifest = pretrain.get("rna_preprocessing_manifest", {})
            heldout = set(map(str, manifest.get("heldout_cases", [])))
            if heldout:
                require(heldout == fold_roster, f"Pretraining held-out roster mismatch: {method}/fold{fold}")
            checkpoint_hashes[str(pretrain_path)] = sha256(pretrain_path)

        for task in TASKS:
            labels = task_labels(master, task)
            expected_test = fold_roster & set(labels.index)
            part = predictions.loc[predictions.task.eq(task) & predictions.fold.astype(int).eq(fold)].copy()
            require(len(part) == len(expected_test) and set(part.case_id.astype(str)) == expected_test,
                    f"Held-out OOF coverage mismatch: {method}/{task}/fold{fold}")
            require(set(part.case_id.astype(str)) <= fold_roster, f"Wrong outer fold: {method}/{task}/fold{fold}")
            test_cases = part.case_id.astype(str).tolist()
            regression = task == "tmb_continuous"
            truth_column = "y_true_log1p" if regression else "y_true"
            score_column = "pred_log1p" if regression else "score"
            truth = pd.to_numeric(part[truth_column], errors="coerce").to_numpy(float)
            score = pd.to_numeric(part[score_column], errors="coerce").to_numpy(float)
            require(np.isfinite(truth).all() and np.isfinite(score).all(),
                    f"Non-finite prediction/label: {method}/{task}/fold{fold}")
            expected_truth = labels.loc[test_cases].to_numpy(float)
            if regression:
                expected_truth = np.log1p(expected_truth)
            require(np.allclose(truth, expected_truth, rtol=0.0, atol=5e-8),
                    f"Target truth mismatch: {method}/{task}/fold{fold}")
            if not regression:
                require(((score >= 0.0) & (score <= 1.0)).all(),
                        f"Invalid MSI probabilities: {method}/fold{fold}")
                recomputed = {"auc": float(roc_auc_score(truth, score))}
            else:
                recomputed = {"pearson": float(pearsonr(truth, score)[0]),
                              "spearman": float(spearmanr(truth, score)[0]),
                              "rmse": float(np.sqrt(np.mean((truth - score) ** 2)))}

            fold_metrics = metrics.loc[metrics.task.eq(task) & metrics.fold.astype(int).eq(fold)]
            for metric_name, value in recomputed.items():
                row = fold_metrics.loc[fold_metrics.metric.eq(metric_name)]
                require(len(row) == 1, f"Missing metric: {method}/{task}/fold{fold}/{metric_name}")
                close(float(row.iloc[0].value), value, f"metric {method}/{task}/fold{fold}/{metric_name}")
                require(int(row.iloc[0].n_test) == len(part), f"n_test mismatch: {method}/{task}/fold{fold}")
                if not regression:
                    require(int(row.iloc[0].n_positive_test) == int(truth.sum()),
                            f"positive count mismatch: {method}/fold{fold}")
                checked_metrics += 1

            child_pred_path = fold_root / "fold_outputs" / f"{task}_fold{fold}_predictions.csv"
            child_metric_path = fold_root / "fold_outputs" / f"{task}_fold{fold}_metrics.csv"
            completion_path = fold_root / "fold_outputs" / f"{task}_fold{fold}_completion.json"
            child_predictions = pd.read_csv(child_pred_path, dtype={"case_id": str})
            child_metrics = pd.read_csv(child_metric_path)
            require(set(child_predictions.columns) <= set(part.columns),
                    f"Unexpected child prediction columns: {method}/{task}/{fold}")
            compare_frames(child_predictions, part[child_predictions.columns], ["case_id"],
                           f"fold prediction files {method}/{task}/{fold}")
            compare_frames(child_metrics, fold_metrics, ["metric"], f"fold metric files {method}/{task}/{fold}")
            completion = read_json(completion_path)
            checkpoint_path = Path(completion["checkpoint"])
            require(completion.get("status") == "completed" and int(completion.get("n_test", -1)) == len(part),
                    f"Task completion mismatch: {method}/{task}/fold{fold}")
            require(checkpoint_path.is_file() and sha256(checkpoint_path) == completion.get("sha256"),
                    f"Task checkpoint hash mismatch: {method}/{task}/fold{fold}")
            require(sha256(child_pred_path) == completion.get("prediction_sha256"),
                    f"Task prediction hash mismatch: {method}/{task}/fold{fold}")
            payload = load_checkpoint(checkpoint_path)
            require(int(payload.get("fold", -1)) == fold and payload.get("task") == task,
                    f"Checkpoint task/fold mismatch: {method}/{task}/fold{fold}")
            require(int(payload.get("seed", -1)) == seed + 100003 * fold + 7919 * int(regression),
                    f"Checkpoint seed mismatch: {method}/{task}/fold{fold}")
            if expected_checkpoint_method is not None:
                require(payload.get("method") == expected_checkpoint_method,
                        f"Checkpoint method mismatch: {method}/{task}/fold{fold}")
            train_cases = set(map(str, payload.get("train_cases", [])))
            validation_cases = set(map(str, payload.get("validation_cases", [])))
            checkpoint_test = set(map(str, payload.get("test_cases", [])))
            outer_train = eligible[task] - expected_test
            require(checkpoint_test == expected_test, f"Checkpoint test roster mismatch: {method}/{task}/fold{fold}")
            require(not (train_cases & validation_cases or train_cases & checkpoint_test or
                         validation_cases & checkpoint_test),
                    f"Train/validation/test overlap: {method}/{task}/fold{fold}")
            require(train_cases | validation_cases == outer_train,
                    f"Inner split coverage mismatch: {method}/{task}/fold{fold}")
            pretrain_ref = payload.get("pretrain_checkpoint")
            pretrain_ref_hash = payload.get("pretrain_sha256")
            if pretrain_ref:
                pretrain_ref_path = Path(str(pretrain_ref))
                require(pretrain_ref_path.is_file() and sha256(pretrain_ref_path) == pretrain_ref_hash,
                        f"Downstream/pretraining checkpoint link mismatch: {method}/{task}/fold{fold}")
            checkpoint_hashes[str(checkpoint_path)] = sha256(checkpoint_path)
            checked_predictions += len(part)

    for task in TASKS:
        expected_all = eligible[task]
        observed_all = set(predictions.loc[predictions.task.eq(task), "case_id"].astype(str))
        require(observed_all == expected_all, f"Five-fold OOF union mismatch: {method}/{task}")
    require(checked_predictions == len(predictions) and checked_metrics == len(metrics),
            f"Unverified rows remain: {method}")
    require(int(summary.get("n_prediction_rows", -1)) == len(predictions) and
            int(summary.get("n_metric_rows", -1)) == len(metrics), f"Summary row counts mismatch: {method}")
    fold_summary = pd.DataFrame(summary.get("fold_averaged", []))
    for (task, metric_name), group in metrics.groupby(["task", "metric"], sort=True):
        row = fold_summary.loc[fold_summary.task.eq(task) & fold_summary.metric.eq(metric_name)]
        require(len(row) == 1 and int(row.iloc[0].n_folds) == 5,
                f"Summary fold count mismatch: {method}/{task}/{metric_name}")
        close(float(row.iloc[0].fold_mean), float(group.value.mean()), f"summary mean {method}/{task}/{metric_name}")
        close(float(row.iloc[0].fold_sd), float(group.value.std(ddof=1)), f"summary SD {method}/{task}/{metric_name}")

    listed_hashes = runner_integrity.get("file_sha256", {})
    require(runner_integrity.get("status") == "CREATED" and
            int(runner_integrity.get("n_files", -1)) == len(listed_hashes),
            f"Runner hash manifest malformed: {method}")
    hash_mismatches = []
    for relative, expected_hash in listed_hashes.items():
        path = run_root / relative
        require(path.is_file(), f"Runner manifest lists missing file: {method}/{relative}")
        observed_hash = sha256(path)
        if observed_hash != expected_hash:
            hash_mismatches.append({"path": relative, "manifest_sha256": expected_hash,
                                    "current_sha256": observed_hash})
    non_status_hash_mismatches = [row for row in hash_mismatches if row["path"] != "run_status.json"]
    require(not non_status_hash_mismatches,
            f"Runner artifact hash mismatch outside final status: {method}: {non_status_hash_mismatches}")

    final_hashes = {str(path.relative_to(run_root)).replace("\\", "/"): sha256(path)
                    for path in sorted(run_root.rglob("*")) if path.is_file() and not path.name.endswith(".tmp")}
    return {
        "method": method,
        "seed": seed,
        "run_root": str(run_root),
        "n_prediction_rows": checked_predictions,
        "n_fold_metrics_recomputed": checked_metrics,
        "n_downstream_checkpoints_verified": 10,
        "n_pretraining_checkpoints_verified": sum(1 for p in checkpoint_hashes if "/pretraining/" in p),
        "locked_outer_fold_sha256": FOLD_SHA256,
        "leakage_check": "Per-task test rosters match the locked fold; train/validation/test partitions are disjoint and cover eligible paired training patients; pretraining excludes the outer test fold.",
        "runner_integrity_manifest": {
            "listed_files": len(listed_hashes),
            "verified_except_final_status_rewrite": len(listed_hashes) - len(hash_mismatches),
            "post_manifest_mismatches": hash_mismatches,
            "interpretation": "The runner hashes run_status.json before its final completed-state rewrite; the independent final artifact hash map below records the terminal file bytes.",
        },
        "metrics": fold_summary.to_dict(orient="records"),
        "final_artifact_sha256": final_hashes,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action="append", required=True, metavar="METHOD=PATH")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(sha256(FOLD_FILE) == FOLD_SHA256, "Locked paired_5fold.csv hash mismatch")
    folds = pd.read_csv(FOLD_FILE, dtype={"case_id": str})
    folds["fold"] = pd.to_numeric(folds["fold"], errors="raise").astype(int)
    require(not folds.case_id.duplicated().any(), "Duplicate case in locked folds")
    master = pd.read_csv(MASTER, dtype={"case_id": str})
    require(not master.case_id.duplicated().any(), "Duplicate case in patient master")
    source_hashes = {
        "foldlocal_trainer_sha256": sha256(ROOT / "projects/02_tcga_multimodal_mol_guided/scripts/jbhi_resubmission/train_foldlocal_jbhi_models.py"),
        "wsi_only_trainer_sha256": sha256(ROOT / "projects/02_tcga_multimodal_mol_guided/scripts/jbhi_resubmission/train_jbhi_wsi_only.py"),
        "region_model_sha256": sha256(ROOT / "projects/02_tcga_multimodal_mol_guided/scripts/train_region_molecular_guided.py"),
        "coordinate_cache_adapter_sha256": sha256(REVISION / "scripts/run_w4_1_seed_config.py"),
    }
    runs = []
    seen = set()
    for item in args.run:
        method, separator, raw_path = item.partition("=")
        require(bool(separator) and bool(method) and bool(raw_path), f"Invalid --run value: {item}")
        require(method not in seen, f"Duplicate method: {method}")
        seen.add(method)
        runs.append(audit_run(method, Path(raw_path), folds, master, source_hashes))
    require(not args.out.exists(), f"Refusing to overwrite audit output: {args.out}")
    payload = {
        "status": "PASS_WITH_RUN_STATUS_HASH_EXCEPTION" if any(
            r["runner_integrity_manifest"]["post_manifest_mismatches"] for r in runs
        ) else "PASS",
        "audit_type": "independent_cpu_patient_level_oof_leakage_metric_checkpoint_and_hash_audit",
        "locked_outer_fold_sha256": FOLD_SHA256,
        "source_hashes": source_hashes,
        "audited_runs": runs,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(args.out.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(args.out)
    print(json.dumps({"status": payload["status"], "audited_methods": sorted(seen),
                      "audit_output": str(args.out), "audit_sha256": sha256(args.out)}, indent=2))


if __name__ == "__main__":
    main()
