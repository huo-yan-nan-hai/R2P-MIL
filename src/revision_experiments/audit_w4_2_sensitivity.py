import os
#!/usr/bin/env python3
"""Independent CPU audit for completed W4-2 pathway/grid sensitivity runs."""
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
STEP1 = ROOT / "data/tcga_crc_multimodal_step1_20260707"
STEP2 = ROOT / "data/tcga_crc_multimodal_step2_20260717_hallmark20_hvg_exclude_bad25"
FOLD_FILE = STEP2 / "paired_5fold.csv"
MASTER_FILE = STEP1 / "tcga_crc_case_master.csv"
FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
EXPECTED_RUNNER_SHA256 = "58090b56d997480e317506e57637e335eae92a2ae062e7acba181cf181764531"
EXPECTED_CONFIGS = {
    "grid1792": {"n_pathways": 20, "grid_size": 1792.0, "pathway_weight": 0.1,
                 "no_region_relpos": False, "pathway_set": "locked_20"},
    "grid3584": {"n_pathways": 20, "grid_size": 3584.0, "pathway_weight": 0.1,
                 "no_region_relpos": False, "pathway_set": "locked_20"},
    "grid7168": {"n_pathways": 20, "grid_size": 7168.0, "pathway_weight": 0.1,
                 "no_region_relpos": False, "pathway_set": "locked_20"},
    "hallmark50": {"n_pathways": 50, "grid_size": 3584.0, "pathway_weight": 0.1,
                   "no_region_relpos": False, "pathway_set": "all_50_hallmarks"},
    "pathway_weight_005": {"n_pathways": 20, "grid_size": 3584.0, "pathway_weight": 0.05,
                           "no_region_relpos": False, "pathway_set": "locked_20"},
    "pathway_weight_030": {"n_pathways": 20, "grid_size": 3584.0, "pathway_weight": 0.3,
                           "no_region_relpos": False, "pathway_set": "locked_20"},
    "without_region_relpos": {"n_pathways": 20, "grid_size": 3584.0, "pathway_weight": 0.1,
                               "no_region_relpos": True, "pathway_set": "locked_20"},
}
METRIC_TOL = 1e-7


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def close(observed: float, expected: float, label: str) -> None:
    require(math.isfinite(observed) and math.isfinite(expected) and abs(observed - expected) <= METRIC_TOL,
            f"Metric mismatch {label}: observed={observed}, recomputed={expected}, tol={METRIC_TOL}")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def compare_manifest(directory: Path, manifest_path: Path, hash_field: str,
                     count_field: str, status_field: str, expected_status: str,
                     exact_coverage: bool = True) -> int:
    manifest = read_json(manifest_path)
    require(manifest.get(status_field) == expected_status, f"Unexpected hash-manifest status: {manifest_path}")
    entries = manifest.get(hash_field, {})
    require(isinstance(entries, dict) and entries, f"Empty hash manifest: {manifest_path}")
    actual_files = {str(p.relative_to(directory)).replace("\\", "/")
                    for p in directory.rglob("*") if p.is_file() and p.name != "integrity_audit.json"
                    and not p.name.endswith(".tmp")}
    require(set(entries) <= actual_files and (not exact_coverage or actual_files == set(entries)),
            f"Hash-manifest file coverage mismatch at {directory}: missing={sorted(set(entries)-actual_files)[:5]}, "
            f"unlisted={sorted(actual_files-set(entries))[:5] if exact_coverage else []}")
    for relative, expected in entries.items():
        require(sha256(directory / relative) == expected, f"Artifact SHA-256 mismatch: {directory / relative}")
    if count_field:
        require(int(manifest.get(count_field, -1)) == len(entries), f"Manifest file count mismatch: {manifest_path}")
    return len(entries)


def safe_checkpoint(path: Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    require(isinstance(payload, dict), f"Checkpoint is not a dictionary: {path}")
    return payload


def audit_run(run_root: Path, audit_output: Path | None) -> dict:
    require(run_root.is_dir(), f"Missing run directory: {run_root}")
    status = read_json(run_root / "run_status.json")
    protocol = read_json(run_root / "protocol.json")
    summary = read_json(run_root / "summary.json")
    name = str(protocol.get("config_name", ""))
    require(name in EXPECTED_CONFIGS, f"Unknown W4-2 configuration: {name}")
    require(status.get("status") == "completed" and status.get("config") == name,
            f"Run is not complete or identity mismatches: {name}")
    require(protocol.get("configuration") == EXPECTED_CONFIGS[name], f"Configuration mismatch: {name}")
    require(protocol.get("outer_fold_sha256") == FOLD_SHA256 and sha256(FOLD_FILE) == FOLD_SHA256,
            f"Locked outer-fold hash mismatch: {name}")
    require(int(protocol.get("seed", -1)) == 20260715, f"Seed mismatch: {name}")
    require(int(protocol.get("cpu_threads", -1)) == 4 and int(protocol.get("gpu", {}).get("physical_index", -1)) == 4,
            f"Unexpected compute resources in protocol: {name}")
    transfer = protocol.get("feature_transfer", {})
    require(transfer.get("exact_tensor_equality") is True and transfer.get("status") == "PASS",
            f"Pinned H2D exact-value check missing: {name}")
    require(protocol.get("math_or_rng_changed_by_cache") is False,
            f"Protocol indicates math/RNG changes: {name}")
    require(protocol.get("source_hashes", {}).get("this_script") == EXPECTED_RUNNER_SHA256,
            f"Runner source hash mismatch: {name}")
    require(summary.get("status") == "completed" and
            summary.get("downstream_summary", {}).get("status") == "completed",
            f"Summary is incomplete: {name}")

    root_hash_count = compare_manifest(run_root, run_root / "integrity_audit.json", "file_sha256",
                                       "n_files", "status", "CREATED")
    batch_root = run_root / "batch_4"
    batch_status = read_json(batch_root / "run_status.json")
    batch_protocol = read_json(batch_root / "protocol.json")
    require(batch_status.get("status") == "completed" and batch_status.get("completed_folds") == list(range(5)),
            f"Batch folds incomplete: {name}")
    require(batch_protocol.get("protocol_id") == summary.get("downstream_summary", {}).get("protocol_id") and
            batch_protocol.get("config_name") == name and batch_protocol.get("outer_fold_sha256") == FOLD_SHA256,
            f"Batch/root protocol mismatch: {name}")
    batch_hash_count = compare_manifest(batch_root, batch_root / "integrity_audit.json", "artifact_sha256",
                                        "n_artifacts", "status", "W4_2_BATCH_OUTPUT_HASHED",
                                        exact_coverage=False)

    folds = pd.read_csv(FOLD_FILE, dtype={"case_id": str})
    folds["case_id"] = folds.case_id.astype(str).str.strip()
    folds["fold"] = pd.to_numeric(folds.fold, errors="raise").astype(int)
    require(len(folds) == 344 and not folds.case_id.duplicated().any() and set(folds.fold) == set(range(5)),
            "Locked fold roster malformed")
    fold_map = folds.set_index("case_id").fold
    master = pd.read_csv(MASTER_FILE, dtype={"case_id": str}).set_index("case_id")
    msi = pd.to_numeric(master["msi_mantis_label"], errors="coerce")
    tmb = pd.to_numeric(master["tmb_continuous_tmb_nonsynonymous"], errors="coerce")
    tmb_log = np.log1p(tmb)

    predictions = pd.read_csv(batch_root / "predictions.csv", dtype={"case_id": str})
    metrics = pd.read_csv(batch_root / "metrics.csv")
    retrieval = pd.read_csv(batch_root / "retrieval_predictions.csv", dtype={"case_id": str})
    require(len(predictions) == 656 and not predictions.duplicated(["task", "case_id"]).any(),
            f"Unexpected/duplicate downstream predictions: {name}")
    require(len(metrics) == 35 and not metrics.duplicated(["task", "fold", "metric"]).any(),
            f"Unexpected/duplicate downstream metric rows: {name}")
    require(len(retrieval) == 344 and not retrieval.case_id.duplicated().any(),
            f"Unexpected/duplicate retrieval rows: {name}")

    fold_metric_rows = 0
    for task, labels, is_regression in (("msi_mantis", msi, False), ("tmb_continuous", tmb_log, True)):
        frame = predictions.loc[predictions.task.eq(task)].copy()
        expected_cases = set(fold_map.index) & set(labels.dropna().index.astype(str))
        require(len(frame) == len(expected_cases) == 328 and set(frame.case_id.astype(str)) == expected_cases,
                f"Patient OOF coverage mismatch: {name}/{task}")
        require(frame.fold.astype(int).eq(frame.case_id.map(fold_map)).all(),
                f"Fold assignment mismatch: {name}/{task}")
        truth = pd.to_numeric(frame.truth, errors="coerce").to_numpy(float)
        pred = pd.to_numeric(frame.prediction, errors="coerce").to_numpy(float)
        expected_truth = labels.loc[frame.case_id.astype(str)].to_numpy(float)
        require(np.isfinite(truth).all() and np.isfinite(pred).all(), f"Non-finite values: {name}/{task}")
        require(np.allclose(truth, expected_truth, rtol=0, atol=5e-8), f"Label alignment mismatch: {name}/{task}")
        if not is_regression:
            require(((pred >= 0) & (pred <= 1)).all(), f"MSI probabilities out of range: {name}")
        for fold in range(5):
            part = frame.loc[frame.fold.astype(int).eq(fold)]
            y = pd.to_numeric(part.truth, errors="raise").to_numpy(float)
            p = pd.to_numeric(part.prediction, errors="raise").to_numpy(float)
            values = ({"auroc": float(roc_auc_score(y, p))} if not is_regression else
                      {"pearson": float(pearsonr(y, p)[0]),
                       "spearman": float(spearmanr(y, p)[0]),
                       "rmse": float(np.sqrt(np.mean((y - p) ** 2)))})
            for metric, value in values.items():
                row = metrics.loc[metrics.task.eq(task) & metrics.fold.astype(int).eq(fold) & metrics.metric.eq(metric)]
                require(len(row) == 1, f"Missing fold metric: {name}/{task}/{fold}/{metric}")
                close(float(row.iloc[0].value), value, f"{name}/{task}/{fold}/{metric}")
                require(int(row.iloc[0].n_test) == len(part), f"n_test mismatch: {name}/{task}/{fold}")
                fold_metric_rows += 1

    require(retrieval.case_id.astype(str).isin(fold_map.index).all() and
            retrieval.fold.astype(int).eq(retrieval.case_id.astype(str).map(fold_map)).all(),
            f"Retrieval fold mapping mismatch: {name}")
    require(retrieval.correct_rank.ge(1).all(), f"Invalid retrieval ranks: {name}")
    for fold in range(5):
        part = retrieval.loc[retrieval.fold.astype(int).eq(fold)]
        n_test = int(folds.fold.eq(fold).sum())
        require(len(part) == n_test and part.correct_rank.le(n_test).all(),
                f"Retrieval roster/rank mismatch: {name}/fold{fold}")
        for k in (1, 5, 10):
            metric_row = metrics.loc[metrics.task.eq("slide_to_rna_retrieval") &
                                     metrics.fold.astype(int).eq(fold) & metrics.metric.eq(f"recall@{k}")]
            require(len(metric_row) == 1, f"Missing retrieval metric: {name}/fold{fold}/recall@{k}")
            close(float(metric_row.iloc[0].value), float(part.correct_rank.le(k).mean()),
                  f"{name}/fold{fold}/recall@{k}")
            require(int(metric_row.iloc[0].n_test) == n_test, f"Retrieval n_test mismatch: {name}/fold{fold}")
            fold_metric_rows += 1

    downstream_summary = summary["downstream_summary"]["summary"]
    for (task, metric), group in metrics.groupby(["task", "metric"], sort=True):
        row = [item for item in downstream_summary if item.get("task") == task and item.get("metric") == metric]
        require(len(row) == 1 and int(row[0].get("n_folds", -1)) == 5,
                f"Summary metric missing or wrong fold count: {name}/{task}/{metric}")
        close(float(row[0]["fold_mean"]), float(group.value.mean()), f"{name}/summary mean/{task}/{metric}")
        close(float(row[0]["fold_sd"]), float(group.value.std(ddof=1)), f"{name}/summary SD/{task}/{metric}")

    pathway = pd.read_csv(batch_root / "pathway_oof_predictions.csv", dtype={"case_id": str})
    pathway_metrics = pd.read_csv(batch_root / "pathway_oof_metrics_by_fold.csv")
    cross = pd.read_csv(batch_root / "pathway_oof_cross_specificity.csv")
    require(len(pathway) == 344 * int(protocol["configuration"]["n_pathways"]),
            f"Pathway OOF row count mismatch: {name}")
    require(not pathway.duplicated(["fold", "case_id", "pathway"]).any(),
            f"Duplicate pathway OOF row: {name}")
    pathways = sorted(pathway.pathway.astype(str).unique())
    n_pathways = len(pathways)
    require(n_pathways == int(protocol["configuration"]["n_pathways"]), f"Wrong pathway count: {name}")
    require(pathway.fold.astype(int).eq(pathway.case_id.astype(str).map(fold_map)).all(),
            f"Pathway OOF fold assignment mismatch: {name}")
    require(np.isfinite(pathway[["truth", "prediction"]].to_numpy(float)).all(),
            f"Non-finite pathway OOF values: {name}")
    require(len(pathway_metrics) == 5 * n_pathways and len(cross) == 5 * n_pathways * n_pathways,
            f"Pathway metric/cross-specificity matrix dimensions mismatch: {name}")
    pathway_metric_rows = 0
    cross_values: list[float] = []
    diag_values: list[float] = []
    offdiag_values: list[float] = []
    fold_macro_values = []
    for fold in range(5):
        part = pathway.loc[pathway.fold.astype(int).eq(fold)]
        require(part.case_id.nunique() == int(folds.fold.eq(fold).sum()) and
                part.groupby("case_id").pathway.nunique().eq(n_pathways).all(),
                f"Pathway fold coverage mismatch: {name}/fold{fold}")
        truth_wide = part.pivot(index="case_id", columns="pathway", values="truth").reindex(columns=pathways)
        pred_wide = part.pivot(index="case_id", columns="pathway", values="prediction").reindex(columns=pathways)
        fold_pathway_correlations = []
        for pw in pathways:
            y, p = truth_wide[pw].to_numpy(float), pred_wide[pw].to_numpy(float)
            values = {"pearson": float(pearsonr(y, p)[0]),
                      "spearman": float(spearmanr(y, p)[0]),
                      "rmse": float(np.sqrt(np.mean((y - p) ** 2)))}
            row = pathway_metrics.loc[pathway_metrics.fold.astype(int).eq(fold) & pathway_metrics.pathway.eq(pw)]
            require(len(row) == 1 and int(row.iloc[0].n_test) == len(y),
                    f"Pathway metric row missing/coverage mismatch: {name}/fold{fold}/{pw}")
            for metric, value in values.items():
                close(float(row.iloc[0][metric]), value, f"{name}/pathway/{fold}/{pw}/{metric}")
            pathway_metric_rows += 1
            fold_pathway_correlations.append(values["pearson"])
        fold_macro_values.append(float(np.mean(fold_pathway_correlations)))
        for true_pw in pathways:
            y = truth_wide[true_pw].to_numpy(float)
            for pred_pw in pathways:
                p = pred_wide[pred_pw].to_numpy(float)
                corr = float(pearsonr(y, p)[0])
                row = cross.loc[cross.fold.astype(int).eq(fold) & cross.true_pathway.eq(true_pw) &
                                cross.predicted_pathway.eq(pred_pw)]
                require(len(row) == 1, f"Cross-specificity row missing: {name}/fold{fold}/{true_pw}/{pred_pw}")
                close(float(row.iloc[0].pearson), corr,
                      f"{name}/cross-specificity/{fold}/{true_pw}/{pred_pw}")
                expected_diag = true_pw == pred_pw
                require(bool(row.iloc[0].is_diagonal) == expected_diag,
                        f"Cross-specificity diagonal flag mismatch: {name}")
                cross_values.append(corr)
                (diag_values if expected_diag else offdiag_values).append(corr)

    pathway_summary = summary.get("pathway_oof", {})
    close(float(pathway_summary["fold_mean_macro_pearson"]), float(np.mean(fold_macro_values)),
          f"{name}/pathway macro mean")
    close(float(pathway_summary["fold_sd_macro_pearson"]), float(np.std(fold_macro_values, ddof=1)),
          f"{name}/pathway macro SD")
    close(float(pathway_summary["fold_mean_cross_diagonal_pearson"]), float(np.mean(diag_values)),
          f"{name}/pathway diagonal mean")
    close(float(pathway_summary["fold_mean_cross_offdiagonal_pearson"]), float(np.mean(offdiag_values)),
          f"{name}/pathway off-diagonal mean")

    checkpoint_rosters_checked = 0
    pretraining_rosters_checked = 0
    pretraining_heldout_metadata_checked = 0
    pretraining_root = batch_root / "pretraining"
    for fold in range(5):
        test_cases = set(folds.loc[folds.fold.eq(fold), "case_id"].astype(str))
        pre_path = pretraining_root / f"fold{fold}.pt"
        pre_completion = read_json(pretraining_root / f"fold{fold}_completion.json")
        require(pre_completion.get("status") == "completed" and
                pre_completion.get("checkpoint_sha256") == sha256(pre_path),
                f"Pretraining completion/hash mismatch: {name}/fold{fold}")
        pre_payload = safe_checkpoint(pre_path)
        if "fold" in pre_payload:
            require(int(pre_payload["fold"]) == fold, f"Pretraining fold mismatch: {name}/fold{fold}")
        train = set(map(str, pre_payload.get("train_cases", [])))
        valid = set(map(str, pre_payload.get("validation_cases", [])))
        manifest = pre_payload.get("rna_preprocessing_manifest", {})
        heldout = set(map(str, manifest.get("heldout_cases", pre_payload.get("test_cases", []))))
        if train or valid or heldout:
            require(train and valid and not (train & valid or train & test_cases or valid & test_cases),
                    f"Pretraining patient leakage: {name}/fold{fold}")
            require(train | valid == set(fold_map.index.astype(str)) - test_cases,
                    f"Pretraining inner roster coverage mismatch: {name}/fold{fold}")
            if heldout:
                require(heldout == test_cases, f"Pretraining held-out roster mismatch: {name}/fold{fold}")
                pretraining_heldout_metadata_checked += 1
            pretraining_rosters_checked += 1

        pre_hash = sha256(pre_path)
        for task in ("msi_mantis", "tmb_continuous"):
            task_path = batch_root / "fold_checkpoints" / f"{task}_fold{fold}.pt"
            task_payload = safe_checkpoint(task_path)
            require(task_payload.get("protocol_id") == batch_protocol.get("protocol_id"),
                    f"Task checkpoint protocol mismatch: {name}/{task}/fold{fold}")
            require(task_payload.get("pretrain_sha256") == pre_hash,
                    f"Task checkpoint/pretraining link mismatch: {name}/{task}/fold{fold}")
            task_rows = predictions.loc[predictions.task.eq(task) & predictions.fold.astype(int).eq(fold)]
            expected_test = set(task_rows.case_id.astype(str))
            require(set(map(str, task_payload.get("test_cases", []))) == expected_test,
                    f"Task checkpoint test roster mismatch: {name}/{task}/fold{fold}")
            train_cases = set(map(str, task_payload.get("train_cases", [])))
            val_cases = set(map(str, task_payload.get("validation_cases", [])))
            require(train_cases and val_cases and not (train_cases & val_cases or train_cases & expected_test or
                                                       val_cases & expected_test),
                    f"Task checkpoint train/validation/test overlap or missing roster: {name}/{task}/fold{fold}")
            label_pool = set((set(fold_map.index) & set((msi if task == "msi_mantis" else tmb).dropna().index.astype(str))))
            outer_train = label_pool - expected_test
            require(train_cases | val_cases == outer_train,
                    f"Task checkpoint inner roster coverage mismatch: {name}/{task}/fold{fold}")
            checkpoint_rosters_checked += 1
    require(pretraining_rosters_checked == 5,
            f"Pretraining checkpoint lacks complete train/validation roster metadata: {name}")

    result = {
        "status": "PASS_W4_2_INDEPENDENT_AUDIT",
        "config": name,
        "run_root": str(run_root),
        "seed": int(protocol["seed"]),
        "outer_fold_sha256": FOLD_SHA256,
        "n_root_artifact_hashes_verified": root_hash_count,
        "n_batch_artifact_hashes_verified": batch_hash_count,
        "n_patient_predictions_checked": len(predictions),
        "n_downstream_fold_metrics_recomputed": fold_metric_rows,
        "n_pathway_predictions_checked": len(pathway),
        "n_pathway_metrics_recomputed": pathway_metric_rows,
        "n_cross_specificity_cells_recomputed": len(cross_values),
        "n_downstream_checkpoint_rosters_checked": checkpoint_rosters_checked,
        "n_pretraining_train_validation_rosters_checked": pretraining_rosters_checked,
        "n_pretraining_explicit_heldout_rosters_checked": pretraining_heldout_metadata_checked,
        "protocol_sha256": sha256(run_root / "protocol.json"),
        "summary_sha256": sha256(run_root / "summary.json"),
    }
    if audit_output:
        audit_output.parent.mkdir(parents=True, exist_ok=True)
        audit_output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--audit-output", type=Path)
    args = parser.parse_args()
    result = audit_run(args.run_root, args.audit_output)
    print(json.dumps(result, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
