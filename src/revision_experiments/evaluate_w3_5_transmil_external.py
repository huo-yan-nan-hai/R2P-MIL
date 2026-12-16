#!/usr/bin/env python3
"""Evaluate label-blind W3-5 TransMIL external predictions without target fitting."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             log_loss, mean_absolute_error,
                             mean_squared_error, r2_score, roc_auc_score)

REVISION = Path(__file__).resolve().parents[1]
LABELS = REVISION / "wave3" / "W3_5" / "evaluation_labels"
CPTAC_MSI_LABELS = LABELS / "cptac_msi_labels.csv"
CPTAC_TMB_LABELS = LABELS / "cptac_tmb_labels.csv"
PAIP_LABELS = LABELS / "paip_msi_labels.csv"
FIXED_BINARY_THRESHOLD = 0.5


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def verify_inference_artifacts(input_dir: Path) -> tuple[dict, dict]:
    status = json.loads((input_dir / "run_status.json").read_text(encoding="utf-8"))
    protocol = json.loads((input_dir / "protocol.json").read_text(encoding="utf-8"))
    summary = json.loads((input_dir / "summary.json").read_text(encoding="utf-8"))
    audit = json.loads((input_dir / "integrity_audit.json").read_text(encoding="utf-8"))
    expected_status = "W3_5_TRANSMIL_EXTERNAL_LABEL_FREE_INFERENCE_COMPLETE"
    if status.get("status") != expected_status or summary.get("status") != expected_status:
        raise RuntimeError("W3-5 label-blind external inference is not complete")
    if any(obj.get("target_labels_read") is not False for obj in (status, summary, protocol)):
        raise RuntimeError("Inference artifact does not prove target-label isolation")
    if protocol.get("target_fit") is not False or protocol.get("target_finetuning") is not False:
        raise RuntimeError("External protocol permits target-cohort fitting")
    if protocol.get("target_calibration") is not False or protocol.get("target_threshold_selection") is not False:
        raise RuntimeError("External protocol permits target calibration or threshold selection")
    if audit.get("status") != "CREATED":
        raise RuntimeError("Missing label-free inference integrity manifest")
    files = audit.get("file_sha256", {})
    if len(files) != int(audit.get("n_files", -1)):
        raise RuntimeError("Inference integrity manifest file count mismatch")
    for relative, expected in files.items():
        path = input_dir / relative
        if not path.is_file() or sha256(path) != expected:
            raise RuntimeError(f"Inference artifact hash mismatch: {relative}")
    if summary.get("output_sha256", {}).get("predictions.csv") != sha256(input_dir / "predictions.csv"):
        raise RuntimeError("Patient prediction hash does not match inference summary")
    return protocol, summary


def verify_source_training(source_dir: Path) -> dict:
    status = json.loads((source_dir / "run_status.json").read_text(encoding="utf-8"))
    audit = json.loads((source_dir / "independent_audit.json").read_text(encoding="utf-8"))
    protocol = json.loads((source_dir / "protocol.json").read_text(encoding="utf-8"))
    if status.get("status") != "completed" or audit.get("status") != "PASS":
        raise RuntimeError("Require completed and independently audited TCGA source training")
    if protocol.get("method") != "TransMIL":
        raise RuntimeError("Unexpected source model")
    checkpoint_hashes = audit.get("checkpoint_sha256", {})
    if len(checkpoint_hashes) != 40:
        raise RuntimeError("Source audit does not contain all 40 task/fold checkpoint hashes")
    return {"source_protocol_sha256": sha256(source_dir / "protocol.json"),
            "source_audit_sha256": sha256(source_dir / "independent_audit.json"),
            "source_status_sha256": sha256(source_dir / "run_status.json"),
            "source_checkpoint_sha256": checkpoint_hashes}


def labels_binary(path: Path, cohort: str) -> pd.DataFrame:
    if cohort == "CPTAC-COAD":
        raw = pd.read_csv(path, dtype={"patient_id": str})
        raw = raw.loc[raw.task.eq("msi_mantis"), ["patient_id", "y_true"]].copy()
        if raw.empty or raw.patient_id.isna().any():
            raise ValueError("CPTAC MSI reference contains no valid patient labels")
        raw["y_true"] = pd.to_numeric(raw.y_true, errors="raise")
        if raw.groupby("patient_id").y_true.nunique().max() != 1:
            raise ValueError("Conflicting repeated CPTAC MSI labels")
        labels = raw.groupby("patient_id", as_index=False).agg(truth=("y_true", "first"))
        labels["patient_id"] = labels.patient_id.astype(str)
    elif cohort == "PAIP-2020":
        raw = pd.read_csv(path, dtype={"case_id": str})
        if not {"case_id", "y_true"}.issubset(raw.columns):
            raise ValueError("PAIP label reference lacks case_id/y_true")
        raw = raw[["case_id", "y_true"]].copy()
        raw["y_true"] = pd.to_numeric(raw.y_true, errors="raise")
        if raw.groupby("case_id").y_true.nunique().max() != 1:
            raise ValueError("Conflicting repeated PAIP MSI labels")
        labels = raw.groupby("case_id", as_index=False).agg(truth=("y_true", "first"))
        labels["case_id"] = labels.case_id.astype(str)
    else:
        raise ValueError(cohort)
    if not set(labels.truth.unique()).issubset({0, 1}):
        raise ValueError(f"Invalid {cohort} binary labels")
    return labels


def with_checked_metadata(frame: pd.DataFrame, cohort: str, task: str) -> pd.DataFrame:
    result = frame.copy()
    for column, expected in (("cohort", cohort), ("task", task)):
        if column in result.columns:
            if not result[column].astype(str).eq(expected).all():
                raise ValueError(f"Prediction rows contain unexpected {column} values")
        else:
            result[column] = expected
    columns = ["cohort", "task"] + [c for c in result.columns if c not in {"cohort", "task"}]
    return result.loc[:, columns]


def binary_metrics(frame: pd.DataFrame, cohort: str, label_source: Path) -> tuple[dict, pd.DataFrame]:
    if cohort == "CPTAC-COAD":
        labels = labels_binary(label_source, cohort)
        joined = frame.merge(labels, on="patient_id", how="inner", validate="one_to_one")
        key = "patient_id"
    else:
        labels = labels_binary(label_source, cohort)
        joined = frame.merge(labels, on="case_id", how="inner", validate="one_to_one")
        key = "case_id"
    if len(joined) != len(labels) or joined[key].duplicated().any():
        raise ValueError(f"{cohort} labeled-patient coverage mismatch: {len(joined)} vs {len(labels)}")
    y = joined.truth.to_numpy(dtype=int)
    score = joined.prediction.to_numpy(dtype=float)
    if set(np.unique(y)) != {0, 1} or not np.isfinite(score).all() or ((score < 0) | (score > 1)).any():
        raise ValueError(f"Invalid {cohort} MSI prediction/label values")
    pred = score >= FIXED_BINARY_THRESHOLD
    tp = int(np.sum((y == 1) & pred))
    fp = int(np.sum((y == 0) & pred))
    tn = int(np.sum((y == 0) & ~pred))
    fn = int(np.sum((y == 1) & ~pred))
    metric = {
        "cohort": cohort, "task": "msi_mantis", "n_labeled": len(y),
        "n_unlabeled_predictions": len(frame) - len(joined),
        "n_positive": int(y.sum()), "n_negative": int(len(y) - y.sum()),
        "auroc": float(roc_auc_score(y, score)),
        "auprc": float(average_precision_score(y, score)),
        "brier": float(brier_score_loss(y, score)),
        "log_loss": float(log_loss(y, np.clip(score, 1e-15, 1 - 1e-15), labels=[0, 1])),
        "fixed_threshold": FIXED_BINARY_THRESHOLD,
        "sensitivity_at_fixed_threshold": tp / (tp + fn) if tp + fn else math.nan,
        "specificity_at_fixed_threshold": tn / (tn + fp) if tn + fp else math.nan,
        "npv_at_fixed_threshold": tn / (tn + fn) if tn + fn else math.nan,
        "tp_at_fixed_threshold": tp, "fp_at_fixed_threshold": fp,
        "tn_at_fixed_threshold": tn, "fn_at_fixed_threshold": fn,
    }
    return metric, with_checked_metadata(joined, cohort, "msi_mantis")


def tmb_metrics(frame: pd.DataFrame, labels_path: Path) -> tuple[dict, pd.DataFrame]:
    labels = pd.read_csv(labels_path, dtype={"case_id": str})[["case_id", "tmb_continuous"]].copy()
    labels = labels.rename(columns={"case_id": "patient_id", "tmb_continuous": "truth_log1p"})
    labels["truth_log1p"] = pd.to_numeric(labels.truth_log1p, errors="raise")
    if (len(labels) != 106 or labels.patient_id.duplicated().any() or
            not np.isfinite(labels.truth_log1p.to_numpy(dtype=float)).all()):
        raise ValueError("CPTAC TMB reference must contain 106 unique nonmissing patients")
    joined = frame.merge(labels, on="patient_id", how="inner", validate="one_to_one")
    if len(joined) != len(labels) or joined.patient_id.duplicated().any():
        raise ValueError(f"CPTAC TMB patient coverage mismatch: {len(joined)} vs {len(labels)}")
    y = joined.truth_log1p.to_numpy(dtype=float)
    score = joined.prediction.to_numpy(dtype=float)
    if not np.isfinite(y).all() or not np.isfinite(score).all():
        raise ValueError("Non-finite CPTAC TMB values")
    metric = {
        "cohort": "CPTAC-COAD", "task": "tmb_continuous", "n_labeled": len(y),
        "pearson_r_log1p": float(pearsonr(y, score)[0]),
        "spearman_rho_log1p": float(spearmanr(y, score)[0]),
        "rmse_log1p": float(np.sqrt(mean_squared_error(y, score))),
        "mae_log1p": float(mean_absolute_error(y, score)),
        "r2_log1p": float(r2_score(y, score)),
    }
    return metric, with_checked_metadata(joined, "CPTAC-COAD", "tmb_continuous")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cptac-msi-labels", type=Path, default=CPTAC_MSI_LABELS)
    parser.add_argument("--cptac-tmb-labels", type=Path, default=CPTAC_TMB_LABELS)
    parser.add_argument("--paip-labels", type=Path, default=PAIP_LABELS)
    args = parser.parse_args()
    input_dir, source_dir, out_dir = args.input_dir, args.source_dir, args.out_dir
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite evaluation output: {out_dir}")

    inference_protocol, inference_summary = verify_inference_artifacts(input_dir)
    source_hashes = verify_source_training(source_dir)
    audited_checkpoint_hashes = source_hashes.pop("source_checkpoint_sha256")
    if Path(inference_protocol.get("source_root", "")).resolve() != source_dir.resolve():
        recorded_root = str(inference_protocol.get("source_root", "")).rstrip("/")
        if Path(recorded_root).name != source_dir.name:
            raise RuntimeError("External inference references a different source-training directory")
    if inference_protocol.get("source_protocol_sha256") != source_hashes["source_protocol_sha256"]:
        raise RuntimeError("Source protocol hash differs from the label-blind inference record")
    inferred_checkpoint_hashes = inference_summary.get("source_checkpoint_sha256", {})
    if len(inferred_checkpoint_hashes) != 10 or any(
            audited_checkpoint_hashes.get(path) != digest
            for path, digest in inferred_checkpoint_hashes.items()):
        raise RuntimeError("External inference checkpoints do not match the audited source weights")

    predictions = pd.read_csv(input_dir / "predictions.csv", dtype={"case_id": str})
    fold_predictions = pd.read_csv(input_dir / "fold_predictions.csv", dtype={"case_id": str})
    feature_manifest = pd.read_csv(input_dir / "feature_manifest.csv", dtype={"case_id": str, "patient_id": str})
    required = {"cohort", "task", "case_id", "prediction", "scale", "n_source_folds"}
    if not required.issubset(predictions.columns):
        raise ValueError("Patient prediction table schema mismatch")
    if predictions.duplicated(["cohort", "task", "case_id"]).any():
        raise ValueError("Duplicate patient-level external predictions")
    expected = {("CPTAC-COAD", "msi_mantis"): 106,
                ("CPTAC-COAD", "tmb_continuous"): 106,
                ("PAIP-2020", "msi_mantis"): 47}
    for (cohort, task), count in expected.items():
        rows = predictions[predictions.cohort.eq(cohort) & predictions.task.eq(task)]
        if len(rows) != count or rows.n_source_folds.ne(5).any() or not np.isfinite(rows.prediction).all():
            raise ValueError(f"Unexpected external patient prediction coverage: {cohort}/{task}")
        expected_scale = "probability" if task == "msi_mantis" else "log1p(TMB)"
        if rows.scale.ne(expected_scale).any():
            raise ValueError(f"Wrong prediction scale: {cohort}/{task}")
    if len(predictions) != sum(expected.values()):
        raise ValueError("Unexpected extra or missing external prediction tasks")
    if not set(predictions.scale.unique()).issubset({"probability", "log1p(TMB)"}):
        raise ValueError("Unexpected prediction scale")

    expected_fold_rows = 5 * sum(expected.values())
    if len(fold_predictions) != expected_fold_rows or fold_predictions.duplicated(
            ["cohort", "task", "fold", "case_id"]).any():
        raise ValueError("Fold-level external prediction coverage mismatch")
    if set(fold_predictions.fold.astype(int).unique()) != set(range(5)):
        raise ValueError("Unexpected source-fold IDs")
    fold_avg = fold_predictions.groupby(["cohort", "task", "case_id"], as_index=False).agg(
        fold_prediction=("prediction", "mean"), n_folds=("fold", "nunique"))
    check = predictions.merge(fold_avg, on=["cohort", "task", "case_id"], validate="one_to_one")
    if len(check) != len(predictions) or check.n_folds.ne(5).any() or not np.allclose(
            check.prediction, check.fold_prediction, rtol=1e-12, atol=1e-12):
        raise ValueError("Patient predictions do not equal the five-source-fold mean")
    checkpoint_hashes = inference_summary.get("source_checkpoint_sha256", {})
    recorded_source_root = str(inference_protocol["source_root"]).rstrip("/")
    if len(checkpoint_hashes) != 10:
        raise ValueError("Unexpected number of source checkpoint hashes")
    for row in fold_predictions.itertuples(index=False):
        key = f"{recorded_source_root}/fold_checkpoints/{row.task}_fold{int(row.fold)}.pt"
        if checkpoint_hashes.get(key) != row.source_checkpoint_sha256:
            raise ValueError(f"Fold prediction checkpoint provenance mismatch: {row.cohort}/{row.task}/fold{row.fold}")

    cptac_map = feature_manifest.loc[feature_manifest.cohort.eq("CPTAC-COAD"), ["case_id", "patient_id"]].copy()
    if len(cptac_map) != 106 or cptac_map.case_id.duplicated().any() or cptac_map.patient_id.duplicated().any():
        raise ValueError("CPTAC feature manifest is not a one-to-one 106-case mapping")
    if len(feature_manifest.loc[feature_manifest.cohort.eq("PAIP-2020")]) != 47:
        raise ValueError("PAIP feature manifest does not cover 47 cases")
    cptac_predictions = predictions[predictions.cohort.eq("CPTAC-COAD")].merge(
        cptac_map, on="case_id", how="left", validate="many_to_one")
    paip_predictions = predictions[predictions.cohort.eq("PAIP-2020")].copy()
    paip_predictions["patient_id"] = paip_predictions.case_id
    if cptac_predictions.patient_id.isna().any():
        raise ValueError("CPTAC prediction case-to-patient mapping is incomplete")

    # Labels are first opened only after inference completion, hash validation, and source audit checks.
    cptac_msi_rows, cptac_msi_join = binary_metrics(
        cptac_predictions[cptac_predictions.task.eq("msi_mantis")], "CPTAC-COAD", args.cptac_msi_labels)
    paip_msi_rows, paip_msi_join = binary_metrics(
        paip_predictions[paip_predictions.task.eq("msi_mantis")], "PAIP-2020", args.paip_labels)
    tmb_rows, tmb_join = tmb_metrics(
        cptac_predictions[cptac_predictions.task.eq("tmb_continuous")], args.cptac_tmb_labels)
    metrics = pd.DataFrame([cptac_msi_rows, paip_msi_rows, tmb_rows])
    joined = pd.concat([cptac_msi_join, paip_msi_join, tmb_join], ignore_index=True, sort=False)
    label_paths = (args.cptac_msi_labels, args.cptac_tmb_labels, args.paip_labels)
    label_hashes = {str(path.resolve()): sha256(path) for path in label_paths}
    out_dir.mkdir(parents=True, exist_ok=False)
    protocol = {
        "experiment": "W3-5 TransMIL external evaluation after label-blind source-only inference",
        "evaluator_source_sha256": sha256(Path(__file__).resolve()),
        "inference_dir": str(input_dir.resolve()),
        "inference_summary_sha256": sha256(input_dir / "summary.json"),
        "inference_integrity_manifest_sha256": sha256(input_dir / "integrity_audit.json"),
        "source_dir": str(source_dir.resolve()), **source_hashes,
        "label_source_sha256": label_hashes,
        "metrics": ["MSI AUROC", "MSI AUPRC", "Brier", "log loss",
                    "sensitivity/specificity/NPV at fixed probability 0.5",
                    "log1p(TMB) Pearson/Spearman/RMSE/MAE/R2"],
        "fixed_binary_threshold": FIXED_BINARY_THRESHOLD,
        "target_fit": False, "target_finetuning": False,
        "target_calibration": False, "target_threshold_selection": False,
        "label_access_boundary": "Labels are opened only after inference and all prediction hashes pass and the source TCGA run has a passing independent audit.",
        "target_prediction_coverage": {f"{c}/{t}": n for (c, t), n in expected.items()},
        "label_coverage": {"CPTAC-COAD MSI": len(cptac_msi_join),
                           "CPTAC-COAD continuous TMB": len(tmb_join),
                           "PAIP-2020 MSI": len(paip_msi_join)},
        "unlabeled_prediction_counts": {"CPTAC-COAD MSI": cptac_msi_rows["n_unlabeled_predictions"],
                                        "PAIP-2020 MSI": paip_msi_rows["n_unlabeled_predictions"]},
    }
    protocol["protocol_id"] = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    write_json(out_dir / "protocol.json", protocol)
    write_json(out_dir / "run_status.json", {"status": "running", "labels_joined": True,
                                               "n_metric_rows": len(metrics), "started_at_unix": time.time()})
    metrics.to_csv(out_dir / "metrics.csv", index=False, float_format="%.12g")
    joined.to_csv(out_dir / "evaluation_predictions.csv", index=False, float_format="%.12g")
    manifest = {
        "status": "W3_5_EXTERNAL_EVALUATION_COMPLETE",
        "prediction_sha256": sha256(input_dir / "predictions.csv"),
        "fold_prediction_sha256": sha256(input_dir / "fold_predictions.csv"),
        "input_integrity_manifest_sha256": sha256(input_dir / "integrity_audit.json"),
        "label_source_sha256": label_hashes,
        "n_metric_rows": len(metrics), "n_evaluation_rows": len(joined),
        "target_fit_or_calibration": False, "target_threshold_selection": False,
        "output_sha256": {name: sha256(out_dir / name) for name in
                          ("protocol.json", "metrics.csv", "evaluation_predictions.csv")},
    }
    write_json(out_dir / "evaluation_manifest.json", manifest)
    write_json(out_dir / "summary.json", {"status": manifest["status"],
                                             "metrics": json.loads(metrics.to_json(orient="records")),
                                             "n_evaluation_rows": len(joined),
                                             "output_sha256": manifest["output_sha256"]})
    write_json(out_dir / "run_status.json", {"status": manifest["status"],
                                               "n_metric_rows": len(metrics),
                                               "n_evaluation_rows": len(joined),
                                               "completed_at_unix": time.time()})
    print(metrics.to_string(index=False))
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
