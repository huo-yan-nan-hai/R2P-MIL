#!/usr/bin/env python3
"""Independently audit W3-5 source-only external evaluation outputs."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             log_loss, mean_absolute_error,
                             mean_squared_error, r2_score, roc_auc_score)

FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
TOL = 1e-9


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
            abs(observed - expected) <= TOL,
            f"Metric mismatch {label}: observed={observed}, expected={expected}")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def audit(args: argparse.Namespace) -> dict:
    source_status = read_json(args.source_dir / "run_status.json")
    source_protocol = read_json(args.source_dir / "protocol.json")
    source_audit = read_json(args.source_dir / "independent_audit.json")
    require(source_status.get("status") == "completed", "TCGA source run is not complete")
    require(source_audit.get("status") == "PASS", "TCGA independent audit did not pass")
    require(source_audit.get("outer_fold_sha256") == FOLD_SHA256,
            "TCGA audit fold hash differs from the locked protocol")
    require(source_audit.get("n_prediction_rows") == 2594 and
            source_audit.get("n_metric_rows") == 50,
            "Unexpected audited TCGA source row counts")

    inference_status = read_json(args.inference_dir / "run_status.json")
    inference_protocol = read_json(args.inference_dir / "protocol.json")
    inference_manifest = read_json(args.inference_dir / "integrity_audit.json")
    require(inference_status.get("status") == "W3_5_TRANSMIL_EXTERNAL_LABEL_FREE_INFERENCE_COMPLETE",
            "Source-only inference is not complete")
    require(inference_status.get("target_labels_read") is False and
            inference_protocol.get("target_labels_read") is False,
            "Inference does not prove target-label isolation")
    for field in ("target_fit", "target_finetuning", "target_calibration",
                  "target_threshold_selection"):
        require(inference_protocol.get(field) is False,
                f"Inference protocol permits {field}")
    require(inference_status.get("n_fold_predictions") == 1295 and
            inference_status.get("n_patient_predictions") == 259,
            "Unexpected source-only inference coverage")
    require(inference_protocol.get("outer_fold_sha256") == FOLD_SHA256,
            "Inference references a different source fold hash")

    evaluation_status = read_json(args.evaluation_dir / "run_status.json")
    evaluation_protocol = read_json(args.evaluation_dir / "protocol.json")
    evaluation_manifest = read_json(args.evaluation_dir / "evaluation_manifest.json")
    metrics = pd.read_csv(args.evaluation_dir / "metrics.csv")
    joined = pd.read_csv(args.evaluation_dir / "evaluation_predictions.csv",
                         dtype={"case_id": str, "patient_id": str})
    require(evaluation_status.get("status") == "W3_5_EXTERNAL_EVALUATION_COMPLETE",
            "External evaluation status is not complete")
    require(evaluation_protocol.get("target_fit") is False and
            evaluation_protocol.get("target_finetuning") is False and
            evaluation_protocol.get("target_calibration") is False and
            evaluation_protocol.get("target_threshold_selection") is False,
            "Evaluation performed target-cohort adaptation")
    require(len(metrics) == 3 and len(joined) == 258,
            "Unexpected evaluation metric or patient-row count")
    require(not joined.duplicated(["cohort", "task", "patient_id"]).any(),
            "Duplicate evaluated patient/task rows")
    require(not metrics.duplicated(["cohort", "task"]).any(),
            "Duplicate evaluation metric rows")

    expected_counts = {
        ("CPTAC-COAD", "msi_mantis"): 105,
        ("PAIP-2020", "msi_mantis"): 47,
        ("CPTAC-COAD", "tmb_continuous"): 106,
    }
    metric_records = metrics.set_index(["cohort", "task"]).to_dict(orient="index")
    recomputed = []
    for key, expected_n in expected_counts.items():
        cohort, task = key
        frame = joined.loc[joined.cohort.eq(cohort) & joined.task.eq(task)].copy()
        require(len(frame) == expected_n, f"Patient coverage mismatch for {key}: {len(frame)}")
        recorded = metric_records[key]
        require(int(recorded["n_labeled"]) == expected_n,
                f"Reported label count mismatch for {key}")
        prediction = pd.to_numeric(frame.prediction, errors="raise").to_numpy(float)
        if task == "msi_mantis":
            truth = pd.to_numeric(frame.truth, errors="raise").to_numpy(int)
            require(set(np.unique(truth)) == {0, 1} and
                    np.isfinite(prediction).all() and
                    ((prediction >= 0) & (prediction <= 1)).all(),
                    f"Invalid MSI values for {cohort}")
            predicted = prediction >= 0.5
            tp = int(np.sum((truth == 1) & predicted))
            fp = int(np.sum((truth == 0) & predicted))
            tn = int(np.sum((truth == 0) & ~predicted))
            fn = int(np.sum((truth == 1) & ~predicted))
            values = {
                "n_positive": int(truth.sum()),
                "n_negative": int(len(truth) - truth.sum()),
                "auroc": float(roc_auc_score(truth, prediction)),
                "auprc": float(average_precision_score(truth, prediction)),
                "brier": float(brier_score_loss(truth, prediction)),
                "log_loss": float(log_loss(truth, np.clip(prediction, 1e-15, 1 - 1e-15),
                                           labels=[0, 1])),
                "sensitivity_at_fixed_threshold": tp / (tp + fn),
                "specificity_at_fixed_threshold": tn / (tn + fp),
                "npv_at_fixed_threshold": tn / (tn + fn),
                "tp_at_fixed_threshold": tp,
                "fp_at_fixed_threshold": fp,
                "tn_at_fixed_threshold": tn,
                "fn_at_fixed_threshold": fn,
            }
        else:
            truth = pd.to_numeric(frame.truth_log1p, errors="raise").to_numpy(float)
            require(np.isfinite(truth).all() and np.isfinite(prediction).all(),
                    "Non-finite continuous-TMB values")
            values = {
                "pearson_r_log1p": float(pearsonr(truth, prediction)[0]),
                "spearman_rho_log1p": float(spearmanr(truth, prediction)[0]),
                "rmse_log1p": float(np.sqrt(mean_squared_error(truth, prediction))),
                "mae_log1p": float(mean_absolute_error(truth, prediction)),
                "r2_log1p": float(r2_score(truth, prediction)),
            }
        for name, expected in values.items():
            observed = float(recorded[name])
            close(observed, expected, f"{cohort}/{task}/{name}")
        recomputed.append({"cohort": cohort, "task": task, **values})

    require(evaluation_manifest.get("n_evaluation_rows") == len(joined) and
            evaluation_manifest.get("n_metric_rows") == len(metrics),
            "Evaluation manifest row counts disagree")
    require(evaluation_manifest.get("prediction_sha256") ==
            sha256(args.inference_dir / "predictions.csv"),
            "Inference patient-prediction hash mismatch")
    require(evaluation_manifest.get("fold_prediction_sha256") ==
            sha256(args.inference_dir / "fold_predictions.csv"),
            "Inference fold-prediction hash mismatch")
    require(evaluation_protocol.get("inference_summary_sha256") ==
            sha256(args.inference_dir / "summary.json"),
            "Inference summary hash mismatch")
    require(evaluation_protocol.get("inference_integrity_manifest_sha256") ==
            sha256(args.inference_dir / "integrity_audit.json"),
            "Inference integrity-manifest hash mismatch")
    require(evaluation_protocol.get("source_status_sha256") ==
            sha256(args.source_dir / "run_status.json") and
            evaluation_protocol.get("source_protocol_sha256") ==
            sha256(args.source_dir / "protocol.json") and
            evaluation_protocol.get("source_audit_sha256") ==
            sha256(args.source_dir / "independent_audit.json"),
            "Source audit/status/protocol hash mismatch")

    output_hashes = evaluation_manifest.get("output_sha256", {})
    for name, expected_hash in output_hashes.items():
        require(sha256(args.evaluation_dir / name) == expected_hash,
                f"Evaluation output hash mismatch: {name}")
    evaluator_path = Path(__file__).with_name("evaluate_w3_5_transmil_external.py")
    evaluator_hash = sha256(evaluator_path)
    require(evaluation_protocol.get("evaluator_source_sha256") == evaluator_hash,
            "Evaluator source hash mismatch")

    labels_provenance = read_json(args.labels_dir / "label_provenance.json")
    require(labels_provenance.get("target_labels_read_during_inference") is False,
            "Label provenance contradicts inference isolation")
    for record in labels_provenance["label_sets"]:
        require(sha256(args.labels_dir / record["derived_file"]) == record["derived_sha256"],
                f"Derived-label hash mismatch: {record['derived_file']}")

    return {
        "status": "PASS",
        "audit_type": "independent_recomputation_of_source_only_external_metrics_and_hashes",
        "locked_outer_fold_sha256": FOLD_SHA256,
        "source_independent_audit_status": source_audit["status"],
        "inference_target_labels_read": inference_status["target_labels_read"],
        "target_fit_calibration_or_threshold_selection": False,
        "n_external_patient_task_rows_recomputed": len(joined),
        "n_metrics_recomputed": sum(len(record) - 2 for record in recomputed),
        "evaluator_source_sha256": evaluator_hash,
        "inference_prediction_sha256": sha256(args.inference_dir / "predictions.csv"),
        "label_source_hashes": evaluation_protocol["label_source_sha256"],
        "metrics_recomputed": recomputed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--inference-dir", type=Path, required=True)
    parser.add_argument("--evaluation-dir", type=Path, required=True)
    parser.add_argument("--labels-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    require(not args.out.exists(), f"Refusing to overwrite audit output: {args.out}")
    report = audit(args)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temp = args.out.with_suffix(args.out.suffix + ".tmp")
    temp.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")
    temp.replace(args.out)
    print(json.dumps({"status": report["status"], "audit_output": str(args.out),
                      "n_metrics_recomputed": report["n_metrics_recomputed"],
                      "audit_sha256": sha256(args.out)}, indent=2))


if __name__ == "__main__":
    main()
