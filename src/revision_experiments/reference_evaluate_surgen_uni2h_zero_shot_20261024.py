#!/usr/bin/env python3
"""Locked, post-inference evaluation of SurGen UNI2-h zero-shot predictions."""
from __future__ import annotations
import os

import argparse
import hashlib
import json
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

ROOT = Path(os.environ.get("DATA_ROOT", ".")) / "CRC"
EXPERIMENT = ROOT / "experiments/project2_public_encoder_fair_comparison_20261022"
AUDITS = EXPERIMENT / "audits"
RESULTS = EXPERIMENT / "results"
DEFAULT_PREDICTION_DIR = RESULTS / "surgen_official_test_uni2h_inference_20261024"
DEFAULT_LABELS = AUDITS / "surgen_official_test_labels_heldout_20261024.csv"
DEFAULT_CASES = AUDITS / "surgen_official_test_cases_inputs_20261024.csv"
PRELOCK = AUDITS / "surgen_uni2h_test_case_set_prelock_20261024.json"
EVALUATION_LOCK = AUDITS / "surgen_uni2h_evaluation_protocol_prelock_20261024.json"
DEFAULT_OUTPUT_DIR = RESULTS / "surgen_uni2h_external_evaluation_20261024"
EXPECTED_CASE_SET_LOCK_SHA256 = "5ecc063f5cd3826dc780a83995e465381fd743f8472e45a845ba51b2a76df82e"
EXPECTED_EVALUATION_LOCK_SHA256 = "86f0fca91496b2f3e9e4fbd66aa789d77e7dc5beb9da32a799875c3237b7f836"
METRICS = ("AUROC", "AUPRC", "Brier")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def metric_values(y_true: np.ndarray, probability: np.ndarray) -> dict[str, float]:
    return {
        "AUROC": float(roc_auc_score(y_true, probability)),
        "AUPRC": float(average_precision_score(y_true, probability)),
        "Brier": float(brier_score_loss(y_true, probability)),
    }


def bootstrap_cohort(
    y_true: np.ndarray,
    predictions: dict[str, np.ndarray],
    methods: list[str],
    comparisons: list[dict[str, str]],
    n_replicates: int,
    seed: int,
) -> tuple[dict[str, list[float]], list[dict[str, object]]]:
    positive = np.flatnonzero(y_true == 1)
    negative = np.flatnonzero(y_true == 0)
    if not len(positive) or not len(negative):
        raise ValueError("Stratified bootstrap requires both classes")
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {}
    rows: list[dict[str, object]] = []
    for replicate in range(n_replicates):
        sample = np.concatenate([
            rng.choice(positive, size=len(positive), replace=True),
            rng.choice(negative, size=len(negative), replace=True),
        ])
        sampled_metrics = {
            method: metric_values(y_true[sample], predictions[method][sample])
            for method in methods
        }
        for method in methods:
            for metric in METRICS:
                key = f"method|{method}|{metric}"
                value = sampled_metrics[method][metric]
                draws.setdefault(key, []).append(value)
                rows.append({
                    "replicate": replicate,
                    "result_type": "method_metric",
                    "method_a": method,
                    "method_b": "",
                    "metric": metric,
                    "value": value,
                })
        for comparison in comparisons:
            method_a, method_b = comparison["method_a"], comparison["method_b"]
            for metric in METRICS:
                key = f"delta|{method_a}|{method_b}|{metric}"
                value = sampled_metrics[method_a][metric] - sampled_metrics[method_b][metric]
                draws.setdefault(key, []).append(value)
                rows.append({
                    "replicate": replicate,
                    "result_type": "paired_difference",
                    "method_a": method_a,
                    "method_b": method_b,
                    "metric": metric,
                    "value": value,
                })
    return draws, rows


def percentile_interval(values: list[float]) -> tuple[float, float]:
    low, high = np.percentile(np.asarray(values, dtype=np.float64), [2.5, 97.5])
    return float(low), float(high)


def markdown_table(frame: pd.DataFrame) -> str:
    def format_cell(value: object) -> str:
        if isinstance(value, (float, np.floating)):
            return f"{float(value):.4f}"
        return str(value)

    headers = [str(column) for column in frame.columns]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend(
        "| " + " | ".join(format_cell(value) for value in row) + " |"
        for row in frame.itertuples(index=False, name=None)
    )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prediction-dir", type=Path, default=DEFAULT_PREDICTION_DIR)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--case-manifest", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    args = parser.parse_args()

    # Validate all label-free prediction artifacts before opening the held-out labels.
    if not PRELOCK.is_file() or not EVALUATION_LOCK.is_file():
        raise FileNotFoundError("Required pre-inference/evaluation lock is missing")
    prelock = json.loads(PRELOCK.read_text(encoding="utf-8"))
    evaluation_lock = json.loads(EVALUATION_LOCK.read_text(encoding="utf-8"))
    if sha256(PRELOCK) != EXPECTED_CASE_SET_LOCK_SHA256:
        raise ValueError("Case-set prelock hash changed")
    if not EXPECTED_EVALUATION_LOCK_SHA256 or sha256(EVALUATION_LOCK) != EXPECTED_EVALUATION_LOCK_SHA256:
        raise ValueError("Evaluation protocol lock hash changed or is not registered")
    if evaluation_lock.get("status") != "LOCKED_BEFORE_LABEL_EVALUATION":
        raise ValueError("Evaluation protocol is not locked")
    if evaluation_lock.get("case_set_prelock_sha256") != EXPECTED_CASE_SET_LOCK_SHA256:
        raise ValueError("Evaluation lock points to a different case-set prelock")
    if evaluation_lock.get("metrics") != list(METRICS):
        raise ValueError("Evaluation metrics differ from the locked metric set")
    if not args.prediction_dir.is_dir():
        raise FileNotFoundError(args.prediction_dir)
    status_path = args.prediction_dir / "run_status.json"
    summary_path = args.prediction_dir / "summary.json"
    inference_lock_path = args.prediction_dir / "protocol_lock.json"
    ensemble_path = args.prediction_dir / "ensemble_predictions.csv"
    fold_prediction_path = args.prediction_dir / "fold_predictions.csv"
    for path in (status_path, summary_path, inference_lock_path, ensemble_path, fold_prediction_path):
        if not path.is_file():
            raise FileNotFoundError(path)
    run_status = json.loads(status_path.read_text(encoding="utf-8"))
    inference_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    inference_lock = json.loads(inference_lock_path.read_text(encoding="utf-8"))
    expected_complete = evaluation_lock["inference_completion_status"]
    if run_status.get("status") != expected_complete or inference_summary.get("status") != expected_complete:
        raise RuntimeError("Inference is not marked complete; held-out labels remain unopened")
    if run_status.get("labels_loaded") is not False or inference_summary.get("labels_loaded") is not False:
        raise ValueError("Inference artifact violates the no-labels-loaded contract")
    if inference_summary.get("clinical_metrics_computed") is not False:
        raise ValueError("Inference artifact contains unexpected metric computation")
    if inference_lock.get("status") != "LOCKED_BEFORE_INFERENCE" or inference_lock.get("labels_loaded") is not False:
        raise ValueError("Inference protocol lock is invalid")
    if (
        inference_lock.get("training_run") is not False
        or inference_lock.get("fine_tuning") is not False
        or inference_lock.get("external_calibration") is not False
        or inference_lock.get("threshold_selection") != "none"
        or "H&E UNI2-h features only" not in inference_lock.get("test_time_input", "")
    ):
        raise ValueError("Inference protocol includes an unlocked fitting/calibration/input operation")
    if sha256(args.case_manifest) != prelock["input_sha256"]["case_manifest_sha256"]:
        raise ValueError("Official test case manifest hash differs from the case-set prelock")
    expected_prediction_hash = inference_summary["feature_prediction_sha256"]["ensemble_predictions.csv"]
    if sha256(ensemble_path) != expected_prediction_hash:
        raise ValueError("Ensemble prediction hash differs from the completed inference summary")
    if int(inference_summary.get("n_cases_predicted", -1)) != int(evaluation_lock["expected_cases"]):
        raise ValueError("Inference case count differs from the evaluation lock")
    if int(inference_summary.get("n_slides", -1)) != int(evaluation_lock["expected_czi_slides"]):
        raise ValueError("Inference slide count differs from the evaluation lock")
    if int(inference_summary.get("n_ensemble_rows", -1)) != int(evaluation_lock["expected_ensemble_rows"]):
        raise ValueError("Inference ensemble row count differs from the evaluation lock")
    if int(inference_summary.get("n_fold_prediction_rows", -1)) != int(evaluation_lock["expected_fold_prediction_rows"]):
        raise ValueError("Inference fold-prediction row count differs from the evaluation lock")
    if inference_summary.get("methods") != evaluation_lock["methods"]:
        raise ValueError("Inference methods differ from the evaluation lock")
    if args.output_dir.exists():
        raise FileExistsError(f"Refusing to overwrite evaluation output: {args.output_dir}")

    cases = pd.read_csv(args.case_manifest, dtype={"case_id": str, "cohort": str, "endpoint": str})
    required_case_columns = {"case_id", "cohort", "endpoint", "official_split", "n_source_czi_slides"}
    if not required_case_columns.issubset(cases.columns):
        raise ValueError(f"Case manifest lacks columns: {sorted(required_case_columns - set(cases.columns))}")
    if len(cases) != int(evaluation_lock["expected_cases"]) or cases["case_id"].duplicated().any():
        raise ValueError("Locked official-test case manifest has invalid size or duplicate case IDs")
    if not cases["official_split"].eq("test").all():
        raise ValueError("Case manifest includes cases outside the official test split")
    cases["n_source_czi_slides"] = pd.to_numeric(cases["n_source_czi_slides"], errors="raise").astype(int)
    if int(cases["n_source_czi_slides"].sum()) != int(evaluation_lock["expected_czi_slides"]):
        raise ValueError("Case manifest slide count differs from the evaluation lock")
    if set(cases["cohort"]) != set(evaluation_lock["cohorts"]):
        raise ValueError("Case manifest cohorts differ from the evaluation lock")
    if cases.groupby("cohort")["endpoint"].nunique().gt(1).any():
        raise ValueError("Case manifest mixes endpoints within a cohort")
    for cohort, cohort_lock in evaluation_lock["cohorts"].items():
        if int((cases["cohort"] == cohort).sum()) != int(cohort_lock["cases"]):
            raise ValueError(f"Case manifest count differs from the evaluation lock for {cohort}")
    locked_case_ids = inference_lock.get("case_ids", [])
    if (
        len(locked_case_ids) != len(cases)
        or len(set(locked_case_ids)) != len(cases)
        or set(cases["case_id"]) != set(locked_case_ids)
    ):
        raise ValueError("Inference case IDs differ from the locked official-test case set")

    predictions = pd.read_csv(ensemble_path, dtype={"case_id": str, "cohort": str, "model": str})
    required_prediction_columns = {"case_id", "cohort", "model", "probability", "n_slides"}
    if not required_prediction_columns.issubset(predictions.columns):
        raise ValueError(f"Ensemble file lacks columns: {sorted(required_prediction_columns - set(predictions.columns))}")
    methods = list(evaluation_lock["methods"])
    if predictions.duplicated(["case_id", "model"]).any():
        raise ValueError("Duplicate case/model ensemble predictions")
    if set(predictions["case_id"]) != set(cases["case_id"]):
        raise ValueError("Prediction case IDs differ from the locked official-test case set")
    if set(predictions["model"]) != set(methods) or len(predictions) != int(evaluation_lock["expected_ensemble_rows"]):
        raise ValueError("Prediction model keys or row count differ from the evaluation lock")
    predictions["probability"] = pd.to_numeric(predictions["probability"], errors="raise")
    probability = predictions["probability"].to_numpy(dtype=np.float64)
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError("Ensemble predictions contain nonfinite or out-of-range probabilities")
    expected_cohort = cases.set_index("case_id")["cohort"]
    if not predictions["cohort"].eq(predictions["case_id"].map(expected_cohort)).all():
        raise ValueError("Prediction cohort differs from the locked case manifest")
    counts_per_case = predictions.groupby("case_id")["model"].nunique()
    if not counts_per_case.eq(len(methods)).all():
        raise ValueError("Not every locked case has one prediction from each method")
    expected_slides = cases.set_index("case_id")["n_source_czi_slides"]
    predictions["n_slides"] = pd.to_numeric(predictions["n_slides"], errors="raise").astype(int)
    if not predictions["n_slides"].eq(predictions["case_id"].map(expected_slides)).all():
        raise ValueError("Case-level predictions do not aggregate all locked CZI slides")

    # Check the held-out file digest only after all label-free prediction checks pass.
    if sha256(args.labels) != evaluation_lock["heldout_label_file_sha256"]:
        raise ValueError("Held-out label file hash differs from the pre-inference lock")

    if sha256(fold_prediction_path) != inference_summary["feature_prediction_sha256"]["fold_predictions.csv"]:
        raise ValueError("Fold prediction hash differs from the completed inference summary")
    fold_predictions = pd.read_csv(fold_prediction_path, dtype={"case_id": str, "cohort": str, "model": str})
    required_fold_columns = {"case_id", "cohort", "fold", "model", "probability"}
    if not required_fold_columns.issubset(fold_predictions.columns):
        raise ValueError(f"Fold prediction file lacks columns: {sorted(required_fold_columns - set(fold_predictions.columns))}")
    if len(fold_predictions) != int(evaluation_lock["expected_fold_prediction_rows"]):
        raise ValueError("Fold prediction row count differs from the evaluation lock")
    if fold_predictions.duplicated(["case_id", "fold", "model"]).any():
        raise ValueError("Duplicate case/fold/model predictions")
    fold_predictions["fold"] = pd.to_numeric(fold_predictions["fold"], errors="raise").astype(int)
    fold_predictions["probability"] = pd.to_numeric(fold_predictions["probability"], errors="raise")
    if set(fold_predictions["fold"]) != set(range(int(evaluation_lock["expected_folds"]))):
        raise ValueError("Fold predictions do not contain all locked folds")
    fold_count_per_case_method = fold_predictions.groupby(["case_id", "model"])["fold"].nunique()
    if not fold_count_per_case_method.eq(int(evaluation_lock["expected_folds"])).all():
        raise ValueError("Not every case/method has predictions from all locked folds")
    method_count_per_case_fold = fold_predictions.groupby(["case_id", "fold"])["model"].nunique()
    if not method_count_per_case_fold.eq(len(methods)).all():
        raise ValueError("Not every case/fold has predictions from all locked methods")
    fold_probability = fold_predictions["probability"].to_numpy(dtype=np.float64)
    if not np.isfinite(fold_probability).all() or np.any((fold_probability < 0) | (fold_probability > 1)):
        raise ValueError("Fold predictions contain nonfinite or out-of-range probabilities")
    if set(fold_predictions["case_id"]) != set(cases["case_id"]) or set(fold_predictions["model"]) != set(methods):
        raise ValueError("Fold predictions differ from the locked case or method set")
    if not fold_predictions["cohort"].eq(fold_predictions["case_id"].map(expected_cohort)).all():
        raise ValueError("Fold prediction cohort differs from the locked case manifest")
    fold_means = fold_predictions.groupby(["case_id", "cohort", "model"], as_index=False)["probability"].mean()
    mean_check = predictions.merge(
        fold_means, on=["case_id", "cohort", "model"], suffixes=("_ensemble", "_foldmean"), validate="one_to_one"
    )
    if len(mean_check) != len(predictions) or not np.allclose(
        mean_check["probability_ensemble"], mean_check["probability_foldmean"], rtol=0, atol=1e-12
    ):
        raise ValueError("Ensemble probabilities do not equal the locked five-fold arithmetic means")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    labels_loaded = False
    write_json(args.output_dir / "run_status.json", {
        "status": "PREDICTIONS_VALIDATED_LABEL_READ_PENDING",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "labels_loaded": False,
        "n_cases": len(cases),
        "n_ensemble_rows": len(predictions),
    })
    try:
        # This is the first point at which the held-out label file is parsed.
        labels_loaded = True
        labels = pd.read_csv(args.labels, dtype={"case_id": str, "cohort": str, "endpoint": str})
        required_label_columns = {
            "case_id", "cohort", "endpoint", "official_split", "y_true", "positive_label", "negative_label",
        }
        if not required_label_columns.issubset(labels.columns):
            raise ValueError(f"Label file lacks columns: {sorted(required_label_columns - set(labels.columns))}")
        if labels["case_id"].duplicated().any() or len(labels) != len(cases):
            raise ValueError("Held-out labels have invalid row count or duplicate case IDs")
        if not labels["official_split"].eq("test").all() or set(labels["case_id"]) != set(cases["case_id"]):
            raise ValueError("Held-out label IDs/split differ from the locked official-test cases")
        numeric_labels = pd.to_numeric(labels["y_true"], errors="raise")
        if not numeric_labels.isin([0, 1]).all():
            raise ValueError("Held-out labels must be binary 0/1")
        labels["y_true"] = numeric_labels.astype(np.int64)
        case_info = cases[["case_id", "cohort", "endpoint"]].rename(columns={"endpoint": "case_endpoint"})
        joined_labels = labels.merge(case_info, on="case_id", how="left", validate="one_to_one", suffixes=("", "_case"))
        if not joined_labels["cohort"].eq(joined_labels["cohort_case"]).all():
            raise ValueError("Held-out label cohort differs from the locked case manifest")
        if not joined_labels["endpoint"].eq(joined_labels["case_endpoint"]).all():
            raise ValueError("Held-out label endpoint differs from the locked case manifest")

        if sha256(args.labels) != evaluation_lock["heldout_label_file_sha256"]:
            raise ValueError("Held-out label file changed during evaluation")
        pred_wide = predictions.pivot(index="case_id", columns="model", values="probability")
        metric_rows, difference_rows, bootstrap_rows = [], [], []
        comparisons = evaluation_lock["paired_comparisons"]
        rng_seed = int(evaluation_lock["bootstrap"]["seed"])
        n_replicates = int(evaluation_lock["bootstrap"]["replicates"])
        cohort_order = list(evaluation_lock["cohorts"])

        for cohort_index, cohort in enumerate(cohort_order):
            cohort_lock = evaluation_lock["cohorts"][cohort]
            cohort_labels = joined_labels[joined_labels["cohort"] == cohort].sort_values("case_id")
            if len(cohort_labels) != int(cohort_lock["cases"]):
                raise ValueError(f"Unexpected case count for {cohort}")
            n_positive = int(cohort_labels["y_true"].sum())
            if n_positive != int(cohort_lock["positive_cases"]):
                raise ValueError(f"Unexpected positive count for {cohort}")
            if cohort_labels["endpoint"].nunique() != 1:
                raise ValueError(f"Endpoint is not consistent within {cohort}")
            ids = cohort_labels["case_id"].tolist()
            y_true = cohort_labels["y_true"].to_numpy(dtype=np.int64)
            cohort_predictions = {
                method: pred_wide.reindex(ids)[method].to_numpy(dtype=np.float64)
                for method in methods
            }
            if any(not np.isfinite(value).all() for value in cohort_predictions.values()):
                raise ValueError(f"Missing predictions for {cohort}")
            point_estimates = {method: metric_values(y_true, cohort_predictions[method]) for method in methods}
            draws, rows = bootstrap_cohort(
                y_true, cohort_predictions, methods, comparisons, n_replicates, rng_seed
            )
            for row in rows:
                bootstrap_rows.append({"cohort": cohort, **row})
            for method in methods:
                result = {
                    "cohort": cohort,
                    "endpoint": cohort_lock["endpoint"],
                    "method": method,
                    "n_cases": len(cohort_labels),
                    "n_positive": n_positive,
                    "n_negative": len(cohort_labels) - n_positive,
                }
                for metric in METRICS:
                    low, high = percentile_interval(draws[f"method|{method}|{metric}"])
                    result[metric.lower()] = point_estimates[method][metric]
                    result[f"{metric.lower()}_ci_low"] = low
                    result[f"{metric.lower()}_ci_high"] = high
                metric_rows.append(result)
            for comparison in comparisons:
                method_a, method_b = comparison["method_a"], comparison["method_b"]
                for metric in METRICS:
                    delta = point_estimates[method_a][metric] - point_estimates[method_b][metric]
                    low, high = percentile_interval(draws[f"delta|{method_a}|{method_b}|{metric}"])
                    difference_rows.append({
                        "cohort": cohort,
                        "endpoint": cohort_lock["endpoint"],
                        "method_a": method_a,
                        "method_b": method_b,
                        "metric": metric.lower(),
                        "delta_method_a_minus_method_b": delta,
                        "ci_low": low,
                        "ci_high": high,
                        "n_cases": len(cohort_labels),
                        "n_positive": n_positive,
                    })

        metrics_frame = pd.DataFrame(metric_rows)
        differences_frame = pd.DataFrame(difference_rows)
        bootstrap_frame = pd.DataFrame(bootstrap_rows)
        metrics_path = args.output_dir / "metrics.csv"
        differences_path = args.output_dir / "paired_differences.csv"
        bootstrap_path = args.output_dir / "bootstrap_draws.csv"
        metrics_frame.to_csv(metrics_path, index=False)
        differences_frame.to_csv(differences_path, index=False)
        bootstrap_frame.to_csv(bootstrap_path, index=False)
        evaluation_summary = {
            "status": "SURGEN_UNI2H_ZERO_SHOT_EVALUATION_COMPLETE",
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "labels_loaded_after_inference_completion": True,
            "label_file_sha256": sha256(args.labels),
            "prediction_summary_sha256": sha256(summary_path),
            "ensemble_prediction_sha256": sha256(ensemble_path),
            "case_manifest_sha256": sha256(args.case_manifest),
            "case_set_prelock_sha256": sha256(PRELOCK),
            "evaluation_protocol_lock_sha256": sha256(EVALUATION_LOCK),
            "n_cases": len(cases),
            "n_ensemble_rows": len(predictions),
            "methods": methods,
            "cohorts_reported_separately": cohort_order,
            "pooled_metrics_computed": False,
            "thresholds_or_calibration_used": False,
            "bootstrap_replicates_per_cohort": n_replicates,
            "bootstrap_seed_by_cohort": {cohort: rng_seed for cohort in cohort_order},
            "claim_boundary": "Exploratory zero-shot transfer on a historically exposed dataset; T-based case IDs are not a verified hospital-patient crosswalk.",
        }
        write_json(args.output_dir / "summary.json", evaluation_summary)
        (args.output_dir / "summary.md").write_text(
            "# SurGen UNI2-h zero-shot evaluation\n\n"
            "Metrics are reported separately by cohort and endpoint. Confidence intervals use the locked stratified case bootstrap; "
            "paired differences compare R2P-MIL with the shuffled-RNA and WSI-only controls.\n\n"
            + markdown_table(metrics_frame)
            + "\n\n"
            + markdown_table(differences_frame)
            + "\n\nExploratory transfer only; no pooled endpoint, threshold selection, or calibration.\n",
            encoding="utf-8",
        )
        write_json(args.output_dir / "run_status.json", {
            "status": evaluation_summary["status"],
            "finished_at_utc": evaluation_summary["finished_at_utc"],
            "labels_loaded": True,
            "n_cases": len(cases),
        })
        evaluation_summary["output_sha256"] = {
            path.name: sha256(path) for path in (metrics_path, differences_path, bootstrap_path, args.output_dir / "summary.md")
        }
        write_json(args.output_dir / "summary.json", evaluation_summary)
    except Exception:
        write_json(args.output_dir / "run_status.json", {
            "status": "FAILED_LABEL_EVALUATION" if labels_loaded else "FAILED_BEFORE_LABEL_READ",
            "failed_at_utc": datetime.now(timezone.utc).isoformat(),
            "labels_loaded": labels_loaded,
            "traceback": traceback.format_exc(),
        })
        raise


if __name__ == "__main__":
    main()
