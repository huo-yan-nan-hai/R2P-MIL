#!/usr/bin/env python3
"""Locked patient-level evaluation of six frozen SurGen methods."""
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
LEGACY = EXPERIMENT / "results/surgen_official_test_uni2h_zero_shot_20261026_r1"
TANGLE = EXPERIMENT / "results/surgen_official_test_tangle_uni2h_inference_20261026_r1"
ADDITIONAL = ROOT / "results/jbhi_major_revision_20261214/wave1_zero_shot/1B_2_surgen_additional_methods"
OUT_DIR = ROOT / "results/jbhi_major_revision_20261214/wave1_zero_shot/1B_2_surgen_six_method_evaluation_endpoint_fix"
CASE_MANIFEST = AUDITS / "surgen_official_test_cases_inputs_20261024.csv"
LABELS = AUDITS / "surgen_official_test_labels_heldout_20261024.csv"
PRELOCK = AUDITS / "surgen_uni2h_test_case_set_prelock_20261024.json"
OLD_LOCK = AUDITS / "surgen_uni2h_evaluation_protocol_prelock_20261024.json"
EXPECTED_PRELOCK_SHA256 = "5ecc063f5cd3826dc780a83995e465381fd743f8472e45a845ba51b2a76df82e"
EXPECTED_OLD_LOCK_SHA256 = "86f0fca91496b2f3e9e4fbd66aa789d77e7dc5beb9da32a799875c3237b7f836"
EXPECTED_FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
METHODS = ["R2P-MIL", "w/o Pathway", "TANGLE", "ABMIL", "WSI-only", "Shuffled RNA"]
COMPARISONS = [method for method in METHODS if method != "R2P-MIL"]
METRICS = ["AUROC", "AUPRC", "Brier"]
SOURCE_METHODS = {
    "r2p_foldlocal": "R2P-MIL",
    "wsi_only_matched": "WSI-only",
    "shuffled_rna": "Shuffled RNA",
    "tangle_official": "TANGLE",
    "w/o Pathway": "w/o Pathway",
    "ABMIL": "ABMIL",
}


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


def normalize_predictions(frame: pd.DataFrame, source: str, fold: bool) -> pd.DataFrame:
    frame = frame.copy()
    method_column = "method" if "method" in frame.columns else "model"
    required = {"case_id", "cohort", "probability", method_column}
    if fold:
        required.add("fold")
    if not required.issubset(frame.columns):
        raise ValueError(f"{source} prediction columns missing: {sorted(required - set(frame.columns))}")
    frame["method"] = frame[method_column].map(SOURCE_METHODS)
    if frame["method"].isna().any():
        raise ValueError(f"Unrecognized method label in {source}: {sorted(frame.loc[frame['method'].isna(), method_column].astype(str).unique())}")
    frame["probability"] = pd.to_numeric(frame["probability"], errors="raise").astype(float)
    if not np.isfinite(frame["probability"]).all() or not frame["probability"].between(0, 1).all():
        raise ValueError(f"Nonfinite/out-of-range probability in {source}")
    if fold:
        frame["fold"] = pd.to_numeric(frame["fold"], errors="raise").astype(int)
    return frame


def validate_source_artifacts() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, str]]:
    for path in (PRELOCK, OLD_LOCK, CASE_MANIFEST, LABELS):
        if not path.is_file():
            raise FileNotFoundError(path)
    if sha256(PRELOCK) != EXPECTED_PRELOCK_SHA256 or sha256(OLD_LOCK) != EXPECTED_OLD_LOCK_SHA256:
        raise ValueError("Pre-existing case/evaluation lock hash changed")
    prelock = json.loads(PRELOCK.read_text(encoding="utf-8"))
    old_lock = json.loads(OLD_LOCK.read_text(encoding="utf-8"))
    if old_lock.get("status") != "LOCKED_BEFORE_LABEL_EVALUATION":
        raise ValueError("Original SurGen evaluation lock is invalid")
    if old_lock.get("heldout_label_file_sha256") != "e5d95e73df94d786c9e0ca5cbaf7eb722542753197769729c68766416f6235c6":
        raise ValueError("Held-out label digest does not match the pre-inference lock")
    cases = pd.read_csv(CASE_MANIFEST, dtype={"case_id": str, "cohort": str, "endpoint": str})
    required_case = {"case_id", "cohort", "endpoint", "official_split", "n_source_czi_slides"}
    if not required_case.issubset(cases.columns):
        raise ValueError(f"Case manifest lacks {sorted(required_case - set(cases.columns))}")
    if len(cases) != 165 or cases["case_id"].duplicated().any() or not cases["official_split"].eq("test").all():
        raise ValueError("Locked case manifest has invalid coverage/split")
    if sha256(CASE_MANIFEST) != prelock["input_sha256"]["case_manifest_sha256"]:
        raise ValueError("Case manifest hash differs from the case-set prelock")
    if set(cases["cohort"]) != {"SR1482", "SR386"}:
        raise ValueError("Unexpected SurGen cohort set")
    cases["n_source_czi_slides"] = pd.to_numeric(cases["n_source_czi_slides"], errors="raise").astype(int)
    if int(cases["n_source_czi_slides"].sum()) != 202:
        raise ValueError("Expected 202 CZI slides")
    cohort_expected = {"SR1482": (81, 9), "SR386": (84, 6)}
    for cohort, (n_cases, n_positive) in cohort_expected.items():
        if int((cases["cohort"] == cohort).sum()) != n_cases:
            raise ValueError(f"Unexpected case count for {cohort}")

    source_files: dict[str, str] = {}
    ensemble_parts, fold_parts = [], []

    legacy_status = json.loads((LEGACY / "run_status.json").read_text(encoding="utf-8"))
    legacy_summary = json.loads((LEGACY / "summary.json").read_text(encoding="utf-8"))
    legacy_lock_path = LEGACY / "protocol_lock.json"
    if legacy_status.get("status") != old_lock["inference_completion_status"] or legacy_summary.get("status") != old_lock["inference_completion_status"]:
        raise ValueError("Legacy R2P/WSI/Shuffled inference is not complete")
    if legacy_status.get("labels_loaded") is not False or legacy_summary.get("labels_loaded") is not False:
        raise ValueError("Legacy inference artifact violates the label-free contract")
    legacy_lock = json.loads(legacy_lock_path.read_text(encoding="utf-8"))
    if legacy_lock.get("status") != "LOCKED_BEFORE_INFERENCE" or legacy_lock.get("labels_loaded") is not False:
        raise ValueError("Legacy inference lock is invalid")
    if legacy_lock.get("training_run") is not False or legacy_lock.get("fine_tuning") is not False or legacy_lock.get("threshold_selection") != "none":
        raise ValueError("Legacy protocol includes target adaptation")
    for name in ("ensemble_predictions.csv", "fold_predictions.csv", "protocol_lock.json"):
        path = LEGACY / name
        actual = sha256(path)
        expected = legacy_summary["feature_prediction_sha256"].get(name)
        if actual != expected:
            raise ValueError(f"Legacy source hash mismatch: {name}")
        source_files[f"legacy/{name}"] = actual
    legacy_ensemble = normalize_predictions(pd.read_csv(LEGACY / "ensemble_predictions.csv", dtype={"case_id": str, "cohort": str}), "legacy ensemble", False)
    legacy_fold = normalize_predictions(pd.read_csv(LEGACY / "fold_predictions.csv", dtype={"case_id": str, "cohort": str}), "legacy folds", True)
    if set(legacy_ensemble["method"]) != {"R2P-MIL", "WSI-only", "Shuffled RNA"}:
        raise ValueError("Legacy ensemble method set differs from the three frozen controls")
    ensemble_parts.append(legacy_ensemble[["case_id", "cohort", "method", "probability"]])
    fold_parts.append(legacy_fold[["case_id", "cohort", "fold", "method", "probability"]])

    tangle_status_path = TANGLE / "run_status.json"
    tangle_ensemble_path = TANGLE / "ensemble_predictions.csv"
    tangle_fold_path = TANGLE / "fold_predictions.csv"
    tangle_lock_path = TANGLE / "protocol_lock.json"
    tangle_status = json.loads(tangle_status_path.read_text(encoding="utf-8"))
    tangle_lock = json.loads(tangle_lock_path.read_text(encoding="utf-8"))
    if tangle_status.get("status") != "SURGEN_TANGLE_UNI2H_ZERO_SHOT_INFERENCE_COMPLETE_NO_LABELS" or tangle_status.get("labels_loaded") is not False:
        raise ValueError("TANGLE inference is incomplete or has accessed labels")
    tangle_hashes = {
        tangle_ensemble_path.name: tangle_status.get("ensemble_predictions_sha256"),
        tangle_fold_path.name: tangle_status.get("fold_predictions_sha256"),
        tangle_lock_path.name: tangle_status.get("protocol_lock_sha256"),
    }
    if (
        tangle_lock.get("training_run") is not False
        or tangle_lock.get("threshold_selection") != "none"
        or "no RNA or outcome labels loaded" not in tangle_lock.get("test_time_input", "")
        or set(tangle_lock.get("case_ids", [])) != set(cases["case_id"])
        or tangle_lock.get("tangle_official_commit") != "266a756a2574e18baab0b56a6809b5b274d48f14"
    ):
        raise ValueError("TANGLE label-free inference lock is invalid")
    for name, expected in tangle_hashes.items():
        path = TANGLE / name
        actual = sha256(path)
        if not expected or actual != expected:
            raise ValueError(f"TANGLE source hash mismatch: {name}")
        source_files[f"tangle/{name}"] = actual
    tangle_ensemble = normalize_predictions(pd.read_csv(tangle_ensemble_path, dtype={"case_id": str, "cohort": str}), "TANGLE ensemble", False)
    tangle_fold = normalize_predictions(pd.read_csv(tangle_fold_path, dtype={"case_id": str, "cohort": str}), "TANGLE folds", True)
    if set(tangle_ensemble["method"]) != {"TANGLE"}:
        raise ValueError("TANGLE ensemble contains unexpected methods")
    ensemble_parts.append(tangle_ensemble[["case_id", "cohort", "method", "probability"]])
    fold_parts.append(tangle_fold[["case_id", "cohort", "fold", "method", "probability"]])

    additional_status = json.loads((ADDITIONAL / "run_status.json").read_text(encoding="utf-8"))
    additional_summary = json.loads((ADDITIONAL / "summary.json").read_text(encoding="utf-8"))
    additional_protocol_path = ADDITIONAL / "protocol.json"
    additional_ensemble_path = ADDITIONAL / "predictions.csv"
    additional_fold_path = ADDITIONAL / "fold_predictions.csv"
    if additional_status.get("status") != additional_summary.get("status") or additional_summary.get("status") != "SURGEN_TWO_METHOD_ZERO_SHOT_INFERENCE_COMPLETE_NO_LABELS":
        raise ValueError("Additional-method inference is incomplete")
    if additional_status.get("labels_loaded") is not False or additional_summary.get("labels_loaded") is not False:
        raise ValueError("Additional-method inference violates the label-free contract")
    additional_protocol = json.loads(additional_protocol_path.read_text(encoding="utf-8"))
    if additional_protocol.get("status") != "LOCKED_BEFORE_INFERENCE" or additional_protocol.get("target_labels_read") is not False:
        raise ValueError("Additional-method inference protocol is invalid")
    if additional_protocol.get("outer_fold_sha256") != EXPECTED_FOLD_SHA256 or additional_protocol.get("target_fitting") is not False:
        raise ValueError("Additional-method inference used a different source protocol")
    for name, path in (("predictions.csv", additional_ensemble_path), ("fold_predictions.csv", additional_fold_path), ("protocol.json", additional_protocol_path)):
        expected = additional_summary["feature_hashes"].get(name)
        actual = sha256(path)
        if actual != expected:
            raise ValueError(f"Additional-method source hash mismatch: {name}")
        source_files[f"additional/{name}"] = actual
    additional_ensemble = normalize_predictions(pd.read_csv(additional_ensemble_path, dtype={"case_id": str, "cohort": str}), "additional ensemble", False)
    additional_fold = normalize_predictions(pd.read_csv(additional_fold_path, dtype={"case_id": str, "cohort": str}), "additional folds", True)
    if set(additional_ensemble["method"]) != {"w/o Pathway", "ABMIL"}:
        raise ValueError("Additional-method ensemble does not contain exactly the two requested methods")
    ensemble_parts.append(additional_ensemble[["case_id", "cohort", "method", "probability"]])
    fold_parts.append(additional_fold[["case_id", "cohort", "fold", "method", "probability"]])

    ensemble = pd.concat(ensemble_parts, ignore_index=True)
    folds = pd.concat(fold_parts, ignore_index=True)
    case_ids = set(cases["case_id"])
    if len(ensemble) != 165 * 6 or ensemble.duplicated(["case_id", "method"]).any():
        raise ValueError("Six-method ensemble must contain exactly 990 unique patient-method rows")
    if set(ensemble["case_id"]) != case_ids or set(ensemble["method"]) != set(METHODS):
        raise ValueError("Six-method ensemble differs from the locked case/method set")
    if not ensemble["cohort"].eq(ensemble["case_id"].map(cases.set_index("case_id")["cohort"])).all():
        raise ValueError("A prediction cohort conflicts with the case manifest")
    if len(folds) != 165 * 6 * 5 or folds.duplicated(["case_id", "fold", "method"]).any():
        raise ValueError("Six-method fold table must contain exactly 4,950 unique patient-fold-method rows")
    if set(folds["case_id"]) != case_ids or set(folds["method"]) != set(METHODS) or set(folds["fold"]) != set(range(5)):
        raise ValueError("Fold predictions differ from the locked case/method/fold set")
    if not folds["cohort"].eq(folds["case_id"].map(cases.set_index("case_id")["cohort"])).all():
        raise ValueError("A fold prediction cohort conflicts with the case manifest")
    averaged = folds.groupby(["case_id", "cohort", "method"], as_index=False)["probability"].mean()
    check = ensemble.merge(averaged, on=["case_id", "cohort", "method"], suffixes=("_patient", "_fold"), validate="one_to_one")
    if len(check) != 990 or not np.allclose(check["probability_patient"], check["probability_fold"], rtol=0, atol=1e-12):
        raise ValueError("Patient predictions do not equal the arithmetic mean of five fold predictions")
    source_files.update({
        "case_manifest": sha256(CASE_MANIFEST),
        "case_set_prelock": sha256(PRELOCK),
        "original_evaluation_lock": sha256(OLD_LOCK),
    })
    return cases, ensemble, folds, source_files


def stratified_bootstrap(y: np.ndarray, probs: dict[str, np.ndarray], n_replicates: int, seed: int):
    positive = np.flatnonzero(y == 1)
    negative = np.flatnonzero(y == 0)
    if not len(positive) or not len(negative):
        raise ValueError("Each cohort bootstrap requires both outcome classes")
    rng = np.random.default_rng(seed)
    draws: dict[str, list[float]] = {}
    rows: list[dict[str, object]] = []
    for replicate in range(n_replicates):
        sample = np.concatenate([
            rng.choice(positive, size=len(positive), replace=True),
            rng.choice(negative, size=len(negative), replace=True),
        ])
        values = {method: metric_values(y[sample], probs[method][sample]) for method in METHODS}
        for method in METHODS:
            for metric in METRICS:
                value = values[method][metric]
                key = f"metric|{method}|{metric}"
                draws.setdefault(key, []).append(value)
                rows.append({"replicate": replicate, "result_type": "method_metric", "method_a": method,
                             "method_b": "", "metric": metric, "value": value})
        for method in COMPARISONS:
            for metric in METRICS:
                value = values["R2P-MIL"][metric] - values[method][metric]
                key = f"delta|R2P-MIL|{method}|{metric}"
                draws.setdefault(key, []).append(value)
                rows.append({"replicate": replicate, "result_type": "paired_difference", "method_a": "R2P-MIL",
                             "method_b": method, "metric": metric, "value": value})
    return draws, rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", action="store_true", help="Validate frozen prediction artifacts without opening labels or creating outputs")
    args = parser.parse_args()
    if OUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite evaluation output: {OUT_DIR}")
    cases, ensemble, folds, source_files = validate_source_artifacts()
    if args.preflight_only:
        print(json.dumps({
            "status": "SIX_METHOD_PREDICTION_PREFLIGHT_PASS",
            "n_cases": len(cases), "n_methods": len(METHODS),
            "n_ensemble_rows": len(ensemble), "n_fold_rows": len(folds),
            "methods": METHODS, "source_artifact_sha256": source_files,
            "labels_opened": False,
        }, indent=2), flush=True)
        return
    old_lock = json.loads(OLD_LOCK.read_text(encoding="utf-8"))
    protocol = {
        "status": "LOCKED_BEFORE_LABEL_EVALUATION",
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "analysis": "six-method patient-level zero-shot external evaluation; each cohort/endpoint reported separately",
        "methods": METHODS,
        "patient_prediction_aggregation": "arithmetic mean of five source-fold sigmoid probabilities",
        "metrics": METRICS,
        "paired_comparisons": [{"method_a": "R2P-MIL", "method_b": method, "delta": "method_a_minus_method_b"} for method in COMPARISONS],
        "bootstrap": {"unit": "case_id", "stratification": "positive and negative cases sampled independently with replacement",
                      "replicates": 5000, "seed": 20261024, "confidence_interval": "percentile 95%"},
        "cohorts": old_lock["cohorts"],
        "expected_cases": 165, "expected_czi_slides": 202, "expected_methods": 6,
        "expected_ensemble_rows": 990, "expected_fold_rows": 4950, "expected_folds": 5,
        "fold_sha256": EXPECTED_FOLD_SHA256,
        "source_artifact_sha256": source_files,
        "heldout_label_sha256_expected_from_prelock": old_lock["heldout_label_file_sha256"],
        "target_fitting": False, "target_fine_tuning": False, "target_calibration": False,
        "threshold_selection": "none", "cross-cohort pooling": False,
        "labels_opened_after": "all six frozen prediction sets, hashes, patient coverage, and fold-mean aggregation have been validated and this protocol is written",
        "claim_boundary": "SurGen is historically exposed in prior CRC-DSP work; interpret as exploratory external transfer, not untouched independent confirmation. T-based case IDs are not a verified patient crosswalk.",
    }
    OUT_DIR.mkdir(parents=True, exist_ok=False)
    protocol_path = OUT_DIR / "protocol.json"
    write_json(protocol_path, protocol)
    write_json(OUT_DIR / "run_status.json", {
        "status": "PREDICTIONS_VALIDATED_LABEL_READ_PENDING",
        "updated_at_utc": datetime.now(timezone.utc).isoformat(), "labels_loaded": False,
        "n_cases": len(cases), "n_ensemble_rows": len(ensemble), "n_fold_rows": len(folds),
        "protocol_sha256": sha256(protocol_path),
    })
    ensemble.to_csv(OUT_DIR / "predictions.csv", index=False, float_format="%.12g")
    folds.to_csv(OUT_DIR / "fold_predictions.csv", index=False, float_format="%.12g")

    labels_loaded = False
    try:
        if sha256(LABELS) != protocol["heldout_label_sha256_expected_from_prelock"]:
            raise ValueError("Held-out label digest differs from the original pre-inference lock")
        labels_loaded = True
        labels = pd.read_csv(LABELS, dtype={"case_id": str, "cohort": str, "endpoint": str})
        required_label = {"case_id", "cohort", "endpoint", "official_split", "y_true"}
        if not required_label.issubset(labels.columns):
            raise ValueError(f"Label file lacks {sorted(required_label - set(labels.columns))}")
        if len(labels) != 165 or labels["case_id"].duplicated().any() or set(labels["case_id"]) != set(cases["case_id"]):
            raise ValueError("Held-out label rows do not match the locked 165-case set")
        if not labels["official_split"].eq("test").all():
            raise ValueError("Held-out labels include a non-test case")
        labels["y_true"] = pd.to_numeric(labels["y_true"], errors="raise").astype(int)
        if not labels["y_true"].isin([0, 1]).all():
            raise ValueError("Held-out outcome is not binary")
        label_join = labels.merge(cases[["case_id", "cohort", "endpoint"]], on="case_id", suffixes=("", "_manifest"), validate="one_to_one")
        if not label_join["cohort"].eq(label_join["cohort_manifest"]).all() or not label_join["endpoint"].eq(label_join["endpoint_manifest"]).all():
            raise ValueError("Label cohort/endpoint does not match the case manifest")
        if sha256(LABELS) != protocol["heldout_label_sha256_expected_from_prelock"]:
            raise ValueError("Held-out label file changed during evaluation")

        pred_wide = ensemble.pivot(index="case_id", columns="method", values="probability")
        metric_rows, diff_rows, bootstrap_rows = [], [], []
        cohort_order = ["SR1482", "SR386"]
        for cohort in cohort_order:
            cohort_lock = protocol["cohorts"][cohort]
            cohort_labels = label_join[label_join["cohort"] == cohort].sort_values("case_id")
            n_positive = int(cohort_labels["y_true"].sum())
            if len(cohort_labels) != int(cohort_lock["cases"]) or n_positive != int(cohort_lock["positive_cases"]):
                raise ValueError(f"Locked cohort counts mismatch for {cohort}")
            if cohort_labels["endpoint"].nunique() != 1:
                raise ValueError(f"Mixed source endpoints within {cohort}")
            ids = cohort_labels["case_id"].tolist()
            y = cohort_labels["y_true"].to_numpy(dtype=np.int64)
            probs = {method: pred_wide.reindex(ids)[method].to_numpy(dtype=np.float64) for method in METHODS}
            point = {method: metric_values(y, probs[method]) for method in METHODS}
            draws, rows = stratified_bootstrap(y, probs, int(protocol["bootstrap"]["replicates"]), int(protocol["bootstrap"]["seed"]))
            bootstrap_rows.extend({"cohort": cohort, **row} for row in rows)
            for method in METHODS:
                row = {"cohort": cohort, "endpoint": cohort_lock["endpoint"], "method": method,
                       "n_cases": len(y), "n_positive": n_positive, "n_negative": len(y)-n_positive}
                for metric in METRICS:
                    ci = np.percentile(np.asarray(draws[f"metric|{method}|{metric}"]), [2.5, 97.5])
                    row[metric.lower()] = point[method][metric]
                    row[f"{metric.lower()}_ci_low"] = float(ci[0])
                    row[f"{metric.lower()}_ci_high"] = float(ci[1])
                metric_rows.append(row)
            for method in COMPARISONS:
                for metric in METRICS:
                    delta = point["R2P-MIL"][metric] - point[method][metric]
                    ci = np.percentile(np.asarray(draws[f"delta|R2P-MIL|{method}|{metric}"]), [2.5, 97.5])
                    diff_rows.append({"cohort": cohort, "endpoint": cohort_lock["endpoint"],
                                      "method_a": "R2P-MIL", "method_b": method, "metric": metric.lower(),
                                      "delta_method_a_minus_method_b": delta, "ci_low": float(ci[0]),
                                      "ci_high": float(ci[1]), "n_cases": len(y), "n_positive": n_positive})

        metrics = pd.DataFrame(metric_rows)
        differences = pd.DataFrame(diff_rows)
        metrics.to_csv(OUT_DIR / "metrics.csv", index=False)
        differences.to_csv(OUT_DIR / "paired_differences.csv", index=False)
        pd.DataFrame(bootstrap_rows).to_csv(OUT_DIR / "bootstrap_draws.csv", index=False)
        summary = {
            "status": "SURGEN_SIX_METHOD_ZERO_SHOT_EVALUATION_COMPLETE",
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "labels_loaded_after_frozen_prediction_validation": True,
            "label_file_sha256": sha256(LABELS), "protocol_sha256": sha256(protocol_path),
            "n_cases": len(cases), "n_ensemble_rows": len(ensemble), "n_fold_prediction_rows": len(folds),
            "methods": METHODS, "cohorts_reported_separately": cohort_order,
            "pooled_cohort_metrics": False, "target_fitting_or_calibration": False,
            "bootstrap_replicates_per_cohort": protocol["bootstrap"]["replicates"],
            "bootstrap_seed_per_cohort": protocol["bootstrap"]["seed"],
            "source_artifact_sha256": source_files,
            "claim_boundary": protocol["claim_boundary"],
            "metrics_sha256": sha256(OUT_DIR / "metrics.csv"),
            "paired_differences_sha256": sha256(OUT_DIR / "paired_differences.csv"),
            "predictions_sha256": sha256(OUT_DIR / "predictions.csv"),
            "fold_predictions_sha256": sha256(OUT_DIR / "fold_predictions.csv"),
        }
        write_json(OUT_DIR / "summary.json", summary)
        write_json(OUT_DIR / "run_status.json", {
            "status": summary["status"], "finished_at_utc": summary["finished_at_utc"],
            "labels_loaded": True, "n_cases": len(cases), "n_metrics_rows": len(metrics),
            "n_paired_difference_rows": len(differences), "protocol_sha256": sha256(protocol_path),
        })
        print(json.dumps({"status": summary["status"], "n_cases": len(cases),
                          "metrics_rows": len(metrics), "paired_difference_rows": len(differences),
                          "methods": METHODS}, indent=2), flush=True)
    except Exception:
        write_json(OUT_DIR / "run_status.json", {
            "status": "FAILED_LABEL_EVALUATION" if labels_loaded else "FAILED_BEFORE_LABEL_READ",
            "failed_at_utc": datetime.now(timezone.utc).isoformat(), "labels_loaded": labels_loaded,
            "traceback": traceback.format_exc(),
        })
        raise


if __name__ == "__main__":
    main()
