#!/usr/bin/env python3
"""Independent audit of W3-1 label-blind external predictions and evaluation."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

REVISION = Path(__file__).resolve().parents[1]
DRAFT = REVISION.parent
EVIDENCE = DRAFT / "evidence"
DEFAULT_INFERENCE = REVISION / "wave3" / "W3_1" / "external_zero_shot_20261215_attempt1"
DEFAULT_EVALUATION = REVISION / "wave3" / "W3_1" / "external_evaluation_20261216_attempt1"
SOURCE_DIRS = {
    "flat_abmil_r2p_global": REVISION / "wave3" / "W3_1" / "flat_abmil_r2p_global_20261215_attempt2",
    "r2p_hier_tangle_schedule": REVISION / "wave3" / "W3_1" / "r2p_hier_tangle_schedule_20261215_attempt1",
}
LABEL_PATHS = {
    "cptac_msi": EVIDENCE / "cptac_binary_comparator_eval_20261013" / "predictions_patient_average.csv",
    "cptac_tmb": EVIDENCE / "patient_reference" / "cptac_patient_labels.csv",
    "paip_msi": REVISION / "wave1_zero_shot" / "1B_1_paip2020_msi" / "labels_joined_predictions.csv",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def assert_close(actual: float, expected: float, key: str) -> None:
    if not np.isclose(float(actual), float(expected), rtol=1e-9, atol=1e-10):
        raise RuntimeError(f"Metric mismatch for {key}: {actual} != {expected}")


def threshold_at_sensitivity(y: np.ndarray, score: np.ndarray, minimum: float = 0.95) -> float:
    candidates = np.unique(score)
    eligible = [float(value) for value in candidates if np.mean(score[y == 1] >= value) >= minimum]
    if not eligible:
        raise RuntimeError("No threshold reaches the requested sensitivity")
    return max(eligible)


def operating_metrics(y: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    pred = score >= threshold
    tp = int(np.sum((y == 1) & pred))
    fp = int(np.sum((y == 0) & pred))
    tn = int(np.sum((y == 0) & ~pred))
    fn = int(np.sum((y == 1) & ~pred))
    return {
        "sensitivity": tp / (tp + fn),
        "specificity": tn / (tn + fp),
        "npv": tn / (tn + fn) if tn + fn else None,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def read_labels() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    cptac_msi = pd.read_csv(LABEL_PATHS["cptac_msi"], dtype={"patient_id": str})
    cptac_msi = cptac_msi.loc[cptac_msi.task.eq("msi_mantis"), ["patient_id", "y_true"]].drop_duplicates()
    if cptac_msi.patient_id.duplicated().any() or cptac_msi.y_true.isna().any() or len(cptac_msi) != 105:
        raise RuntimeError("CPTAC MSI reference is not 105 unique labeled patients")
    cptac_msi = cptac_msi.rename(columns={"y_true": "truth"})

    paip_msi = pd.read_csv(LABEL_PATHS["paip_msi"], dtype={"case_id": str})
    paip_msi = paip_msi[["case_id", "y_true"]].drop_duplicates()
    if paip_msi.case_id.duplicated().any() or paip_msi.y_true.isna().any() or len(paip_msi) != 47:
        raise RuntimeError("PAIP MSI reference is not 47 unique labeled cases")
    paip_msi = paip_msi.rename(columns={"y_true": "truth"})

    cptac_tmb = pd.read_csv(LABEL_PATHS["cptac_tmb"], dtype={"case_id": str})[["case_id", "tmb_continuous"]]
    cptac_tmb = cptac_tmb.rename(columns={"case_id": "patient_id"})
    if cptac_tmb.patient_id.duplicated().any() or cptac_tmb.tmb_continuous.isna().any() or len(cptac_tmb) != 106:
        raise RuntimeError("CPTAC continuous-TMB reference is not 106 unique patients")
    return cptac_msi, paip_msi, cptac_tmb


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--inference-dir", type=Path, default=DEFAULT_INFERENCE)
    parser.add_argument("--evaluation-dir", type=Path, default=DEFAULT_EVALUATION)
    parser.add_argument("--audit-name", default="independent_external_audit_attempt2.json")
    args = parser.parse_args()
    if Path(args.audit_name).name != args.audit_name:
        raise ValueError("--audit-name must be a filename, not a path")
    report_path = args.evaluation_dir / args.audit_name
    if report_path.exists():
        raise FileExistsError(f"Refusing to overwrite audit report: {report_path}")

    inf_status = json.loads((args.inference_dir / "run_status.json").read_text(encoding="utf-8"))
    inf_summary = json.loads((args.inference_dir / "summary.json").read_text(encoding="utf-8"))
    inf_protocol = json.loads((args.inference_dir / "protocol.json").read_text(encoding="utf-8"))
    if inf_status.get("status") != "W3_1_EXTERNAL_LABEL_FREE_INFERENCE_COMPLETE":
        raise RuntimeError("Label-blind external inference is not complete")
    for key in ("target_labels_read", "target_fit", "target_finetuning", "target_calibration", "target_threshold_selection"):
        if inf_summary.get(key, inf_protocol.get(key)) is not False:
            raise RuntimeError(f"External inference violated label-free boundary: {key}")

    inference_predictions_path = args.inference_dir / "predictions.csv"
    inference_predictions_sha = sha256(inference_predictions_path)
    if inf_summary.get("output_sha256", {}).get("predictions.csv") != inference_predictions_sha:
        raise RuntimeError("External patient-prediction hash differs from inference summary")
    pred = pd.read_csv(inference_predictions_path, dtype={"case_id": str})
    required = {"cohort", "arm", "task", "case_id", "prediction", "n_source_folds"}
    if not required.issubset(pred.columns) or pred.duplicated(["cohort", "arm", "task", "case_id"]).any():
        raise RuntimeError("Invalid external patient-prediction table")
    if not pred.n_source_folds.eq(5).all() or not np.isfinite(pred.prediction).all() or len(pred) != 518:
        raise RuntimeError("External predictions lack five-fold averages or exact patient coverage")

    feature_manifest = pd.read_csv(args.inference_dir / "feature_manifest.csv", dtype={"case_id": str, "patient_id": str})
    cptac_map = feature_manifest.loc[feature_manifest.cohort.eq("CPTAC-COAD"), ["case_id", "patient_id"]]
    if len(cptac_map) != 106 or cptac_map.case_id.duplicated().any() or cptac_map.patient_id.duplicated().any():
        raise RuntimeError("CPTAC case-to-patient map is not one-to-one")
    pred = pred.merge(cptac_map, on="case_id", how="left", validate="many_to_one")
    pred.loc[pred.cohort.eq("PAIP-2020"), "patient_id"] = pred.loc[pred.cohort.eq("PAIP-2020"), "case_id"]
    if pred.loc[pred.cohort.eq("CPTAC-COAD"), "patient_id"].isna().any():
        raise RuntimeError("CPTAC UUIDs do not map to patient IDs")

    cptac_msi, paip_msi, cptac_tmb = read_labels()
    metrics = pd.read_csv(args.evaluation_dir / "metrics.csv")
    evaluation = pd.read_csv(args.evaluation_dir / "evaluation_predictions.csv", dtype={"case_id": str, "patient_id": str})
    if len(metrics) != 6 or len(evaluation) != 516:
        raise RuntimeError("Unexpected external evaluation row counts")
    if evaluation.duplicated(["cohort", "arm", "task", "case_id"]).any():
        raise RuntimeError("Duplicate patient rows in external evaluation artifact")

    verified_evaluation_rows = 0
    for cohort, labels, join_key in (("CPTAC-COAD", cptac_msi, "patient_id"), ("PAIP-2020", paip_msi, "case_id")):
        for arm in SOURCE_DIRS:
            expected = pred.loc[
                pred.cohort.eq(cohort) & pred.arm.eq(arm) & pred.task.eq("msi_mantis"),
                ["cohort", "arm", "task", "case_id", "patient_id", "prediction", "n_source_folds"],
            ].merge(labels[[join_key, "truth"]], on=join_key, how="inner", validate="one_to_one")
            observed = evaluation.loc[
                evaluation.cohort.eq(cohort) & evaluation.arm.eq(arm) & evaluation.task.eq("msi_mantis")
            ].set_index("case_id").sort_index()
            expected = expected.set_index("case_id").sort_index()
            if len(expected) != len(observed) or not expected.index.equals(observed.index):
                raise RuntimeError(f"Evaluation row-level case roster mismatch: {cohort}/{arm}/MSI")
            if not expected.patient_id.astype(str).equals(observed.patient_id.astype(str)):
                raise RuntimeError(f"Evaluation patient IDs differ: {cohort}/{arm}/MSI")
            if not expected.truth.astype(int).equals(observed.truth.astype(int)):
                raise RuntimeError(f"Evaluation MSI labels differ: {cohort}/{arm}")
            if not np.allclose(expected.prediction.to_numpy(float), observed.prediction.to_numpy(float), rtol=1e-10, atol=1e-10):
                raise RuntimeError(f"Evaluation MSI predictions differ: {cohort}/{arm}")
            if not expected.n_source_folds.astype(int).equals(observed.n_source_folds.astype(int)):
                raise RuntimeError(f"Evaluation fold counts differ: {cohort}/{arm}/MSI")
            verified_evaluation_rows += len(expected)

    for arm in SOURCE_DIRS:
        expected = pred.loc[
            pred.cohort.eq("CPTAC-COAD") & pred.arm.eq(arm) & pred.task.eq("tmb_continuous"),
            ["cohort", "arm", "task", "case_id", "patient_id", "prediction", "n_source_folds"],
        ].merge(cptac_tmb, on="patient_id", how="inner", validate="one_to_one")
        observed = evaluation.loc[
            evaluation.cohort.eq("CPTAC-COAD") & evaluation.arm.eq(arm) & evaluation.task.eq("tmb_continuous")
        ].set_index("case_id").sort_index()
        expected = expected.set_index("case_id").sort_index()
        if len(expected) != 106 or len(observed) != len(expected) or not expected.index.equals(observed.index):
            raise RuntimeError(f"Evaluation row-level case roster mismatch: CPTAC-COAD/{arm}/TMB")
        if not expected.patient_id.astype(str).equals(observed.patient_id.astype(str)):
            raise RuntimeError(f"Evaluation patient IDs differ: CPTAC-COAD/{arm}/TMB")
        if not np.allclose(expected.tmb_continuous.to_numpy(float), observed.tmb_continuous.to_numpy(float), rtol=0, atol=1e-11):
            raise RuntimeError(f"Evaluation TMB labels differ: CPTAC-COAD/{arm}")
        if not np.allclose(expected.prediction.to_numpy(float), observed.prediction.to_numpy(float), rtol=1e-10, atol=1e-10):
            raise RuntimeError(f"Evaluation TMB predictions differ: CPTAC-COAD/{arm}")
        if not expected.n_source_folds.astype(int).equals(observed.n_source_folds.astype(int)):
            raise RuntimeError(f"Evaluation fold counts differ: CPTAC-COAD/{arm}/TMB")
        verified_evaluation_rows += len(expected)
    if verified_evaluation_rows != len(evaluation):
        raise RuntimeError(f"Not all evaluation rows were independently reconciled: {verified_evaluation_rows}")

    source_thresholds = {}
    threshold_records = {}
    recomputed = []
    for arm, source_dir in SOURCE_DIRS.items():
        source_status = json.loads((source_dir / "run_status.json").read_text(encoding="utf-8"))
        source_audit = json.loads((source_dir / "integrity_audit.json").read_text(encoding="utf-8"))
        if source_status.get("status") != "completed" or source_audit.get("status") != "W3_1_OUTPUT_AUDIT_PASS":
            raise RuntimeError(f"Source arm is not completed/audited: {arm}")
        source_path = source_dir / "predictions.csv"
        if source_audit.get("artifact_sha256", {}).get("predictions.csv") != sha256(source_path):
            raise RuntimeError(f"Source OOF prediction hash mismatch: {arm}")
        source = pd.read_csv(source_path, dtype={"case_id": str})
        source = source.loc[source.task.eq("msi_mantis")]
        if len(source) != 328 or source.case_id.duplicated().any():
            raise RuntimeError(f"Source MSI OOF roster mismatch: {arm}")
        y_source = source.y_true.to_numpy(dtype=int)
        s_source = source.score.to_numpy(dtype=float)
        if set(np.unique(y_source)) != {0, 1} or not np.isfinite(s_source).all():
            raise RuntimeError(f"Invalid source MSI OOF values: {arm}")
        threshold = threshold_at_sensitivity(y_source, s_source)
        source_thresholds[arm] = threshold
        threshold_records[arm] = {
            "threshold": threshold,
            "n_source_oof": len(source),
            "source_sensitivity": float(np.mean(s_source[y_source == 1] >= threshold)),
            "source_specificity": float(np.mean(s_source[y_source == 0] < threshold)),
            "source_prediction_sha256": sha256(source_path),
        }

    def check_metric(key: tuple[str, str, str], column: str, expected: float | int | None) -> None:
        row = metrics.loc[(metrics.cohort == key[0]) & (metrics.arm == key[1]) & (metrics.task == key[2])]
        if len(row) != 1:
            raise RuntimeError(f"Expected one metric row for {key}")
        actual = row.iloc[0][column]
        if expected is None:
            if pd.notna(actual):
                raise RuntimeError(f"Expected missing value for {key}/{column}, got {actual}")
        else:
            assert_close(float(actual), float(expected), f"{key}/{column}")

    for cohort, labels, join_key in (("CPTAC-COAD", cptac_msi, "patient_id"), ("PAIP-2020", paip_msi, "case_id")):
        for arm in SOURCE_DIRS:
            arm_pred = pred.loc[pred.cohort.eq(cohort) & pred.arm.eq(arm) & pred.task.eq("msi_mantis")].copy()
            joined = arm_pred.merge(labels[[join_key, "truth"]], on=join_key, how="inner", validate="one_to_one")
            if len(joined) != len(labels) or joined[join_key].duplicated().any():
                raise RuntimeError(f"External label coverage mismatch: {cohort}/{arm}")
            y = joined.truth.to_numpy(dtype=int)
            score = joined.prediction.to_numpy(dtype=float)
            if not np.isfinite(score).all() or set(np.unique(y)) != {0, 1}:
                raise RuntimeError(f"Invalid external MSI truth/predictions: {cohort}/{arm}")
            source_op = operating_metrics(y, score, source_thresholds[arm])
            roc_threshold = threshold_at_sensitivity(y, score)
            roc_op = operating_metrics(y, score, roc_threshold)
            key = (cohort, arm, "msi_mantis")
            values = {
                "n": len(y), "n_positive": int(y.sum()), "n_negative": int(len(y) - y.sum()),
                "auroc": float(roc_auc_score(y, score)),
                "source_oof_95sens_threshold": source_thresholds[arm],
                "source_oof_sensitivity": threshold_records[arm]["source_sensitivity"],
                "source_oof_specificity": threshold_records[arm]["source_specificity"],
                "target_sensitivity_at_source_threshold": source_op["sensitivity"],
                "target_specificity_at_source_threshold": source_op["specificity"],
                "target_npv_at_source_threshold": source_op["npv"],
                "target_roc_95sens_threshold": roc_threshold,
                "target_roc_sensitivity_at_95": roc_op["sensitivity"],
                "target_roc_specificity_at_95": roc_op["specificity"],
                "target_roc_npv_at_95": roc_op["npv"],
                "target_roc_tp": roc_op["tp"], "target_roc_fp": roc_op["fp"],
                "target_roc_tn": roc_op["tn"], "target_roc_fn": roc_op["fn"],
            }
            for column, value in values.items():
                check_metric(key, column, value)
            recomputed.append({"cohort": cohort, "arm": arm, "task": "msi_mantis", **values})

    for arm in SOURCE_DIRS:
        joined = pred.loc[pred.cohort.eq("CPTAC-COAD") & pred.arm.eq(arm) & pred.task.eq("tmb_continuous")].merge(
            cptac_tmb, on="patient_id", how="inner", validate="one_to_one")
        if len(joined) != 106:
            raise RuntimeError(f"CPTAC TMB patient coverage mismatch: {arm}")
        y = joined.tmb_continuous.to_numpy(dtype=float)
        score = joined.prediction.to_numpy(dtype=float)
        values = {"n": len(y), "pearson_r": float(pearsonr(y, score)[0]),
                  "spearman_rho": float(spearmanr(y, score)[0]),
                  "rmse_log1p": float(np.sqrt(np.mean((y - score) ** 2)))}
        key = ("CPTAC-COAD", arm, "tmb_continuous")
        for column, value in values.items():
            check_metric(key, column, value)
        recomputed.append({"cohort": "CPTAC-COAD", "arm": arm, "task": "tmb_continuous", **values})

    manifest = json.loads((args.evaluation_dir / "evaluation_manifest.json").read_text(encoding="utf-8"))
    for name in ("protocol.json", "metrics.csv", "evaluation_predictions.csv"):
        if manifest.get("output_sha256", {}).get(name) != sha256(args.evaluation_dir / name):
            raise RuntimeError(f"Evaluation output hash mismatch: {name}")
    label_hashes = {str(path): sha256(path) for path in LABEL_PATHS.values()}
    if manifest.get("label_sources_sha256") != label_hashes:
        raise RuntimeError("Label-source provenance hashes differ from evaluation manifest")
    if manifest.get("prediction_sha256") != inference_predictions_sha:
        raise RuntimeError("Evaluation manifest points to different external predictions")
    eval_protocol = json.loads((args.evaluation_dir / "protocol.json").read_text(encoding="utf-8"))
    if eval_protocol.get("no_target_model_fit") is not True or eval_protocol.get("no_target_calibration") is not True:
        raise RuntimeError("Evaluation protocol does not preserve the no-fit/no-calibration boundary")

    report = {
        "status": "PASS",
        "audit_type": "independent_recomputation_of_W3_1_external_metrics_coverage_and_hashes",
        "n_external_patient_predictions": len(pred),
        "n_evaluation_rows": len(evaluation),
        "n_evaluation_rows_reconciled_to_inputs": verified_evaluation_rows,
        "n_metric_rows_recomputed": len(recomputed),
        "inference_target_labels_read": False,
        "target_model_fit_or_calibration": False,
        "target_roc_95_sensitivity_points": "descriptive only; not deployment thresholds",
        "inference_predictions_sha256": inference_predictions_sha,
        "source_oof_thresholds": threshold_records,
        "label_source_sha256": label_hashes,
        "metrics_recomputed": recomputed,
        "evaluation_artifact_sha256": {name: sha256(args.evaluation_dir / name) for name in
                                        ("protocol.json", "metrics.csv", "evaluation_predictions.csv", "summary.json", "evaluation_manifest.json")},
    }
    write_json(report_path, report)
    print(json.dumps({"status": report["status"], "n_evaluation_rows": len(evaluation),
                      "n_metrics_recomputed": len(recomputed), "audit": str(report_path)}, indent=2))


if __name__ == "__main__":
    main()
