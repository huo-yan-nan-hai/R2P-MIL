#!/usr/bin/env python3
"""Recompute continuous-TMB diagnostics and Fig. 3/4 support from submitted evidence."""
from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import run_1a2_tmb_diagnostics as base


SCRIPT_DIR = Path(__file__).resolve().parent
REVISION = SCRIPT_DIR.parent
DRAFT = REVISION.parent
EVIDENCE = DRAFT / "evidence"
VERIFIED = EVIDENCE / "foldlocal_verified"
COMPARISONS = VERIFIED / "verified_comparisons"
FOLD_FILE = EVIDENCE / "patient_reference" / "paired_5fold.csv"
TCGA_LABELS = EVIDENCE / "patient_reference" / "tcga_patient_labels_and_folds.csv"
CPTAC_LABELS = EVIDENCE / "patient_reference" / "cptac_patient_labels.csv"
CPTAC_MSI = EVIDENCE / "cptac_binary_comparator_eval_20261013" / "predictions_patient_average.csv"
CPTAC_PREDICTIONS = COMPARISONS / "cptac_predictions_patient_average.csv"
TCGA_SOURCES = {
    "R2P-MIL": "r2p_foldlocal",
    "TANGLE": "tangle_official_foldlocal",
    "ABMIL": "abmil",
    "WSI-only": "wsi_only_matched",
}
TCGA_EXPECTED = {
    "R2P-MIL": {"Pearson_r": 0.619, "Spearman_rho": 0.410, "RMSE_log1p": 0.810},
    "TANGLE": {"Pearson_r": 0.590, "Spearman_rho": 0.355, "RMSE_log1p": 0.812},
    "ABMIL": {"Pearson_r": 0.525, "Spearman_rho": 0.401, "RMSE_log1p": 0.873},
    "WSI-only": {"Pearson_r": 0.538, "Spearman_rho": 0.387, "RMSE_log1p": 0.907},
}
CPTAC_EXPECTED = {
    "R2P-MIL": {"Pearson_r": 0.584, "Spearman_rho": 0.396, "RMSE_log1p": 0.846},
    "TANGLE": {"Pearson_r": 0.628, "Spearman_rho": 0.461, "RMSE_log1p": 0.845},
    "ABMIL": {"Pearson_r": 0.543, "Spearman_rho": 0.408, "RMSE_log1p": 0.978},
    "WSI-only": {"Pearson_r": 0.540, "Spearman_rho": 0.395, "RMSE_log1p": 0.873},
}
OUT_TMB = REVISION / "wave1_local_stats" / "1A_2_tmb_diagnostics_foldlocal_verified"
OUT_FIG = REVISION / "wave1_local_stats" / "1A_7_figure_support_foldlocal_verified"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def source_files() -> dict[str, Path]:
    files = {"fold_manifest": FOLD_FILE, "tcga_labels": TCGA_LABELS, "cptac_labels": CPTAC_LABELS,
             "cptac_msi_labels": CPTAC_MSI, "cptac_patient_average": CPTAC_PREDICTIONS,
             "verified_continuous_summary": COMPARISONS / "continuous_summary.csv",
             "verified_cptac_summary": COMPARISONS / "cptac_summary.csv"}
    for method, folder in TCGA_SOURCES.items():
        for fold in range(5):
            files[f"tcga_{method}_fold{fold}"] = VERIFIED / folder / "fold_outputs" / f"tmb_continuous_fold{fold}_predictions.csv"
    missing = [str(path) for path in files.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing official foldlocal-verified source(s): " + "; ".join(missing))
    return files


def load_tcga() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, list[Path]]]:
    folds = pd.read_csv(FOLD_FILE, dtype={"case_id": str})
    folds["case_id"] = folds["case_id"].astype(str).str.strip()
    folds["fold"] = pd.to_numeric(folds["fold"], errors="raise").astype(int)
    if len(folds) != 344 or folds["case_id"].duplicated().any() or set(folds["fold"]) != set(range(5)):
        raise ValueError("Locked TCGA folds must contain 344 unique patients and folds 0-4")
    if sha256(FOLD_FILE) != base.EXPECTED_FOLD_SHA256:
        raise ValueError("Locked TCGA fold hash changed")

    labels = pd.read_csv(TCGA_LABELS, dtype={"case_id": str})
    labels["case_id"] = labels["case_id"].astype(str).str.strip()
    labels["fold"] = pd.to_numeric(labels["fold"], errors="raise").astype(int)
    for column in ("msi_mantis", "tmb_raw", "tmb_continuous"):
        labels[column] = pd.to_numeric(labels[column], errors="coerce")
    if labels["case_id"].duplicated().any():
        raise ValueError("TCGA endpoint reference contains duplicate cases")
    labels = labels.merge(folds, on="case_id", how="outer", suffixes=("_label", "_locked"),
                          validate="one_to_one", indicator=True)
    if not labels["_merge"].eq("both").all() or not np.array_equal(labels["fold_label"], labels["fold_locked"]):
        raise ValueError("TCGA labels do not match the locked fold manifest")
    labels = labels.drop(columns=["_merge", "fold_locked"]).rename(columns={"fold_label": "fold"})

    method_frames: dict[str, pd.DataFrame] = {}
    method_files: dict[str, list[Path]] = {}
    for method, folder in TCGA_SOURCES.items():
        pieces, paths = [], []
        for fold in range(5):
            path = VERIFIED / folder / "fold_outputs" / f"tmb_continuous_fold{fold}_predictions.csv"
            frame = pd.read_csv(path, dtype={"case_id": str})
            needed = {"case_id", "fold", "y_true_log1p", "pred_log1p"}
            if not needed.issubset(frame.columns):
                raise ValueError(f"{path} lacks required patient-level prediction columns")
            if "task" in frame and set(frame["task"].astype(str)) != {"tmb_continuous"}:
                raise ValueError(f"Unexpected task rows in {path}")
            frame = frame[["case_id", "fold", "y_true_log1p", "pred_log1p"]].copy()
            frame["case_id"] = frame["case_id"].astype(str).str.strip()
            frame["fold"] = pd.to_numeric(frame["fold"], errors="raise").astype(int)
            if set(frame["fold"]) != {fold} or frame["case_id"].duplicated().any():
                raise ValueError(f"Fold/file or patient-key mismatch in {path}")
            pieces.append(frame)
            paths.append(path)
        combined = pd.concat(pieces, ignore_index=True)
        if combined["case_id"].duplicated().any() or not np.isfinite(combined[["y_true_log1p", "pred_log1p"]].to_numpy()).all():
            raise ValueError(f"Invalid OOF prediction rows for {method}")
        joined = combined.merge(labels[["case_id", "fold", "tmb_continuous"]], on="case_id", how="left",
                                suffixes=("", "_label"), validate="one_to_one")
        if joined["tmb_continuous"].isna().any() or not np.array_equal(joined["fold"], joined["fold_label"]):
            raise ValueError(f"Missing TMB label or fold mismatch for {method}")
        if not np.allclose(joined["y_true_log1p"], joined["tmb_continuous"], rtol=0, atol=1e-6):
            raise ValueError(f"Prediction truth differs from the TCGA patient reference for {method}")
        method_frames[method] = combined
        method_files[method] = paths

    reference_ids = set(method_frames["R2P-MIL"]["case_id"])
    if len(reference_ids) != 328 or any(set(frame["case_id"]) != reference_ids for frame in method_frames.values()):
        raise ValueError("Official TCGA TMB sources must share the 328 complete paired patients")
    for method, frame in method_frames.items():
        if not np.array_equal(frame.set_index("case_id").loc[sorted(reference_ids), "fold"].to_numpy(),
                              labels.set_index("case_id").loc[sorted(reference_ids), "fold"].to_numpy()):
            raise ValueError(f"Official TCGA fold assignment mismatch for {method}")

    wide = labels.loc[labels["case_id"].isin(reference_ids)].copy()
    for method, frame in method_frames.items():
        wide = wide.merge(frame[["case_id", "pred_log1p"]].rename(columns={"pred_log1p": method}),
                          on="case_id", how="inner", validate="one_to_one")
    wide["y_true_log1p"] = wide["tmb_continuous"]
    wide["cohort"] = "TCGA"
    wide["msi_status"] = wide["msi_mantis"].map({0.0: "MSS", 1.0: "MSI-H"}).fillna("MSI-status-missing")
    long_rows = []
    for method, frame in method_frames.items():
        temp = frame.merge(labels[["case_id", "tmb_raw", "tmb_continuous", "msi_mantis"]],
                           on="case_id", how="left", validate="one_to_one")
        temp["method"] = method
        temp["cohort"] = "TCGA"
        temp["source_path"] = "foldlocal_verified/" + TCGA_SOURCES[method] + "/fold_outputs/"
        long_rows.append(temp)
    return wide, pd.concat(long_rows, ignore_index=True), method_files


def load_cptac() -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = pd.read_csv(CPTAC_LABELS, dtype={"case_id": str})
    labels["case_id"] = labels["case_id"].astype(str).str.strip()
    labels["tmb_raw"] = pd.to_numeric(labels["tmb_raw"], errors="raise")
    labels["tmb_continuous"] = pd.to_numeric(labels["tmb_continuous"], errors="raise")
    if len(labels) != 106 or labels["case_id"].duplicated().any():
        raise ValueError("CPTAC patient labels must contain 106 unique patients")
    if not np.allclose(labels["tmb_continuous"], np.log1p(labels["tmb_raw"]), rtol=0, atol=1e-6):
        raise ValueError("CPTAC continuous TMB is not log1p(raw TMB)")

    predictions = pd.read_csv(CPTAC_PREDICTIONS, dtype={"patient_id": str, "method": str})
    required = {"method", "patient_id", "y_true_log1p", "prediction_log1p"}
    if not required.issubset(predictions.columns):
        raise ValueError("Official CPTAC patient-average file has an unexpected schema")
    predictions = predictions.rename(columns={"patient_id": "case_id", "prediction_log1p": "pred_log1p"})
    predictions["case_id"] = predictions["case_id"].astype(str).str.strip()
    if set(predictions["method"]) != set(TCGA_SOURCES) or predictions.duplicated(["method", "case_id"]).any():
        raise ValueError("CPTAC official patient-average predictions have duplicate or unexpected methods")
    if len(predictions) != 4 * 106:
        raise ValueError("CPTAC patient-average predictions must contain 424 rows")
    msi = pd.read_csv(CPTAC_MSI, dtype={"patient_id": str})
    msi = msi.loc[msi["task"].eq("msi_mantis")].copy()
    msi["patient_id"] = msi["patient_id"].astype(str).str.strip()
    msi["y_true"] = pd.to_numeric(msi["y_true"], errors="raise")
    if msi.groupby("patient_id")["y_true"].nunique().gt(1).any():
        raise ValueError("CPTAC MSI labels disagree across comparator rows")
    msi = msi.groupby("patient_id", as_index=False)["y_true"].first().rename(
        columns={"patient_id": "case_id", "y_true": "msi_mantis"})
    wide = labels.merge(msi, on="case_id", how="left", validate="one_to_one")
    if wide["msi_mantis"].notna().sum() != 105 or wide["msi_mantis"].eq(1).sum() != 24:
        raise ValueError("CPTAC MSI availability/counts differ from the locked cohort definition")
    wide["msi_status"] = wide["msi_mantis"].map({0.0: "MSS", 1.0: "MSI-H"}).fillna("MSI-status-missing")
    wide["y_true_log1p"] = wide["tmb_continuous"]
    wide["cohort"] = "CPTAC-COAD"
    for method in TCGA_SOURCES:
        part = predictions.loc[predictions["method"].eq(method), ["case_id", "y_true_log1p", "pred_log1p"]].copy()
        if part["case_id"].duplicated().any():
            raise ValueError(f"Duplicate CPTAC patient rows for {method}")
        if not np.allclose(part["y_true_log1p"], part["case_id"].map(wide.set_index("case_id")["tmb_continuous"]), rtol=0, atol=1e-6):
            raise ValueError(f"CPTAC prediction truth mismatch for {method}")
        wide = wide.merge(part[["case_id", "pred_log1p"]].rename(columns={"pred_log1p": method}),
                          on="case_id", how="inner", validate="one_to_one")
    predictions = predictions.merge(labels[["case_id", "tmb_raw", "tmb_continuous"]], on="case_id",
                                   how="left", validate="many_to_one")
    predictions["fold"] = 5
    predictions["cohort"] = "CPTAC-COAD"
    predictions["source_path"] = "foldlocal_verified/verified_comparisons/cptac_predictions_patient_average.csv"
    return wide, predictions


def verify_rounded_metrics(wide: pd.DataFrame, expected: dict[str, dict[str, float]], cohort: str) -> list[dict]:
    checks = []
    for method, values in expected.items():
        if cohort.startswith("TCGA"):
            fold_values = [base.metrics(group["y_true_log1p"].to_numpy(dtype=float),
                                        group[method].to_numpy(dtype=float))
                           for _, group in wide.groupby("fold", sort=True)]
            actual = {metric: float(np.mean([row[metric] for row in fold_values]))
                      for metric in fold_values[0]}
        else:
            y = wide["y_true_log1p"].to_numpy(dtype=float)
            pred = wide[method].to_numpy(dtype=float)
            actual = base.metrics(y, pred)
        for metric, expected_value in values.items():
            observed = round(float(actual[metric]), 3)
            checks.append({"cohort": cohort, "method": method, "metric": metric,
                           "expected_rounded": expected_value, "observed_rounded": observed,
                           "match": observed == expected_value})
    failed = [row for row in checks if not row["match"]]
    if failed:
        raise ValueError("Metrics fail submitted-paper rounded-value check: " + json.dumps(failed))
    return checks


def main() -> None:
    if OUT_TMB.exists() or OUT_FIG.exists():
        raise FileExistsError("Refusing to overwrite prior outputs; use a new correction suffix")
    files = source_files()
    if sha256(FOLD_FILE) != base.EXPECTED_FOLD_SHA256:
        raise ValueError("Locked fold manifest hash mismatch")
    tcga, tcga_long, method_files = load_tcga()
    cptac, cptac_long = load_cptac()
    checks = verify_rounded_metrics(tcga, TCGA_EXPECTED, "TCGA-fold-mean-reference")
    checks += verify_rounded_metrics(cptac, CPTAC_EXPECTED, "CPTAC-patient-average")

    source_summary = pd.read_csv(COMPARISONS / "continuous_summary.csv")
    source_summary = source_summary.loc[source_summary["method"].isin(TCGA_SOURCES)].copy()
    for row in source_summary.itertuples(index=False):
        expected = TCGA_EXPECTED[row.method][{"pearson": "Pearson_r", "spearman": "Spearman_rho", "rmse": "RMSE_log1p"}[row.metric]]
        if round(float(row.mean), 3) != expected:
            raise ValueError(f"Independent verified summary mismatch: {row.method}/{row.metric}")
    cptac_summary = pd.read_csv(COMPARISONS / "cptac_summary.csv").set_index("method")
    for method, values in CPTAC_EXPECTED.items():
        observed = cptac_summary.loc[method]
        for metric, column in [("Pearson_r", "pearson"), ("Spearman_rho", "spearman"), ("RMSE_log1p", "rmse_log1p")]:
            if round(float(observed[column]), 3) != values[metric]:
                raise ValueError(f"Independent CPTAC summary mismatch: {method}/{metric}")

    OUT_TMB.mkdir(parents=True, exist_ok=False)
    OUT_FIG.mkdir(parents=True, exist_ok=False)
    input_hashes = {key: sha256(path) for key, path in files.items()}
    input_hashes["analysis_script"] = sha256(Path(__file__))
    input_hashes["shared_diagnostics_functions"] = sha256(Path(base.__file__))
    protocol = {
        "status": "LOCKED_OFFICIAL_FOLDLOCAL_VERIFIED_PREDICTIONS",
        "experiment": "Corrected Wave 1A.2 and 1A.7 from submitted foldlocal-verified prediction family",
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "tcga_prediction_sources": {method: [str(path) for path in paths] for method, paths in method_files.items()},
        "cptac_prediction_source": str(CPTAC_PREDICTIONS),
        "primary_tcga_estimator": "five-fold mean and sample SD; values independently checked against submitted Table II at reported precision",
        "cptac_estimator": "patient-level mean across five frozen source-fold predictions; values independently checked against submitted Fig. 4 at reported precision",
        "diagnostics": "same subgroup, MSI-adjusted association, extreme-value sensitivity, descriptive calibration, and bootstrap definitions as the archived Wave 1A.2 script",
        "common_tcga_patients": 328, "cptac_patients": 106, "cptac_msi_known": 105, "cptac_msi_h": 24,
        "submitted_value_checks": checks,
        "input_sha256": input_hashes,
        "gpu_used": False, "manuscript_tex_modified": False,
        "claim_boundary": "These corrected analyses use the exact prediction family associated with the submitted manuscript. Fold means and pooled OOF metrics are explicitly reported as different estimands.",
    }
    write_json(OUT_TMB / "protocol.json", protocol)
    write_json(OUT_TMB / "run_status.json", {"status": "RUNNING", "started_at_utc": protocol["locked_at_utc"]})
    write_json(OUT_FIG / "protocol.json", {**protocol, "figure_support_only": True,
                                             "fig3_source": "official foldlocal-verified TCGA continuous-TMB predictions",
                                             "fig4_source": "official patient-averaged CPTAC continuous-TMB predictions"})
    write_json(OUT_FIG / "run_status.json", {"status": "RUNNING", "started_at_utc": protocol["locked_at_utc"]})

    try:
        rng = np.random.default_rng(base.RANDOM_SEED)
        methods = list(TCGA_SOURCES)
        cptac_methods = methods
        subgroup_metrics = base.calc_group_metrics(tcga, methods, rng) + base.calc_group_metrics(cptac, cptac_methods, rng)
        partial = base.partial_regression(tcga, methods) + base.partial_regression(cptac, cptac_methods)
        sensitivity = base.sensitivities(tcga, methods) + base.sensitivities(cptac, cptac_methods)
        calibration = base.calibration(tcga, methods) + base.calibration(cptac, cptac_methods)
        predictions = pd.concat([tcga_long, cptac_long], ignore_index=True, sort=False)

        fold_rows = []
        for cohort, frame, endpoint_methods in [("TCGA", tcga_long, methods)]:
            for method, group in frame.groupby("method", sort=False):
                for fold, fold_group in group.groupby("fold", sort=True):
                    values = base.metrics(fold_group["y_true_log1p"].to_numpy(float), fold_group["pred_log1p"].to_numpy(float))
                    fold_rows.append({"cohort": cohort, "method": method, "fold": int(fold), "n": len(fold_group), **values})
        fold_metrics = pd.DataFrame(fold_rows)
        summary_rows = []
        for method, group in fold_metrics.groupby("method", sort=False):
            row = {"cohort": "TCGA", "method": method, "n_folds": int(group["fold"].nunique()), "n_patients": int(group["n"].sum())}
            for metric in ("Pearson_r", "Spearman_rho", "RMSE_log1p", "MAE_log1p"):
                row[f"{metric}_fold_mean"] = float(group[metric].mean())
                row[f"{metric}_fold_sd"] = float(group[metric].std(ddof=1))
                row[f"{metric}_pooled_oof"] = float(base.metrics(tcga["y_true_log1p"].to_numpy(float), tcga[method].to_numpy(float))[metric])
            summary_rows.append(row)
        for method in cptac_methods:
            vals = base.metrics(cptac["y_true_log1p"].to_numpy(float), cptac[method].to_numpy(float))
            summary_rows.append({"cohort": "CPTAC-COAD", "method": method, "n_folds": 5, "n_patients": 106,
                                **{f"{metric}_patient_average": value for metric, value in vals.items()}})
        pd.DataFrame(subgroup_metrics).to_csv(OUT_TMB / "metrics.csv", index=False, float_format="%.10g")
        pd.DataFrame(partial).to_csv(OUT_TMB / "partial_correlation_regression.csv", index=False, float_format="%.10g")
        pd.DataFrame(sensitivity).to_csv(OUT_TMB / "extreme_value_sensitivity.csv", index=False, float_format="%.10g")
        pd.DataFrame(calibration).to_csv(OUT_TMB / "calibration.csv", index=False, float_format="%.10g")
        predictions.to_csv(OUT_TMB / "predictions.csv", index=False, float_format="%.12g")
        fold_metrics.to_csv(OUT_TMB / "tcga_metrics_by_fold.csv", index=False, float_format="%.10g")
        summary = pd.DataFrame(summary_rows)
        summary.to_csv(OUT_TMB / "overall_metrics.csv", index=False, float_format="%.10g")
        pd.DataFrame(checks).to_csv(OUT_TMB / "submitted_value_checks.csv", index=False)
        base.scatter_preview(tcga, methods, OUT_FIG / "fig3_tcga_continuous_tmb_preview.png")
        base.scatter_preview(cptac, cptac_methods, OUT_FIG / "fig4_cptac_continuous_tmb_preview.png")
        tcga_long.to_csv(OUT_FIG / "fig3_tcga_tmb_scatter_data.csv", index=False, float_format="%.12g")
        cptac_long.to_csv(OUT_FIG / "fig4_cptac_tmb_scatter_data.csv", index=False, float_format="%.12g")
        metrics_payload = {
            "status": "OFFICIAL_FOLDLOCAL_TMB_DIAGNOSTICS_COMPLETE",
            "n_tcga_patients": int(tcga["case_id"].nunique()), "n_cptac_patients": int(cptac["case_id"].nunique()),
            "n_predictions": int(len(predictions)), "n_fold_metrics": int(len(fold_metrics)),
            "submitted_table_ii_fig4_value_checks_passed": True,
            "outputs": {path.name: sha256(path) for path in sorted(OUT_TMB.iterdir())
                        if path.is_file() and path.name not in {"summary.json", "run_status.json"}},
            "fold_mean_and_pooled_oof_are_distinct_estimands": True,
        }
        write_json(OUT_TMB / "summary.json", metrics_payload)
        write_json(OUT_TMB / "run_status.json", {"status": metrics_payload["status"], "completed_at_utc": datetime.now(timezone.utc).isoformat(), **metrics_payload})
        figure_payload = {
            "status": "OFFICIAL_FOLDLOCAL_FIGURE_SUPPORT_COMPLETE",
            "fig3_patients_per_method": {m: int(tcga_long.loc[tcga_long["method"].eq(m), "case_id"].nunique()) for m in methods},
            "fig4_patients_per_method": {m: int(cptac_long.loc[cptac_long["method"].eq(m), "case_id"].nunique()) for m in cptac_methods},
            "source_metric_checks_passed": True,
            "outputs": {path.name: sha256(path) for path in sorted(OUT_FIG.iterdir())
                        if path.is_file() and path.name not in {"summary.json", "run_status.json"}},
        }
        write_json(OUT_FIG / "summary.json", figure_payload)
        write_json(OUT_FIG / "run_status.json", {"status": figure_payload["status"], "completed_at_utc": datetime.now(timezone.utc).isoformat(), **figure_payload})
        print(summary.to_string(index=False))
    except Exception as exc:
        failure = {"status": "FAILED_OFFICIAL_FOLDLOCAL_RECOMPUTATION", "failed_at_utc": datetime.now(timezone.utc).isoformat(),
                   "error_type": type(exc).__name__, "error": str(exc)}
        write_json(OUT_TMB / "run_status.json", failure)
        write_json(OUT_FIG / "run_status.json", failure)
        raise


if __name__ == "__main__":
    main()
