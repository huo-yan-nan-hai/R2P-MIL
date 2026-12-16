#!/usr/bin/env python
"""Fold-mean/pooled OOF binary metrics and source-locked CPTAC MSI operating points."""

from __future__ import annotations

import hashlib
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.metrics import (average_precision_score, brier_score_loss, roc_auc_score, roc_curve)


SCRIPT_DIR = Path(__file__).resolve().parent
REVISION_DIR = SCRIPT_DIR.parent
DRAFT_DIR = REVISION_DIR.parent
EVIDENCE_DIR = DRAFT_DIR / "evidence"
OUTPUT_DIR = REVISION_DIR / "wave1_local_stats" / "1A_4_binary_metrics"
EXPECTED_FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
METHOD_FILES = {
    "R2P-MIL": "binary_predictions_r2p_mil.csv",
    "TANGLE": "binary_predictions_tangle.csv",
    "ABMIL": "binary_predictions_abmil.csv",
    "WSI-only": "binary_predictions_wsi_only.csv",
}
TITAN_TASK_MAP = {"msi_mantis": "msi_mantis", "tmb_tertile": "tmb_tertile"}
TASKS = ["msi_mantis", "tmb_tertile"]
N_ECE_BINS = 10
TARGET_SENSITIVITY = 0.95


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def expected_calibration_error(y: np.ndarray, p: np.ndarray) -> tuple[float, list[dict]]:
    edges = np.linspace(0.0, 1.0, N_ECE_BINS + 1)
    bin_ids = np.minimum(np.digitize(p, edges[1:-1], right=False), N_ECE_BINS - 1)
    rows = []
    ece = 0.0
    for b in range(N_ECE_BINS):
        mask = bin_ids == b
        n = int(mask.sum())
        if n:
            observed = float(y[mask].mean())
            predicted = float(p[mask].mean())
            ece += (n / len(y)) * abs(observed - predicted)
        else:
            observed = None
            predicted = None
        rows.append({
            "bin": b,
            "lower": float(edges[b]),
            "upper": float(edges[b + 1]),
            "n": n,
            "mean_probability": predicted,
            "observed_rate": observed,
        })
    return float(ece), rows


def source_threshold(y: np.ndarray, p: np.ndarray) -> float:
    fpr, tpr, thresholds = roc_curve(y, p, drop_intermediate=False)
    eligible = thresholds[tpr >= TARGET_SENSITIVITY]
    if len(eligible) == 0:
        return float(np.nextafter(float(np.min(p)), -np.inf))
    finite = eligible[np.isfinite(eligible)]
    return float(finite.max()) if len(finite) else float(np.nextafter(float(np.min(p)), -np.inf))


def load_tcga(inputs: dict[str, Path], fold_manifest: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for method, path in ((m, inputs[f"tcga_{m}"]) for m in METHOD_FILES):
        df = pd.read_csv(path)
        required = {"method", "task", "fold", "case_id", "y_true", "score"}
        if not required.issubset(df.columns):
            raise ValueError(f"{path}: missing {sorted(required - set(df.columns))}")
        df = df.loc[df["task"].isin(TASKS)].copy()
        df["case_id"] = df["case_id"].astype(str).str.strip()
        df["fold"] = pd.to_numeric(df["fold"], errors="raise").astype(int)
        df["y_true"] = pd.to_numeric(df["y_true"], errors="raise")
        df["probability"] = pd.to_numeric(df["score"], errors="raise")
        df["method"] = method
        if df.duplicated(["task", "case_id"]).any():
            raise ValueError(f"{method}: duplicate task/patient OOF predictions")
        rows.append(df[["method", "task", "fold", "case_id", "y_true", "probability"]])

    titan = pd.read_csv(inputs["tcga_titan"])
    titan = titan.loc[titan["task"].isin(TITAN_TASK_MAP)].copy()
    titan["case_id"] = titan["case_id"].astype(str).str.strip()
    titan["fold"] = pd.to_numeric(titan["fold"], errors="raise").astype(int)
    titan["y_true"] = pd.to_numeric(titan["y_true"], errors="raise")
    titan["probability"] = expit(pd.to_numeric(titan["score"], errors="raise"))
    titan["method"] = "TITAN"
    rows.append(titan[["method", "task", "fold", "case_id", "y_true", "probability"]])
    out = pd.concat(rows, ignore_index=True)

    if sha256(inputs["fold_manifest"]).lower() != EXPECTED_FOLD_SHA256:
        raise ValueError("Locked fold manifest SHA-256 mismatch")
    ref = fold_manifest.set_index("case_id")["fold"]
    if not out["case_id"].isin(ref.index).all():
        raise ValueError("A TCGA OOF prediction is absent from the locked fold manifest")
    if not np.array_equal(out["fold"].to_numpy(), out["case_id"].map(ref).astype(int).to_numpy()):
        raise ValueError("A TCGA OOF fold differs from the locked fold manifest")
    if not np.isfinite(out["probability"]).all() or not out["probability"].between(0, 1).all():
        raise ValueError("TCGA probability is non-finite or outside [0,1]")
    if not set(out["y_true"].unique()).issubset({0.0, 1.0}):
        raise ValueError("TCGA endpoint labels are not binary")
    return out


def load_cptac(inputs: dict[str, Path]) -> pd.DataFrame:
    df = pd.read_csv(inputs["cptac_predictions"])
    df = df.loc[df["task"].eq("msi_mantis")].copy()
    df["patient_id"] = df["patient_id"].astype(str).str.strip()
    df["y_true"] = pd.to_numeric(df["y_true"], errors="raise")
    df["probability"] = pd.to_numeric(df["probability"], errors="raise")
    df["task"] = "msi_mantis"
    df["case_id"] = df["patient_id"]
    if df.duplicated(["method", "case_id"]).any():
        raise ValueError("CPTAC has duplicate method/patient MSI predictions")
    if set(df["method"].unique()) != set(METHOD_FILES):
        raise ValueError(f"Unexpected CPTAC MSI methods: {sorted(df['method'].unique())}")
    if not np.isfinite(df["probability"]).all() or not df["probability"].between(0, 1).all():
        raise ValueError("CPTAC probability is non-finite or outside [0,1]")
    labels = df.groupby("case_id")["y_true"].nunique()
    if (labels > 1).any():
        raise ValueError("CPTAC MSI truth differs across methods")
    common = set.intersection(*(set(g["case_id"]) for _, g in df.groupby("method")))
    df = df.loc[df["case_id"].isin(common)].copy()
    return df[["method", "task", "case_id", "y_true", "probability"]]


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    status_path = OUTPUT_DIR / "run_status.json"
    evidence = EVIDENCE_DIR
    comparison_dir = evidence / "foldlocal_verified" / "verified_comparisons"
    inputs = {f"tcga_{method}": comparison_dir / filename for method, filename in METHOD_FILES.items()}
    inputs.update({
        "tcga_titan": evidence / "titan_public" / "evaluation_20261009" / "titan_oof_predictions.csv",
        "fold_manifest": evidence / "patient_reference" / "paired_5fold.csv",
        "cptac_predictions": evidence / "cptac_binary_comparator_eval_20261013" / "predictions_patient_average.csv",
        "cptac_protocol": evidence / "cptac_binary_comparator_eval_20261013" / "protocol.json",
        "titan_protocol": evidence / "titan_public" / "evaluation_20261009" / "protocol.json",
    })
    protocol = {
        "experiment": "Wave 1A.4 binary pooled/fold AUC and MSI operating metrics",
        "created_utc": now_utc(),
        "methods": [*METHOD_FILES.keys(), "TITAN"],
        "tcga_tasks": TASKS,
        "cptac_task": "MSI only; predictions averaged from frozen source models; target labels used only for post-prediction evaluation",
        "metrics": ["fold-mean AUROC and SD", "raw pooled OOF AUROC", "AUPRC", "Brier", "10-bin ECE", "specificity/NPV at source-derived 95%-sensitivity threshold"],
        "threshold": "For each method, select the highest TCGA pooled-OOF threshold whose observed sensitivity is at least 0.95; freeze it before applying to CPTAC. TCGA operating-point metrics are descriptive on the same OOF set and optimistic.",
        "titan_output": "TITAN scores are logistic-regression logits and are transformed with sigmoid before probability metrics; AUROC is rank-invariant.",
        "calibration_models": "Platt/isotonic pooled OOF metrics require held-out fold-internal validation probabilities. None were found among local evidence or the corresponding remote output directories, so no such scores are fitted or reported here.",
        "ece_bins": N_ECE_BINS,
        "fold_manifest_expected_sha256": EXPECTED_FOLD_SHA256,
        "input_sha256": {str(path): sha256(path) for path in inputs.values()},
        "software": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__},
        "gpu_used": False,
        "manuscript_tex_modified": False,
    }
    write_json(OUTPUT_DIR / "protocol.json", protocol)
    write_json(status_path, {"status": "running", "started_utc": now_utc(), "outputs": []})
    try:
        fold_manifest = pd.read_csv(inputs["fold_manifest"])
        fold_manifest["case_id"] = fold_manifest["case_id"].astype(str).str.strip()
        fold_manifest["fold"] = pd.to_numeric(fold_manifest["fold"], errors="raise").astype(int)
        tcga = load_tcga(inputs, fold_manifest)
        cptac = load_cptac(inputs)

        fold_rows = []
        auc_rows = []
        clinical_rows = []
        ece_rows = []
        threshold_map = {}
        for (method, task), group in tcga.groupby(["method", "task"], sort=False):
            pooled_auc = float(roc_auc_score(group["y_true"], group["probability"]))
            per_fold = []
            for fold, fg in group.groupby("fold", sort=True):
                if fg["y_true"].nunique() < 2:
                    auc = None
                else:
                    auc = float(roc_auc_score(fg["y_true"], fg["probability"]))
                    per_fold.append(auc)
                fold_rows.append({"cohort": "TCGA", "method": method, "task": task, "fold": int(fold), "n": int(len(fg)), "positive": int(fg["y_true"].sum()), "negative": int(len(fg) - fg["y_true"].sum()), "auc": auc})
            auc_rows.append({
                "cohort": "TCGA",
                "method": method,
                "task": task,
                "n": int(len(group)),
                "positive": int(group["y_true"].sum()),
                "negative": int(len(group) - group["y_true"].sum()),
                "fold_mean_auc": float(np.mean(per_fold)),
                "fold_auc_sample_sd": float(np.std(per_fold, ddof=1)),
                "pooled_oof_auc": pooled_auc,
                "fold_count": len(per_fold),
            })
            if task == "msi_mantis":
                threshold = source_threshold(group["y_true"].to_numpy(), group["probability"].to_numpy())
                threshold_map[method] = threshold

        for cohort, data in [("TCGA", tcga.loc[tcga["task"].eq("msi_mantis")]), ("CPTAC-COAD", cptac)]:
            for method, group in data.groupby("method", sort=False):
                y = group["y_true"].to_numpy(dtype=int)
                p = group["probability"].to_numpy(dtype=float)
                threshold = threshold_map[method]
                pred = p >= threshold
                tp = int(np.sum((y == 1) & pred))
                fp = int(np.sum((y == 0) & pred))
                tn = int(np.sum((y == 0) & ~pred))
                fn = int(np.sum((y == 1) & ~pred))
                sensitivity = tp / (tp + fn) if tp + fn else float("nan")
                specificity = tn / (tn + fp) if tn + fp else float("nan")
                npv = tn / (tn + fn) if tn + fn else float("nan")
                ece, bins = expected_calibration_error(y, p)
                clinical_rows.append({
                    "cohort": cohort,
                    "method": method,
                    "n": int(len(group)),
                    "positive": int(y.sum()),
                    "negative": int(len(y) - y.sum()),
                    "threshold_source": "TCGA pooled OOF; fixed before CPTAC evaluation",
                    "threshold_probability": threshold,
                    "sensitivity_at_source_threshold": sensitivity,
                    "specificity_at_source_95sens_threshold": specificity,
                    "npv_at_source_95sens_threshold": npv,
                    "auprc_average_precision": float(average_precision_score(y, p)),
                    "brier_score": float(brier_score_loss(y, p)),
                    "ece_10_equal_width_bins": ece,
                    "threshold_confusion_tp": tp,
                    "threshold_confusion_fp": fp,
                    "threshold_confusion_tn": tn,
                    "threshold_confusion_fn": fn,
                })
                for row in bins:
                    ece_rows.append({"cohort": cohort, "method": method, **row})

        predictions = pd.concat([tcga.assign(cohort="TCGA"), cptac.assign(cohort="CPTAC-COAD")], ignore_index=True, sort=False)
        predictions.to_csv(OUTPUT_DIR / "predictions.csv", index=False, float_format="%.10g")
        pd.DataFrame(auc_rows).to_csv(OUTPUT_DIR / "metrics.csv", index=False, float_format="%.10g")
        pd.DataFrame(fold_rows).to_csv(OUTPUT_DIR / "fold_metrics.csv", index=False, float_format="%.10g")
        pd.DataFrame(clinical_rows).to_csv(OUTPUT_DIR / "msi_clinical_metrics.csv", index=False, float_format="%.10g")
        pd.DataFrame(ece_rows).to_csv(OUTPUT_DIR / "ece_bin_detail.csv", index=False, float_format="%.10g")
        calibration_status = pd.DataFrame([
            {"method": method, "task": task, "status": "unavailable_not_computed", "reason": "No independent fold-internal validation-set probabilities are stored; calibrating on outer OOF test labels would leak test outcomes."}
            for method in [*METHOD_FILES.keys(), "TITAN"] for task in TASKS
        ])
        calibration_status.to_csv(OUTPUT_DIR / "fold_local_calibration_status.csv", index=False)
        summary = {
            "experiment": protocol["experiment"],
            "completed_utc": now_utc(),
            "fold_manifest_sha256_verified": sha256(inputs["fold_manifest"]),
            "tcga_prediction_rows": int(len(tcga)),
            "cptac_msi_prediction_rows": int(len(cptac)),
            "tcga_auc_summary_rows": int(len(auc_rows)),
            "msi_clinical_rows": int(len(clinical_rows)),
            "ece_bin_rows": int(len(ece_rows)),
            "fold_local_calibration_status": "unavailable: inner-validation probabilities were not saved; no OOF-test-label fitting performed",
            "thresholds_from_tcga_oof": threshold_map,
            "tcga_operating_point_caveat": "Specificity/NPV on TCGA use the same pooled OOF predictions from which the threshold was selected; treat as descriptive, not an unbiased validation estimate.",
            "cptac_protocol": "CPTAC thresholds were frozen from TCGA OOF predictions. No CPTAC label was used to select a threshold or calibrate a model.",
        }
        write_json(OUTPUT_DIR / "summary.json", summary)
        write_json(status_path, {
            "status": "completed_with_unavailable_calibration_subtask",
            "started_utc": json.loads(status_path.read_text(encoding="utf-8"))["started_utc"],
            "completed_utc": now_utc(),
            "outputs": ["protocol.json", "run_status.json", "metrics.csv", "fold_metrics.csv", "predictions.csv", "msi_clinical_metrics.csv", "ece_bin_detail.csv", "fold_local_calibration_status.csv", "summary.json"],
            "error": None,
        })
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        write_json(status_path, {"status": "failed", "failed_utc": now_utc(), "error_type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
