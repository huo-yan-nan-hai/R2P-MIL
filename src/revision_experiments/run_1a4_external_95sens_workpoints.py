#!/usr/bin/env python3
"""Report cohort-specific ROC workpoints at >=95% sensitivity for CPTAC and PAIP."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve


SCRIPT_DIR = Path(__file__).resolve().parent
REVISION = SCRIPT_DIR.parent
DRAFT = REVISION.parent
EVIDENCE = DRAFT / "evidence"
PAIP = REVISION / "wave1_zero_shot" / "1B_1_paip2020_msi"
CPTAC_PREDICTIONS = EVIDENCE / "cptac_binary_comparator_eval_20261013" / "predictions_patient_average.csv"
PAIP_JOINED = PAIP / "labels_joined_predictions.csv"
OUT_DIR = REVISION / "wave1_local_stats" / "1A_4_external_95sens_workpoints"
TARGET_SENSITIVITY = 0.95


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, data: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def workpoint(cohort: str, method: str, group: pd.DataFrame, source_file: str) -> dict:
    y = group["y_true"].to_numpy(dtype=int)
    p = group["probability"].to_numpy(dtype=float)
    if len(y) < 2 or set(np.unique(y)) != {0, 1} or not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValueError(f"Invalid binary data for {cohort}/{method}")
    if not np.logical_and(p >= 0, p <= 1).all():
        raise ValueError(f"Probabilities outside [0,1] for {cohort}/{method}")
    fpr, tpr, thresholds = roc_curve(y, p, drop_intermediate=False)
    eligible = np.isfinite(thresholds) & (tpr >= TARGET_SENSITIVITY)
    if not eligible.any():
        threshold = float(np.nextafter(p.min(), -np.inf))
    else:
        threshold = float(thresholds[eligible].max())
    pred = p >= threshold
    tp = int(np.sum((y == 1) & pred))
    fp = int(np.sum((y == 0) & pred))
    tn = int(np.sum((y == 0) & ~pred))
    fn = int(np.sum((y == 1) & ~pred))
    sensitivity = tp / (tp + fn)
    specificity = tn / (tn + fp) if tn + fp else 0.0
    npv = tn / (tn + fn) if tn + fn else float("nan")
    return {"cohort": cohort, "method": method, "n": int(len(y)), "positive": int(y.sum()),
            "negative": int(len(y) - y.sum()), "target_sensitivity": TARGET_SENSITIVITY,
            "external_roc_threshold": threshold, "achieved_sensitivity": sensitivity,
            "specificity_at_95sens": specificity, "npv_at_95sens": npv,
            "auroc": float(roc_auc_score(y, p)), "auprc": float(average_precision_score(y, p)),
            "tp": tp, "fp": fp, "tn": tn, "fn": fn, "source_file": source_file,
            "threshold_interpretation": "Cohort-specific descriptive ROC workpoint; not a transferable or deployable fixed threshold."}


def main() -> None:
    if OUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite workpoint output: {OUT_DIR}")
    for path in (CPTAC_PREDICTIONS, PAIP_JOINED):
        if not path.is_file():
            raise FileNotFoundError(path)
    cptac = pd.read_csv(CPTAC_PREDICTIONS, dtype={"method": str, "patient_id": str})
    cptac = cptac.loc[cptac["task"].eq("msi_mantis"), ["method", "patient_id", "y_true", "probability"]].copy()
    cptac = cptac.rename(columns={"patient_id": "case_id"})
    cptac["cohort"] = "CPTAC-COAD"
    paip = pd.read_csv(PAIP_JOINED, dtype={"case_id": str, "method": str})
    paip = paip[["case_id", "method", "probability", "y_true"]].copy()
    paip["cohort"] = "PAIP2020"
    frames = pd.concat([cptac, paip], ignore_index=True)
    frames["y_true"] = pd.to_numeric(frames["y_true"], errors="raise").astype(int)
    frames["probability"] = pd.to_numeric(frames["probability"], errors="raise").astype(float)
    if frames.duplicated(["cohort", "method", "case_id"]).any():
        raise ValueError("Duplicate patient-method rows in external predictions")
    rows = []
    for (cohort, method), group in frames.groupby(["cohort", "method"], sort=False):
        source = str(CPTAC_PREDICTIONS if cohort == "CPTAC-COAD" else PAIP_JOINED)
        rows.append(workpoint(cohort, method, group, source))
    result = pd.DataFrame(rows)
    expected = {"CPTAC-COAD": (105, 24), "PAIP2020": (47, 12)}
    for cohort, (n, positives) in expected.items():
        part = result.loc[result["cohort"].eq(cohort)]
        if part.empty or not part["n"].eq(n).all() or not part["positive"].eq(positives).all():
            raise ValueError(f"Unexpected locked cohort/positive counts for {cohort}")
    protocol = {"analysis": "Cohort-specific empirical ROC workpoint at at least 95% sensitivity",
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "estimand": "For each external cohort and method, choose the highest finite ROC threshold whose observed sensitivity is >=0.95; report the resulting specificity and NPV.",
                "interpretation": "These target-cohort-specific workpoints use target labels to locate the ROC operating point. They are descriptive responses to the requested sensitivity operating point and are not fixed-threshold zero-shot transfer results or deployable thresholds.",
                "fixed_source_threshold_results": "Preserved separately in the existing 1A.4/1B.1 outputs; not altered by this analysis.",
                "inputs": {str(CPTAC_PREDICTIONS): sha256(CPTAC_PREDICTIONS), str(PAIP_JOINED): sha256(PAIP_JOINED)},
                "cohort_counts": expected, "gpu_used": False, "manuscript_tex_modified": False}
    OUT_DIR.mkdir(parents=True, exist_ok=False)
    write_json(OUT_DIR / "protocol.json", protocol)
    (OUT_DIR / "workpoints.csv").write_text(result.to_csv(index=False, float_format="%.12g"), encoding="utf-8")
    summary = {"status": "EXTERNAL_95SENS_WORKPOINTS_COMPLETE", "n_rows": len(result),
               "cohorts": {name: {"n_methods": int(result.loc[result["cohort"].eq(name), "method"].nunique()),
                                   "n_patients": int(result.loc[result["cohort"].eq(name), "n"].iloc[0]),
                                   "positive": int(result.loc[result["cohort"].eq(name), "positive"].iloc[0])}
                           for name in result["cohort"].unique()},
               "outputs_sha256": {name: sha256(OUT_DIR / name) for name in ("protocol.json", "workpoints.csv")}}
    write_json(OUT_DIR / "summary.json", summary)
    write_json(OUT_DIR / "run_status.json", {**summary, "completed_utc": datetime.now(timezone.utc).isoformat()})
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
