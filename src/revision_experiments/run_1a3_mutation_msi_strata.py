#!/usr/bin/env python
"""MSI-stratified driver-gene AUCs and fold-level class counts."""

from __future__ import annotations

import hashlib
import json
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score


SCRIPT_DIR = Path(__file__).resolve().parent
REVISION_DIR = SCRIPT_DIR.parent
DRAFT_DIR = REVISION_DIR.parent
EVIDENCE_DIR = DRAFT_DIR / "evidence"
OUTPUT_DIR = REVISION_DIR / "wave1_local_stats" / "1A_3_mutation_msi_strata"
EXPECTED_FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
GENES = ["APC", "BRAF", "KRAS", "PIK3CA", "SMAD4", "TP53"]
METHODS = {"r2p_mil": "R2P-MIL", "tangle": "TANGLE", "abmil": "ABMIL", "wsi_only": "WSI-only"}
SUBGROUPS = ["ALL", "MSS", "MSI-H"]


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


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    status_path = OUTPUT_DIR / "run_status.json"
    label_path = EVIDENCE_DIR / "patient_reference" / "tcga_patient_labels_and_folds.csv"
    fold_path = EVIDENCE_DIR / "patient_reference" / "paired_5fold.csv"
    pred_dir = EVIDENCE_DIR / "extension_verified" / "verified_extension" / "mutation_predictions"
    input_paths = [label_path, fold_path] + [pred_dir / f"{gene.lower()}_{tag}.csv" for gene in GENES for tag in METHODS]
    protocol = {
        "experiment": "Wave 1A.3 MSI-stratified driver-gene OOF analysis",
        "created_utc": now_utc(),
        "data_scope": "Existing five-fold TCGA patient-level OOF predictions from extension_verified; no model fitting",
        "genes": GENES,
        "methods": list(METHODS.values()),
        "subgroups": SUBGROUPS,
        "metrics": "AUROC where both classes are present; positive/negative counts always reported",
        "fold_manifest_expected_sha256": EXPECTED_FOLD_SHA256,
        "input_sha256": {str(path): sha256(path) for path in input_paths},
        "software": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__},
        "gpu_used": False,
        "manuscript_tex_modified": False,
    }
    write_json(OUTPUT_DIR / "protocol.json", protocol)
    write_json(status_path, {"status": "running", "started_utc": now_utc(), "outputs": []})

    try:
        if sha256(fold_path).lower() != EXPECTED_FOLD_SHA256:
            raise ValueError("Locked fold manifest SHA-256 mismatch")
        labels = pd.read_csv(label_path)
        labels["case_id"] = labels["case_id"].astype(str).str.strip()
        labels["fold"] = pd.to_numeric(labels["fold"], errors="raise").astype(int)
        labels["msi_mantis"] = pd.to_numeric(labels["msi_mantis"], errors="coerce")
        for gene in GENES:
            col = f"mutation_{gene.lower()}"
            labels[col] = pd.to_numeric(labels[col], errors="coerce")
        if labels["case_id"].duplicated().any():
            raise ValueError("Patient label table contains duplicate case IDs")
        lock = pd.read_csv(fold_path)
        lock["case_id"] = lock["case_id"].astype(str).str.strip()
        lock["fold"] = pd.to_numeric(lock["fold"], errors="raise").astype(int)
        fold_lookup = lock.set_index("case_id")["fold"]

        metric_rows = []
        count_rows = []
        prediction_rows = []
        audit = {"gene_patient_counts": {}, "method_patient_counts": {}, "warnings": []}

        for gene in GENES:
            label_col = f"mutation_{gene.lower()}"
            method_frames = {}
            for tag, method in METHODS.items():
                path = pred_dir / f"{gene.lower()}_{tag}.csv"
                source = pd.read_csv(path)
                required = {"case_id", "fold", "y_true", "score"}
                if not required.issubset(source.columns):
                    raise ValueError(f"{path}: missing {sorted(required - set(source.columns))}")
                source = source[["case_id", "fold", "y_true", "score"]].copy()
                source["case_id"] = source["case_id"].astype(str).str.strip()
                source["fold"] = pd.to_numeric(source["fold"], errors="raise").astype(int)
                source["y_true"] = pd.to_numeric(source["y_true"], errors="raise")
                source["score"] = pd.to_numeric(source["score"], errors="raise")
                if source["case_id"].duplicated().any() or not np.isfinite(source[["y_true", "score"]].to_numpy()).all():
                    raise ValueError(f"{path}: duplicate patient or non-finite prediction")
                if not set(source["case_id"]).issubset(set(fold_lookup.index)):
                    raise ValueError(f"{method}/{gene}: patient outside locked outer-fold manifest")
                expected_fold = source["case_id"].map(fold_lookup).astype(int).to_numpy()
                if not np.array_equal(source["fold"].to_numpy(), expected_fold):
                    raise ValueError(f"{method}/{gene}: fold mismatch")
                label_subset = labels[["case_id", "fold", "msi_mantis", label_col]].rename(columns={"fold": "fold_label"})
                source = source.merge(label_subset, on="case_id", how="left", validate="one_to_one")
                if not np.array_equal(source["fold"].to_numpy(), source["fold_label"].to_numpy()):
                    raise ValueError(f"{method}/{gene}: fold differs from patient label table")
                if source[label_col].isna().any():
                    raise ValueError(f"{method}/{gene}: prediction case lacks mutation label")
                if not np.array_equal(source["y_true"].to_numpy(), source[label_col].to_numpy()):
                    raise ValueError(f"{method}/{gene}: prediction truth differs from label table")
                if not set(source["y_true"].unique()).issubset({0.0, 1.0}):
                    raise ValueError(f"{method}/{gene}: mutation label not binary")
                source["method"] = method
                source["gene"] = gene
                source["msi_status"] = source["msi_mantis"].map({0.0: "MSS", 1.0: "MSI-H"}).fillna("MSI-status-missing")
                method_frames[method] = source

            shared = set.intersection(*(set(frame["case_id"]) for frame in method_frames.values()))
            if not shared:
                raise ValueError(f"No common patients across methods for {gene}")
            for method, frame in method_frames.items():
                frame = frame.loc[frame["case_id"].isin(shared)].copy().sort_values("case_id")
                method_frames[method] = frame
                audit["method_patient_counts"][f"{gene}/{method}"] = int(len(frame))
                if frame["y_true"].sum() == 0 or frame["y_true"].sum() == len(frame):
                    raise ValueError(f"{gene}/{method}: pooled endpoint has a single class")
                for subgroup in SUBGROUPS:
                    if subgroup == "ALL":
                        sub = frame
                    elif subgroup == "MSS":
                        sub = frame.loc[frame["msi_status"].eq("MSS")]
                    else:
                        sub = frame.loc[frame["msi_status"].eq("MSI-H")]
                    positives = int(sub["y_true"].sum())
                    negatives = int(len(sub) - positives)
                    auc = float(roc_auc_score(sub["y_true"], sub["score"])) if positives > 0 and negatives > 0 else None
                    metric_rows.append({
                        "gene": gene,
                        "method": method,
                        "subgroup": subgroup,
                        "n": int(len(sub)),
                        "positive": positives,
                        "negative": negatives,
                        "auc": auc,
                        "status": "ok" if auc is not None else "undefined_single_class",
                    })
                for fold, fold_group in frame.groupby("fold", sort=True):
                    for subgroup in SUBGROUPS:
                        if subgroup == "ALL":
                            sub = fold_group
                        elif subgroup == "MSS":
                            sub = fold_group.loc[fold_group["msi_status"].eq("MSS")]
                        else:
                            sub = fold_group.loc[fold_group["msi_status"].eq("MSI-H")]
                        positives = int(sub["y_true"].sum())
                        count_rows.append({
                            "gene": gene,
                            "method": method,
                            "fold": int(fold),
                            "subgroup": subgroup,
                            "n": int(len(sub)),
                            "positive": positives,
                            "negative": int(len(sub) - positives),
                            "status": "ok" if len(sub) else "no_patients",
                        })
                prediction_rows.extend(frame[["case_id", "gene", "method", "fold", "msi_status", "y_true", "score"]].to_dict("records"))

            r2p = method_frames["R2P-MIL"].set_index("case_id")["y_true"]
            audit["gene_patient_counts"][gene] = {
                "n_common": int(len(shared)),
                "positive": int(r2p.sum()),
                "negative": int(len(r2p) - r2p.sum()),
                "msi_h": int(method_frames["R2P-MIL"]["msi_status"].eq("MSI-H").sum()),
                "mss": int(method_frames["R2P-MIL"]["msi_status"].eq("MSS").sum()),
                "msi_unknown": int(method_frames["R2P-MIL"]["msi_status"].eq("MSI-status-missing").sum()),
            }

        metrics_df = pd.DataFrame(metric_rows)
        counts_df = pd.DataFrame(count_rows)
        predictions_df = pd.DataFrame(prediction_rows)
        metrics_df.to_csv(OUTPUT_DIR / "metrics.csv", index=False, float_format="%.10g")
        counts_df.to_csv(OUTPUT_DIR / "fold_class_counts.csv", index=False)
        predictions_df.to_csv(OUTPUT_DIR / "predictions.csv", index=False, float_format="%.10g")
        audit.update({
            "experiment": protocol["experiment"],
            "completed_utc": now_utc(),
            "fold_manifest_sha256_verified": sha256(fold_path),
            "metric_rows": int(len(metrics_df)),
            "fold_count_rows": int(len(counts_df)),
            "prediction_rows": int(len(predictions_df)),
            "important_caveat": "MSI-stratified AUCs can be undefined for low-prevalence gene-by-subgroup combinations; these are explicitly marked rather than imputed.",
        })
        write_json(OUTPUT_DIR / "summary.json", audit)
        write_json(status_path, {
            "status": "completed",
            "started_utc": json.loads(status_path.read_text(encoding="utf-8"))["started_utc"],
            "completed_utc": now_utc(),
            "outputs": ["protocol.json", "run_status.json", "metrics.csv", "fold_class_counts.csv", "predictions.csv", "summary.json"],
            "error": None,
        })
        print(json.dumps(audit, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        write_json(status_path, {"status": "failed", "failed_utc": now_utc(), "error_type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
