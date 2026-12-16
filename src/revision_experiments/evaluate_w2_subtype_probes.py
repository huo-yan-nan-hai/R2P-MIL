#!/usr/bin/env python3
"""Nested outer-fold probes for source-defined TCGA CRC molecular subtypes."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
                             brier_score_loss, confusion_matrix, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent
REVISION = HERE.parent
PAPER = REVISION.parent
EMBED_DIR = REVISION / "wave1_zero_shot" / "1B_5_tcga_frozen_embeddings"
LABEL_FILE = PAPER / "evidence" / "uni2h_snapshot" / "locked_patient_labels.csv"
FOLD_FILE = PAPER / "evidence" / "patient_reference" / "paired_5fold.csv"
OUT_DIR = REVISION / "wave2_local_stats" / "w2_2_source_defined_subtype_probes"
FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
SEED = 20260715
C_GRID = np.logspace(-3, 3, 7)
METHODS = {"R2P-MIL": "r2p_mil", "w/o Pathway": "wo_pathway",
           "TANGLE": "tangle", "Shuffled RNA": "shuffled_rna"}
TASKS = {
    "CIN_vs_non_CIN": ("cbio_cin_vs_non_cin_label", "non_CIN"),
    "MSI_vs_non_MSI": ("cbio_msi_vs_non_msi_label", "MSI_subtype"),
    "GS_vs_CIN": ("cbio_gs_vs_cin_label", "GS"),
}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def probe_one(method: str, task: str, target: pd.DataFrame,
              embeddings: dict[str, dict[str, np.ndarray]], row_index: dict[str, int]):
    predictions, metrics, supports = [], [], []
    for fold in range(5):
        train = target.loc[target["fold"].ne(fold)].sort_values("case_id")
        test = target.loc[target["fold"].eq(fold)].sort_values("case_id")
        y_train = train["y"].to_numpy(dtype=int)
        y_test = test["y"].to_numpy(dtype=int)
        if len(np.unique(y_train)) != 2 or len(np.unique(y_test)) != 2 or min(np.bincount(y_train)) < 3:
            raise ValueError(f"Insufficient stratified class support for {task}/fold{fold}")
        matrix = embeddings[method][str(fold)]
        x_train = matrix[[row_index[str(c)] for c in train["case_id"]]]
        x_test = matrix[[row_index[str(c)] for c in test["case_id"]]]
        cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED + fold)
        estimator = Pipeline([
            ("scale", StandardScaler()),
            ("logistic", LogisticRegression(class_weight="balanced", max_iter=5000)),
        ])
        search = GridSearchCV(estimator, {"logistic__C": C_GRID}, scoring="roc_auc", cv=cv,
                              refit=True, n_jobs=1, error_score="raise")
        search.fit(x_train, y_train)
        probability = search.best_estimator_.predict_proba(x_test)[:, 1]
        prediction = (probability >= 0.5).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_test, prediction, labels=[0, 1]).ravel()
        auc = float(roc_auc_score(y_test, probability))
        ap = float(average_precision_score(y_test, probability))
        metrics.append({"method": method, "task": task, "fold": fold, "n_test": len(test),
                        "n_positive": int(y_test.sum()), "n_negative": int(len(y_test) - y_test.sum()),
                        "auroc": auc, "auprc": ap, "brier": float(brier_score_loss(y_test, probability)),
                        "accuracy_at_0_5": float(accuracy_score(y_test, prediction)),
                        "balanced_accuracy_at_0_5": float(balanced_accuracy_score(y_test, prediction)),
                        "sensitivity_at_0_5": float(tp / (tp + fn)) if tp + fn else float("nan"),
                        "specificity_at_0_5": float(tn / (tn + fp)) if tn + fp else float("nan"),
                        "selected_C": float(search.best_params_["logistic__C"])})
        supports.append({"task": task, "fold": fold, "n_train": len(train), "train_positive": int(y_train.sum()),
                         "train_negative": int(len(train) - y_train.sum()), "n_test": len(test),
                         "test_positive": int(y_test.sum()), "test_negative": int(len(test) - y_test.sum())})
        predictions.extend({"method": method, "task": task, "fold": fold, "case_id": str(case),
                            "y_true": int(y), "probability": float(p), "prediction_at_0_5": int(yhat)}
                           for case, y, p, yhat in zip(test["case_id"], y_test, probability, prediction))
    return predictions, metrics, supports


def main() -> None:
    if OUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite Wave 2 subtype output: {OUT_DIR}")
    required = [EMBED_DIR / "protocol.json", EMBED_DIR / "summary.json", EMBED_DIR / "run_status.json",
                EMBED_DIR / "embeddings.npz", EMBED_DIR / "patient_index.csv", LABEL_FILE, FOLD_FILE]
    if any(not path.is_file() for path in required):
        raise FileNotFoundError("Missing frozen embedding, fold, or locked subtype-label artifact")
    if sha256(FOLD_FILE) != FOLD_SHA256:
        raise ValueError("Locked five-fold assignment hash changed")
    embedding_protocol = json.loads((EMBED_DIR / "protocol.json").read_text(encoding="utf-8"))
    embedding_summary = json.loads((EMBED_DIR / "summary.json").read_text(encoding="utf-8"))
    embedding_status = json.loads((EMBED_DIR / "run_status.json").read_text(encoding="utf-8"))
    if embedding_protocol.get("status") != "LOCKED_BEFORE_FROZEN_IMAGE_EMBEDDING_EXPORT":
        raise ValueError("Frozen embedding extraction protocol is not locked")
    if embedding_summary.get("status") != "TCGA_FROZEN_IMAGE_EMBEDDINGS_COMPLETE" or embedding_status.get("labels_read") is not False:
        raise ValueError("Frozen embeddings are incomplete or labels were read during extraction")
    if sha256(EMBED_DIR / "embeddings.npz") != embedding_summary.get("embeddings_npz_sha256"):
        raise ValueError("Frozen embedding archive hash mismatch")

    OUT_DIR.mkdir(parents=True, exist_ok=False)
    protocol = {
        "status": "LOCKED_BEFORE_SUBTYPE_LABEL_EVALUATION",
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "analysis": "Nested 3-fold linear probes on frozen WSI representations for source-defined TCGA CRC subtype endpoints",
        "outer_fold_sha256": FOLD_SHA256,
        "embedding_archive_sha256": sha256(EMBED_DIR / "embeddings.npz"),
        "embedding_extraction_label_free": True,
        "methods": list(METHODS), "tasks": TASKS,
        "positive_class": {"CIN_vs_non_CIN": "non_CIN", "MSI_vs_non_MSI": "MSI_subtype", "GS_vs_CIN": "GS"},
        "probe": {"model": "StandardScaler + class-balanced L2 logistic regression",
                  "C_grid": C_GRID.tolist(), "selection": "3-fold stratified CV within outer-training cases by ROC-AUC"},
        "outer_summary": "unweighted mean and sample SD over five fold metrics; pooled OOF metrics are secondary",
        "threshold_metrics": "secondary descriptive metrics at probability 0.5; threshold was not tuned",
        "label_file_sha256": sha256(LABEL_FILE), "fold_file_sha256": sha256(FOLD_FILE),
        "POLE": "not probed because only five labeled cases are present; report support only",
        "CMS1_to_CMS4": "not evaluated; no CMS1-4 source labels are present in the locked evidence snapshot",
        "HEST": "excluded from Project II per project scope; no HEST labels or features used",
        "outer_test_labels_used_for_fit": False,
    }
    write_json(OUT_DIR / "protocol.json", protocol)
    write_json(OUT_DIR / "run_status.json", {"status": "LABEL_EVALUATION_RUNNING", "labels_read": True,
                                                "protocol_sha256": sha256(OUT_DIR / "protocol.json")})
    try:
        folds = pd.read_csv(FOLD_FILE, dtype={"case_id": str})
        labels = pd.read_csv(LABEL_FILE, dtype={"case_id": str})
        if len(folds) != 344 or len(labels) != 344 or labels["case_id"].duplicated().any():
            raise ValueError("Locked folds and subtype labels are not 344 unique patients")
        if not labels["case_id"].equals(folds["case_id"]):
            labels = labels.set_index("case_id").loc[folds["case_id"]].reset_index()
        if not pd.to_numeric(labels["fold"], errors="raise").astype(int).equals(folds["fold"].astype(int)):
            raise ValueError("Locked label file and five-fold assignment disagree")
        index_frame = pd.read_csv(EMBED_DIR / "patient_index.csv", dtype={"case_id": str})
        if set(index_frame["case_id"]) != set(folds["case_id"]) or len(index_frame) != 344:
            raise ValueError("Frozen embedding patient index does not match locked cases")
        row_index = {case: i for i, case in enumerate(index_frame["case_id"].astype(str))}
        embeddings = {method: {} for method in METHODS}
        with np.load(EMBED_DIR / "embeddings.npz", allow_pickle=False) as archive:
            if list(archive["case_ids"].astype(str)) != index_frame["case_id"].astype(str).tolist():
                raise ValueError("Embedding row order differs from patient index")
            for method, slug in METHODS.items():
                for fold in range(5):
                    values = np.asarray(archive[f"{slug}_fold{fold}"], dtype=np.float32)
                    if values.shape[0] != 344 or not np.isfinite(values).all():
                        raise ValueError(f"Invalid representation matrix {method}/fold{fold}")
                    embeddings[method][str(fold)] = values

        support_rows = []
        target_map = {}
        for task, (label_col, positive_name) in TASKS.items():
            name_col = label_col.replace("_label", "_label_name")
            values = pd.to_numeric(labels[label_col], errors="coerce")
            names = labels[name_col].astype(str)
            valid = values.notna()
            if not set(values.loc[valid].astype(int).unique()).issubset({0, 1}):
                raise ValueError(f"{task} is not binary-coded")
            if not names.loc[valid & values.eq(1)].eq(positive_name).all():
                raise ValueError(f"Positive-code/name mismatch for {task}")
            target = pd.DataFrame({"case_id": labels.loc[valid, "case_id"].astype(str),
                                   "fold": labels.loc[valid, "fold"].astype(int),
                                   "y": values.loc[valid].astype(int)}).reset_index(drop=True)
            if target["case_id"].duplicated().any():
                raise ValueError(f"Duplicate patient labels for {task}")
            target_map[task] = target
            for fold, group in target.groupby("fold", sort=True):
                support_rows.append({"task": task, "fold": int(fold), "n": len(group),
                                     "positive": int(group["y"].sum()), "negative": int(len(group) - group["y"].sum()),
                                     "positive_class": positive_name})

        predictions, metrics, train_test_support = [], [], []
        for method in METHODS:
            for task, target in target_map.items():
                p, m, s = probe_one(method, task, target, embeddings, row_index)
                predictions.extend(p)
                metrics.extend(m)
                train_test_support.extend(s)
        pred_frame = pd.DataFrame(predictions)
        metric_frame = pd.DataFrame(metrics)
        fivefold_rows, pooled_rows = [], []
        for (method, task), group in metric_frame.groupby(["method", "task"], sort=False):
            summary = {"method": method, "task": task, "n_folds": int(group["fold"].nunique()),
                       "n_test_total": int(group["n_test"].sum())}
            for metric in ("auroc", "auprc", "brier", "balanced_accuracy_at_0_5", "sensitivity_at_0_5", "specificity_at_0_5"):
                vals = group[metric].to_numpy(dtype=float)
                summary[f"{metric}_mean"] = float(np.nanmean(vals))
                summary[f"{metric}_sd"] = float(np.nanstd(vals, ddof=1))
            fivefold_rows.append(summary)
            joined = pred_frame.loc[pred_frame["method"].eq(method) & pred_frame["task"].eq(task)]
            pooled_rows.append({"method": method, "task": task, "n": len(joined),
                                "n_positive": int(joined["y_true"].sum()),
                                "auroc_pooled_oof": float(roc_auc_score(joined["y_true"], joined["probability"])),
                                "auprc_pooled_oof": float(average_precision_score(joined["y_true"], joined["probability"])),
                                "brier_pooled_oof": float(brier_score_loss(joined["y_true"], joined["probability"]))})

        subtype_name = labels["cbio_merged_subtype_label_name"].fillna("").astype(str)
        pole_n = int(subtype_name.eq("POLE").sum())
        cms_columns = [c for c in labels.columns if c.lower().startswith("cms") or "consensus_molecular" in c.lower()]
        availability = pd.DataFrame([
            {"endpoint": task, "status": "evaluated", "n_labeled": len(target_map[task]),
             "positive": int(target_map[task]["y"].sum()), "negative": int(len(target_map[task]) - target_map[task]["y"].sum())}
            for task in TASKS
        ] + [
            {"endpoint": "POLE_vs_rest", "status": "support_only_not_probed", "n_labeled": pole_n,
             "positive": pole_n, "negative": 344 - pole_n},
            {"endpoint": "CMS1_to_CMS4", "status": "not_available_in_locked_evidence", "n_labeled": 0,
             "positive": np.nan, "negative": np.nan},
        ])
        if cms_columns:
            raise ValueError(f"Unexpected CMS columns discovered; protocol must be reviewed: {cms_columns}")

        pred_frame.to_csv(OUT_DIR / "oof_predictions.csv", index=False, float_format="%.12g")
        metric_frame.to_csv(OUT_DIR / "metrics_by_fold.csv", index=False, float_format="%.12g")
        pd.DataFrame(fivefold_rows).to_csv(OUT_DIR / "five_fold_summary.csv", index=False, float_format="%.12g")
        pd.DataFrame(pooled_rows).to_csv(OUT_DIR / "pooled_oof_summary.csv", index=False, float_format="%.12g")
        pd.DataFrame(support_rows).to_csv(OUT_DIR / "class_support_by_fold.csv", index=False)
        pd.DataFrame(train_test_support).to_csv(OUT_DIR / "train_test_support_by_fold.csv", index=False)
        availability.to_csv(OUT_DIR / "endpoint_availability.csv", index=False)
        outputs = {p.name: sha256(p) for p in sorted(OUT_DIR.iterdir())
                   if p.is_file() and p.name not in {"summary.json", "run_status.json"}}
        summary = {"status": "W2_SUBTYPE_PROBES_COMPLETE", "n_patients": 344,
                   "n_prediction_rows": len(pred_frame), "n_fold_metric_rows": len(metric_frame),
                   "n_methods": len(METHODS), "n_tasks_evaluated": len(TASKS), "pole_positive_cases": pole_n,
                   "cms_labels_available": False, "outer_test_labels_used_for_fit": False,
                   "five_fold_summary": fivefold_rows, "pooled_oof_summary": pooled_rows,
                   "output_sha256": outputs}
        write_json(OUT_DIR / "summary.json", summary)
        write_json(OUT_DIR / "run_status.json", {"status": summary["status"], "finished_at_utc": datetime.now(timezone.utc).isoformat(),
                                                  "labels_read": True, "outer_test_labels_used_for_fit": False,
                                                  "protocol_sha256": sha256(OUT_DIR / "protocol.json"),
                                                  "output_sha256": outputs})
        print(json.dumps(summary, indent=2, allow_nan=False), flush=True)
    except Exception as exc:
        write_json(OUT_DIR / "run_status.json", {"status": "FAILED", "error": f"{type(exc).__name__}: {exc}",
                                                  "protocol_sha256": sha256(OUT_DIR / "protocol.json")})
        raise


if __name__ == "__main__":
    main()
