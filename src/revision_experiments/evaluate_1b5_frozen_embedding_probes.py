#!/usr/bin/env python3
"""Nested patient-level probes on frozen pretraining embeddings; TITAN is a locked comparator."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import mean_squared_error, roc_auc_score
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent
PAPER = HERE.parents[1]
REVISION = HERE.parent
EMBED_DIR = REVISION / "wave1_zero_shot" / "1B_5_tcga_frozen_embeddings"
LABEL_FILE = PAPER / "evidence" / "patient_reference" / "tcga_patient_labels_and_folds.csv"
FOLD_FILE = PAPER / "evidence" / "patient_reference" / "paired_5fold.csv"
TITAN_PREDICTIONS = PAPER / "evidence" / "titan_public" / "evaluation_20261009" / "titan_oof_predictions.csv"
TITAN_METRICS = PAPER / "evidence" / "titan_public" / "evaluation_20261009" / "titan_fold_metrics.csv"
OUT_DIR = REVISION / "wave1_local_stats" / "1B_5_frozen_embedding_probes"
FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
SEED = 20260715
C_GRID = np.logspace(-3, 3, 7)
ALPHA_GRID = np.logspace(-4, 4, 17)
METHODS = {"R2P-MIL": "r2p_mil", "w/o Pathway": "wo_pathway",
           "TANGLE": "tangle", "Shuffled RNA": "shuffled_rna"}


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


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (method, task), group in metrics.groupby(["method", "task"], sort=False):
        row = {"method": method, "task": task, "n_folds": int(group["fold"].nunique()),
               "n_total_test": int(group["n_test"].sum())}
        columns = [c for c in ("auc", "pearson_r", "spearman_rho", "rmse") if c in group and group[c].notna().any()]
        for column in columns:
            row[f"{column}_mean"] = float(group[column].mean())
            row[f"{column}_sd"] = float(group[column].std(ddof=1))
        rows.append(row)
    return pd.DataFrame(rows)


def binary_probe(method: str, task: str, target: pd.DataFrame, embeddings: dict[str, dict[str, np.ndarray]],
                 index: dict[str, int]) -> tuple[list[dict], list[dict]]:
    prediction_rows, metric_rows = [], []
    for fold in range(5):
        train = target.loc[target["fold"] != fold].sort_values("case_id")
        test = target.loc[target["fold"] == fold].sort_values("case_id")
        matrix = embeddings[method][str(fold)]
        x_train = matrix[[index[str(c)] for c in train["case_id"]]]
        x_test = matrix[[index[str(c)] for c in test["case_id"]]]
        y_train = train["y"].astype(int).to_numpy()
        y_test = test["y"].astype(int).to_numpy()
        inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED + fold)
        estimator = Pipeline([
            ("scale", StandardScaler()),
            ("logistic", LogisticRegression(class_weight="balanced", max_iter=5000)),
        ])
        search = GridSearchCV(estimator, {"logistic__C": C_GRID}, scoring="roc_auc", cv=inner,
                              refit=True, n_jobs=1, error_score="raise")
        search.fit(x_train, y_train)
        score = search.best_estimator_.decision_function(x_test)
        metric_rows.append({"method": method, "task": task, "fold": fold, "n_test": len(test),
                            "n_positive": int(y_test.sum()), "auc": float(roc_auc_score(y_test, score)),
                            "selected_C": float(search.best_params_["logistic__C"])})
        prediction_rows.extend({"method": method, "task": task, "fold": fold, "case_id": str(case),
                                "y_true": int(y), "score": float(value), "prediction": np.nan}
                               for case, y, value in zip(test["case_id"], y_test, score))
    return prediction_rows, metric_rows


def continuous_probe(method: str, target: pd.DataFrame, embeddings: dict[str, dict[str, np.ndarray]],
                     index: dict[str, int]) -> tuple[list[dict], list[dict]]:
    prediction_rows, metric_rows = [], []
    for fold in range(5):
        train = target.loc[target["fold"] != fold].sort_values("case_id")
        test = target.loc[target["fold"] == fold].sort_values("case_id")
        matrix = embeddings[method][str(fold)]
        x_train = matrix[[index[str(c)] for c in train["case_id"]]]
        x_test = matrix[[index[str(c)] for c in test["case_id"]]]
        y_train = train["y"].to_numpy(dtype=float)
        y_test = test["y"].to_numpy(dtype=float)
        inner = KFold(n_splits=3, shuffle=True, random_state=SEED + fold)
        estimator = Pipeline([("scale", StandardScaler()), ("ridge", Ridge(solver="svd"))])
        search = GridSearchCV(estimator, {"ridge__alpha": ALPHA_GRID}, scoring="neg_mean_squared_error",
                              cv=inner, refit=True, n_jobs=1, error_score="raise")
        search.fit(x_train, y_train)
        prediction = search.best_estimator_.predict(x_test)
        metric_rows.append({"method": method, "task": "continuous_tmb_log1p", "fold": fold,
                            "n_test": len(test), "n_positive": np.nan,
                            "pearson_r": float(pearsonr(y_test, prediction).statistic),
                            "spearman_rho": float(spearmanr(y_test, prediction).statistic),
                            "rmse": float(mean_squared_error(y_test, prediction) ** 0.5),
                            "selected_alpha": float(search.best_params_["ridge__alpha"])})
        prediction_rows.extend({"method": method, "task": "continuous_tmb_log1p", "fold": fold,
                                "case_id": str(case), "y_true": float(y), "score": np.nan,
                                "prediction": float(value)}
                               for case, y, value in zip(test["case_id"], y_test, prediction))
    return prediction_rows, metric_rows


def main() -> None:
    if OUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite probe output: {OUT_DIR}")
    required = [EMBED_DIR / "protocol.json", EMBED_DIR / "summary.json", EMBED_DIR / "run_status.json",
                EMBED_DIR / "embeddings.npz", EMBED_DIR / "patient_index.csv", LABEL_FILE, FOLD_FILE,
                TITAN_PREDICTIONS, TITAN_METRICS]
    if any(not path.is_file() for path in required):
        raise FileNotFoundError("A frozen embedding, protocol, fold, label, or TITAN reference artifact is missing")
    embedding_protocol = json.loads((EMBED_DIR / "protocol.json").read_text(encoding="utf-8"))
    embedding_summary = json.loads((EMBED_DIR / "summary.json").read_text(encoding="utf-8"))
    embedding_status = json.loads((EMBED_DIR / "run_status.json").read_text(encoding="utf-8"))
    if embedding_protocol.get("status") != "LOCKED_BEFORE_FROZEN_IMAGE_EMBEDDING_EXPORT":
        raise ValueError("Frozen image embedding protocol was not locked before extraction")
    if embedding_summary.get("status") != "TCGA_FROZEN_IMAGE_EMBEDDINGS_COMPLETE" or embedding_status.get("labels_read") is not False:
        raise ValueError("Frozen embedding extraction is incomplete or labels were read during extraction")
    if sha256(EMBED_DIR / "embeddings.npz") != embedding_summary.get("embeddings_npz_sha256"):
        raise ValueError("Frozen embeddings archive hash mismatch")
    if sha256(FOLD_FILE) != FOLD_SHA256:
        raise ValueError("Locked fold file hash changed")

    # Lock the probe protocol before opening the patient outcome table.
    OUT_DIR.mkdir(parents=True, exist_ok=False)
    probe_protocol = {
        "status": "LOCKED_BEFORE_LABEL_EVALUATION",
        "locked_at_utc": datetime.now(timezone.utc).isoformat(),
        "analysis": "nested 3-fold linear probes on frozen molecular-pretraining image embeddings",
        "outer_fold_sha256": FOLD_SHA256, "embedding_archive_sha256": sha256(EMBED_DIR / "embeddings.npz"),
        "methods": [*METHODS, "TITAN"], "tasks": ["msi_mantis", "continuous_tmb_log1p"],
        "classification_probe": {"model": "StandardScaler + class-balanced L2 logistic regression",
                                  "C_grid": C_GRID.tolist(),
                                  "selection": "3-fold stratified CV within outer-training patients; ROC-AUC"},
        "continuous_probe": {"model": "StandardScaler + Ridge(solver=svd)", "alpha_grid": ALPHA_GRID.tolist(),
                             "selection": "3-fold CV within outer-training patients; log1p(TMB) MSE"},
        "inner_cv_seed": SEED, "reported_primary_summary": "unweighted mean and sample SD across five outer-fold metrics",
        "titan_reference_predictions_sha256": sha256(TITAN_PREDICTIONS),
        "titan_reference_metrics_sha256": sha256(TITAN_METRICS),
        "label_file": str(LABEL_FILE), "label_file_sha256": sha256(LABEL_FILE),
        "external_labels_used_for_probe_fit": False,
    }
    write_json(OUT_DIR / "protocol.json", probe_protocol)
    write_json(OUT_DIR / "run_status.json", {"status": "LABEL_EVALUATION_RUNNING", "labels_read": True,
                                                "protocol_sha256": sha256(OUT_DIR / "protocol.json")})
    try:
        folds = pd.read_csv(FOLD_FILE, dtype={"case_id": str})
        labels = pd.read_csv(LABEL_FILE, usecols=["case_id", "fold", "msi_mantis", "tmb_continuous"],
                             dtype={"case_id": str})
        if len(folds) != 344 or len(labels) != 344 or labels["case_id"].duplicated().any():
            raise ValueError("Reference labels/folds are not 344 unique paired patients")
        if not labels["case_id"].equals(folds["case_id"]):
            labels = labels.set_index("case_id").loc[folds["case_id"]].reset_index()
        if not labels["fold"].astype(int).equals(folds["fold"].astype(int)):
            raise ValueError("Patient reference and locked folds disagree")
        labels["msi_mantis"] = pd.to_numeric(labels["msi_mantis"], errors="coerce")
        labels["tmb_continuous"] = pd.to_numeric(labels["tmb_continuous"], errors="coerce")

        patient_index = pd.read_csv(EMBED_DIR / "patient_index.csv", dtype={"case_id": str})
        if len(patient_index) != 344 or patient_index["case_id"].duplicated().any():
            raise ValueError("Frozen embedding patient index is not one-to-one")
        if set(patient_index["case_id"]) != set(folds["case_id"]):
            raise ValueError("Embedding cases differ from the locked fold cases")
        case_ids = patient_index["case_id"].tolist()
        row_index = {case: idx for idx, case in enumerate(case_ids)}
        with np.load(EMBED_DIR / "embeddings.npz", allow_pickle=False) as archive:
            if list(archive["case_ids"].astype(str)) != case_ids:
                raise ValueError("Embedding archive row order differs from patient index")
            embeddings = {method: {} for method in METHODS}
            for method, slug in METHODS.items():
                for fold in range(5):
                    matrix = np.asarray(archive[f"{slug}_fold{fold}"], dtype=np.float32)
                    if matrix.shape[0] != 344 or not np.isfinite(matrix).all():
                        raise ValueError(f"Invalid frozen representation: {method}/fold{fold}")
                    embeddings[method][str(fold)] = matrix

        targets = {
            "msi_mantis": labels.loc[labels["msi_mantis"].notna(), ["case_id", "fold", "msi_mantis"]]
                          .rename(columns={"msi_mantis": "y"}).reset_index(drop=True),
            "continuous_tmb_log1p": labels.loc[labels["tmb_continuous"].notna(), ["case_id", "fold", "tmb_continuous"]]
                                    .rename(columns={"tmb_continuous": "y"}).reset_index(drop=True),
        }
        titan_predictions = pd.read_csv(TITAN_PREDICTIONS, dtype={"case_id": str})
        titan_predictions = titan_predictions.loc[titan_predictions["task"].isin(targets)].copy()
        titan_predictions["task"] = titan_predictions["task"].replace({"continuous_tmb_log1p": "continuous_tmb_log1p"})
        titan_predictions["fold"] = pd.to_numeric(titan_predictions["fold"], errors="raise").astype(int)
        for task, target in targets.items():
            target = target.copy()
            target["fold"] = target["fold"].astype(int)
            if task == "msi_mantis":
                if not set(target["y"].astype(int).unique()).issubset({0, 1}):
                    raise ValueError("MSI Mantis labels are not binary")
            ref = titan_predictions.loc[titan_predictions["task"] == task]
            if set(ref["case_id"]) != set(target["case_id"]):
                raise ValueError(f"TITAN reference patients differ for {task}")
            joined = target.merge(ref[["case_id", "fold", "y_true"]], on="case_id", suffixes=("", "_titan"), validate="one_to_one")
            if not joined["fold"].equals(joined["fold_titan"].astype(int)) or not np.allclose(joined["y"], joined["y_true"]):
                raise ValueError(f"TITAN patient labels/folds differ for {task}")

        prediction_rows, metric_rows = [], []
        for method in METHODS:
            p, m = binary_probe(method, "msi_mantis", targets["msi_mantis"], embeddings, row_index)
            prediction_rows.extend(p)
            metric_rows.extend(m)
            p, m = continuous_probe(method, targets["continuous_tmb_log1p"], embeddings, row_index)
            prediction_rows.extend(p)
            metric_rows.extend(m)

        # TITAN predictions were generated with the exact same nested probe protocol.
        for task in ("msi_mantis", "continuous_tmb_log1p"):
            ref = titan_predictions.loc[titan_predictions["task"] == task]
            for fold, group in ref.groupby("fold", sort=True):
                if task == "msi_mantis":
                    y = group["y_true"].astype(int).to_numpy()
                    score = group["score"].to_numpy(dtype=float)
                    metric_rows.append({"method": "TITAN", "task": task, "fold": int(fold),
                                        "n_test": len(group), "n_positive": int(y.sum()),
                                        "auc": float(roc_auc_score(y, score)),
                                        "selected_C": np.nan})
                else:
                    y = group["y_true"].to_numpy(dtype=float)
                    prediction = group["prediction"].to_numpy(dtype=float)
                    metric_rows.append({"method": "TITAN", "task": task, "fold": int(fold),
                                        "n_test": len(group), "n_positive": np.nan,
                                        "pearson_r": float(pearsonr(y, prediction).statistic),
                                        "spearman_rho": float(spearmanr(y, prediction).statistic),
                                        "rmse": float(mean_squared_error(y, prediction) ** 0.5),
                                        "selected_alpha": np.nan})
                prediction_rows.extend({"method": "TITAN", "task": task, "fold": int(fold),
                                        "case_id": str(row.case_id), "y_true": float(row.y_true),
                                        "score": float(row.score) if pd.notna(row.score) else np.nan,
                                        "prediction": float(row.prediction) if pd.notna(row.prediction) else np.nan}
                                       for row in group.itertuples(index=False))

        predictions = pd.DataFrame(prediction_rows)
        metrics = pd.DataFrame(metric_rows)
        if predictions.duplicated(["method", "task", "fold", "case_id"]).any():
            raise ValueError("Duplicate patient-level outer-fold predictions")
        expected_predictions = sum(len(targets[t]) for t in targets) * (len(METHODS) + 1)
        if len(predictions) != expected_predictions or len(metrics) != 5 * (len(METHODS) + 1) * 2:
            raise ValueError("Probe prediction/metric coverage is incomplete")
        summary = summarize(metrics)
        predictions.to_csv(OUT_DIR / "predictions.csv", index=False, float_format="%.12g")
        metrics.to_csv(OUT_DIR / "metrics.csv", index=False, float_format="%.12g")
        summary.to_csv(OUT_DIR / "summary.csv", index=False, float_format="%.12g")
        result = {
            "status": "TCGA_FROZEN_EMBEDDING_PROBES_COMPLETE",
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "n_msi_patients": len(targets["msi_mantis"]), "n_tmb_patients": len(targets["continuous_tmb_log1p"]),
            "n_methods": len(METHODS) + 1, "n_predictions": len(predictions), "n_fold_metrics": len(metrics),
            "labels_read_after_frozen_embeddings": True,
            "metrics_sha256": sha256(OUT_DIR / "metrics.csv"),
            "predictions_sha256": sha256(OUT_DIR / "predictions.csv"),
            "summary_csv_sha256": sha256(OUT_DIR / "summary.csv"),
            "protocol_sha256": sha256(OUT_DIR / "protocol.json"),
            "interpretation_boundary": "Probe scores are internal held-out patient results; no downstream labels were used to alter the frozen encoders.",
        }
        write_json(OUT_DIR / "summary.json", result)
        write_json(OUT_DIR / "run_status.json", {"status": result["status"],
                                                   "finished_at_utc": result["finished_at_utc"],
                                                   "labels_read_after_embeddings": True,
                                                   "n_predictions": len(predictions), "n_fold_metrics": len(metrics),
                                                   "protocol_sha256": result["protocol_sha256"]})
        print(summary.to_string(index=False), flush=True)
    except Exception as exc:
        write_json(OUT_DIR / "run_status.json", {"status": "FAILED_FROZEN_EMBEDDING_PROBES",
                                                   "failed_at_utc": datetime.now(timezone.utc).isoformat(),
                                                   "error": str(exc)})
        raise


if __name__ == "__main__":
    main()
