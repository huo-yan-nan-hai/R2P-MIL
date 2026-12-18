#!/usr/bin/env python3
"""Fit fold-safe MSI/TMB probes on frozen 20-pathway routing readouts."""
from __future__ import annotations
import os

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

ROOT = Path(os.environ.get("DATA_ROOT", ".")) / "CRC"
REVISION = ROOT / "results/jbhi_major_revision_20261214"
INFERENCE = REVISION / "wave2_zero_shot/W2_1_tcga_route_probe_features_20261215"
FOLD_FILE = ROOT / "data/tcga_crc_multimodal_step2_20260717_hallmark20_hvg_exclude_bad25/paired_5fold.csv"
MASTER_FILE = ROOT / "data/tcga_crc_multimodal_step1_20260707/tcga_crc_case_master.csv"
OUT_DIR = REVISION / "wave2_local_stats/w2_1_route_readout_probes_20261215_attempt3"
EXPECTED_FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
ROUTES = ("learned_dot", "cosine_tau_0.1", "cosine_tau_0.2")
MSI_COLUMN = "msi_mantis_label"
TMB_COLUMN = "tmb_continuous_tmb_nonsynonymous"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    def safe(item):
        if isinstance(item, dict):
            return {str(k): safe(v) for k, v in item.items()}
        if isinstance(item, (list, tuple)):
            return [safe(v) for v in item]
        if isinstance(item, np.generic):
            item = item.item()
        if isinstance(item, float) and not np.isfinite(item):
            return None
        return item

    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(safe(value), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, index=False, float_format="%.12g")
    temp.replace(path)


def metrics(task: str, truth: np.ndarray, prediction: np.ndarray) -> dict:
    if task == "MSI":
        return {"auroc": float(roc_auc_score(truth, prediction))}
    return {"pearson_r": float(pearsonr(truth, prediction).statistic),
            "spearman_rho": float(spearmanr(truth, prediction).statistic),
            "rmse": float(np.sqrt(mean_squared_error(truth, prediction)))}


def main() -> None:
    if OUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite route-readout probe output: {OUT_DIR}")
    status = json.loads((INFERENCE / "run_status.json").read_text(encoding="utf-8"))
    if status.get("status") != "W2_1_TCGAROUTE_FEATURES_COMPLETE" or status.get("target_data_read") is not False:
        raise ValueError("Label-free all-fold route features are not complete")
    for name, expected in status.get("output_sha256", {}).items():
        path = INFERENCE / name
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Route feature hash mismatch: {name}")
    if sha256(FOLD_FILE) != EXPECTED_FOLD_SHA256:
        raise ValueError("Locked TCGA fold manifest hash changed")

    OUT_DIR.mkdir(parents=True, exist_ok=False)
    protocol = {"status": "LOCKED_BEFORE_LABEL_JOIN", "locked_at_utc": now(),
                "analysis": "Nested outer-fold MSI and log1p(TMB) linear probes on the 20 pathway readouts from three frozen route variants.",
                "features": "Each outer fold uses one frozen model-fold checkpoint consistently to generate readouts for both outer-training and outer-test patients; only the pathway-score probe is fit on outer-training labels.",
                "outer_fold_sha256": EXPECTED_FOLD_SHA256,
                "label_sources": {"MSI": "msi_mantis_label from the hash-locked paired_5fold.csv", "TMB": "tmb_continuous_tmb_nonsynonymous from tcga_crc_case_master.csv"},
                "inner_cv": {"folds": 3, "msi": "StratifiedKFold(shuffle=True)", "tmb": "KFold(shuffle=True)"},
                "msi_model": "StandardScaler + class-balanced LogisticRegression; C selected from [0.01,0.1,1,10,100] by inner AUROC.",
                "tmb_model": "StandardScaler + Ridge; alpha selected from [0.01,0.1,1,10,100] by inner MSE on log1p(non-synonymous TMB).",
                "claim_boundary": "These are exploratory pathway-readout probes, not the standard slide/bag downstream model. The route variants do not alter the slide/bag embedding, which is computed independently in the model forward pass.",
                "route_feature_status_sha256": sha256(INFERENCE / "run_status.json"),
                "feature_output_sha256": status["output_sha256"],
                "fold_manifest_sha256": sha256(FOLD_FILE)}
    write_json(OUT_DIR / "protocol.json", protocol)
    status_path = OUT_DIR / "run_status.json"
    write_json(status_path, {"status": "RUNNING", "target_labels_read": False,
                             "protocol_sha256": sha256(OUT_DIR / "protocol.json")})
    try:
        folds = pd.read_csv(FOLD_FILE, dtype={"case_id": str})
        folds["case_id"] = folds["case_id"].str.strip()
        folds["fold"] = pd.to_numeric(folds["fold"], errors="raise").astype(int)
        if len(folds) != 344 or folds["case_id"].duplicated().any():
            raise ValueError("Fold table must contain 344 unique patients")

        feature_frames = []
        for model_fold in range(5):
            path = INFERENCE / f"pathway_readouts_model_fold{model_fold}.csv"
            frame = pd.read_csv(path, dtype={"case_id": str, "patient_id": str, "pathway": str})
            if len(frame) != 344 * 3 * 20 or frame["case_id"].nunique() != 344:
                raise ValueError(f"Incomplete all-case readouts for model fold {model_fold}")
            if not frame["model_fold"].eq(model_fold).all():
                raise ValueError(f"Model-fold key mismatch in {path.name}")
            feature_frames.append(frame)
        features = pd.concat(feature_frames, ignore_index=True)
        if features.duplicated(["case_id", "model_fold", "route_variant", "pathway"]).any():
            raise ValueError("Duplicate case/model-fold/route/pathway feature rows")
        names = sorted(features["pathway"].unique().tolist())
        if len(names) != 20 or set(features["route_variant"]) != set(ROUTES):
            raise ValueError("Expected 20 Hallmark readouts and three locked route variants")
        assignment = folds.set_index("case_id")["fold"]
        feature_assignment = features.drop_duplicates(["case_id", "model_fold"])
        expected_assignment = feature_assignment["case_id"].map(assignment).to_numpy()
        if not np.array_equal(expected_assignment, feature_assignment["assigned_outer_fold"].to_numpy(dtype=int)):
            raise ValueError("Feature fold assignments differ from locked patient-level folds")

        master = pd.read_csv(MASTER_FILE, usecols=["case_id", MSI_COLUMN, TMB_COLUMN], dtype={"case_id": str})
        master["case_id"] = master["case_id"].str.strip()
        if master["case_id"].duplicated().any():
            raise ValueError("Outcome master has duplicate case IDs")
        if MSI_COLUMN not in folds.columns:
            raise ValueError("The locked fold file does not contain the prespecified MSI label")
        labels = folds[["case_id", "fold", MSI_COLUMN]].merge(
            master[["case_id", TMB_COLUMN]], on="case_id", how="left", validate="one_to_one")
        labels[MSI_COLUMN] = pd.to_numeric(labels[MSI_COLUMN], errors="coerce")
        labels[TMB_COLUMN] = pd.to_numeric(labels[TMB_COLUMN], errors="coerce")
        if not set(labels[MSI_COLUMN].dropna().unique()).issubset({0, 1}):
            raise ValueError("MSI labels are not coded as binary 0/1")
        if (labels[TMB_COLUMN].dropna() < 0).any():
            raise ValueError("Negative TMB values cannot be log1p transformed")

        prediction_rows, fold_rows = [], []
        for fold in range(5):
            fold_labels = labels.set_index("case_id")
            train_ids = labels.loc[labels["fold"].ne(fold), "case_id"].tolist()
            test_ids = labels.loc[labels["fold"].eq(fold), "case_id"].tolist()
            fold_features = features.loc[features["model_fold"].eq(fold)]
            for route in ROUTES:
                subset = fold_features.loc[fold_features["route_variant"].eq(route)]
                xwide = subset.pivot(index="case_id", columns="pathway", values="pathway_readout").reindex(columns=names)
                if xwide.index.nunique() != 344 or xwide.isna().any().any():
                    raise ValueError(f"Missing route feature in outer fold {fold}/{route}")

                msi_label = fold_labels[MSI_COLUMN]
                msi_train = [case for case in train_ids if pd.notna(msi_label.get(case))]
                msi_test = [case for case in test_ids if pd.notna(msi_label.get(case))]
                x_train = xwide.loc[msi_train].to_numpy(float)
                y_train = msi_label.loc[msi_train].to_numpy(dtype=int)
                x_test = xwide.loc[msi_test].to_numpy(float)
                y_test = msi_label.loc[msi_test].to_numpy(dtype=int)
                inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=20260715 + fold)
                classifier = Pipeline([("scale", StandardScaler()),
                                       ("model", LogisticRegression(class_weight="balanced", solver="lbfgs",
                                                                     max_iter=5000, random_state=20260715 + fold))])
                search = GridSearchCV(classifier, {"model__C": [0.01, 0.1, 1.0, 10.0, 100.0]},
                                      cv=inner, scoring="roc_auc", refit=True, n_jobs=1)
                search.fit(x_train, y_train)
                msi_score = search.predict_proba(x_test)[:, 1]
                fold_rows.append({"task": "MSI", "route_variant": route, "fold": fold,
                                  "n_train": len(msi_train), "n_test": len(msi_test),
                                  "n_positive_train": int(y_train.sum()), "n_positive_test": int(y_test.sum()),
                                  "best_C_or_alpha": float(search.best_params_["model__C"]),
                                  **metrics("MSI", y_test, msi_score)})
                prediction_rows.extend({"task": "MSI", "route_variant": route, "fold": fold,
                                        "case_id": case, "y_true": int(y), "prediction": float(score)}
                                       for case, y, score in zip(msi_test, y_test, msi_score))

                tmb_label = fold_labels[TMB_COLUMN]
                tmb_train = [case for case in train_ids if pd.notna(tmb_label.get(case))]
                tmb_test = [case for case in test_ids if pd.notna(tmb_label.get(case))]
                x_train = xwide.loc[tmb_train].to_numpy(float)
                y_train = np.log1p(tmb_label.loc[tmb_train].to_numpy(dtype=float))
                x_test = xwide.loc[tmb_test].to_numpy(float)
                y_test = np.log1p(tmb_label.loc[tmb_test].to_numpy(dtype=float))
                inner = KFold(n_splits=3, shuffle=True, random_state=20260715 + fold)
                regressor = Pipeline([("scale", StandardScaler()), ("model", Ridge())])
                search = GridSearchCV(regressor, {"model__alpha": [0.01, 0.1, 1.0, 10.0, 100.0]},
                                      cv=inner, scoring="neg_mean_squared_error", refit=True, n_jobs=1)
                search.fit(x_train, y_train)
                tmb_prediction = search.predict(x_test)
                fold_rows.append({"task": "log1p_TMB", "route_variant": route, "fold": fold,
                                  "n_train": len(tmb_train), "n_test": len(tmb_test),
                                  "n_positive_train": None, "n_positive_test": None,
                                  "best_C_or_alpha": float(search.best_params_["model__alpha"]),
                                  **metrics("log1p_TMB", y_test, tmb_prediction)})
                prediction_rows.extend({"task": "log1p_TMB", "route_variant": route, "fold": fold,
                                        "case_id": case, "y_true": float(y), "prediction": float(pred)}
                                       for case, y, pred in zip(tmb_test, y_test, tmb_prediction))
            print(f"Completed downstream probes for outer fold {fold}", flush=True)

        fold_metrics = pd.DataFrame(fold_rows)
        predictions = pd.DataFrame(prediction_rows)
        if predictions.duplicated(["task", "route_variant", "case_id"]).any():
            raise ValueError("Duplicate outer-fold route-probe predictions")
        summary_rows = []
        for (task, route), group in fold_metrics.groupby(["task", "route_variant"], sort=False):
            metrics_names = ["auroc"] if task == "MSI" else ["pearson_r", "spearman_rho", "rmse"]
            record = {"task": task, "route_variant": route, "n_folds": int(group["fold"].nunique())}
            for metric in metrics_names:
                record[f"{metric}_fold_mean"] = float(group[metric].mean())
                record[f"{metric}_fold_sd"] = float(group[metric].std(ddof=1))
            pred = predictions.loc[predictions["task"].eq(task) & predictions["route_variant"].eq(route)]
            record.update({f"{key}_pooled_oof": value for key, value in metrics(task, pred["y_true"].to_numpy(float),
                                                                                 pred["prediction"].to_numpy(float)).items()})
            summary_rows.append(record)
        summary = pd.DataFrame(summary_rows)
        write_csv(OUT_DIR / "fold_metrics.csv", fold_metrics)
        write_csv(OUT_DIR / "oof_predictions.csv", predictions)
        write_csv(OUT_DIR / "summary.csv", summary)
        output_hashes = {path.name: sha256(path) for path in sorted(OUT_DIR.iterdir())
                         if path.is_file() and path.name not in {"summary.json", "run_status.json"}}
        result = {"status": "W2_1_ROUTE_READOUT_PROBES_COMPLETE", "completed_at_utc": now(),
                  "n_patients": int(labels["case_id"].nunique()),
                  "n_msi_labelled": int(labels[MSI_COLUMN].notna().sum()),
                  "n_tmb_labelled": int(labels[TMB_COLUMN].notna().sum()),
                  "n_oof_predictions": len(predictions),
                  "claims": "Exploratory probe of 20 pathway readouts only; not the standard bag-embedding downstream model.",
                  "summary": summary.to_dict(orient="records"), "output_sha256": output_hashes}
        write_json(OUT_DIR / "summary.json", result)
        write_json(status_path, {**result, "protocol_sha256": sha256(OUT_DIR / "protocol.json"),
                                 "target_labels_read": True})
        print(json.dumps(json.loads((OUT_DIR / "summary.json").read_text(encoding="utf-8")),
                         indent=2, allow_nan=False), flush=True)
    except Exception as exc:
        write_json(status_path, {"status": "FAILED", "failed_at_utc": now(),
                                 "error": f"{type(exc).__name__}: {exc}",
                                 "protocol_sha256": sha256(OUT_DIR / "protocol.json"),
                                 "target_labels_read": True})
        raise


if __name__ == "__main__":
    main()
