import os
#!/usr/bin/env python3
"""Outer-fold subtype probes for frozen bag and pathway-readout features."""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(os.environ.get("DATA_ROOT", ".")) / "CRC"
REVISION = ROOT / "results/jbhi_major_revision_20261214"
STEP1 = ROOT / "data/tcga_crc_multimodal_step1_20260707"
STEP2 = ROOT / "data/tcga_crc_multimodal_step2_20260717_hallmark20_hvg_exclude_bad25"
W1B5 = REVISION / "wave1_zero_shot/1B_5_tcga_frozen_embeddings"
ROUTE_FEATURES = REVISION / "wave2_zero_shot/W2_1_tcga_route_probe_features_20261215"
OUT_DIR = REVISION / "wave2_local_stats/w2_2_expanded_subtype_probes_20261215_attempt1"
FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
ROUTES = ("learned_dot", "cosine_tau_0.1", "cosine_tau_0.2")
CLASS_MAP = {0: "CIN", 1: "GS", 2: "MSI", 3: "POLE"}
TASKS = {
    "CIN_vs_non_CIN": "cbio_cin_vs_non_cin_label",
    "MSI_vs_non_MSI": "cbio_msi_vs_non_msi_label",
    "GS_vs_CIN": "cbio_gs_vs_cin_label",
}
FEATURE_METHODS = ("R2P-bag", "R2P-bag+20-pathway", "w/o Pathway", "TANGLE", "Shuffled RNA", "UNI2-h mean-pool")
EMBED_KEYS = {"R2P-bag": "r2p_mil", "w/o Pathway": "wo_pathway",
              "TANGLE": "tangle", "Shuffled RNA": "shuffled_rna"}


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


def mean_pool_wsi(tcga_manifest: pd.DataFrame, case_ids: list[str]) -> tuple[np.ndarray, pd.DataFrame]:
    by_case = tcga_manifest.set_index("case_id")["uni2h_feature_h5s"]
    pooled, rows = [], []
    for case_id in case_ids:
        paths = [p for p in str(by_case.loc[case_id]).split(";") if p]
        total = np.zeros(1536, dtype=np.float64)
        n_patches = 0
        for path in paths:
            with h5py.File(path, "r") as h5:
                feat = h5["features"]
                if len(feat.shape) != 2 or feat.shape[1] != 1536:
                    raise ValueError(f"Unexpected UNI2-h feature shape in {path}: {feat.shape}")
                for start in range(0, feat.shape[0], 8192):
                    block = np.asarray(feat[start:start + 8192], dtype=np.float32)
                    total += block.sum(axis=0, dtype=np.float64)
                    n_patches += len(block)
        if n_patches == 0:
            raise ValueError(f"No UNI2-h patches for {case_id}")
        pooled.append((total / n_patches).astype(np.float32))
        rows.append({"case_id": case_id, "n_slides": len(paths), "n_patches": n_patches})
        if len(rows) % 50 == 0:
            print(f"UNI2-h mean-pool: {len(rows)}/{len(case_ids)} patients", flush=True)
    return np.stack(pooled), pd.DataFrame(rows)


def main() -> None:
    if OUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite expanded subtype output: {OUT_DIR}")
    feature_status_path = W1B5 / "run_status.json"
    route_status_path = ROUTE_FEATURES / "run_status.json"
    feature_status = json.loads(feature_status_path.read_text(encoding="utf-8"))
    route_status = json.loads(route_status_path.read_text(encoding="utf-8"))
    if route_status.get("status") != "W2_1_TCGAROUTE_FEATURES_COMPLETE" or route_status.get("target_data_read") is not False:
        raise ValueError("Fold-specific route features are incomplete or label-contaminated")
    if sha256(STEP2 / "paired_5fold.csv") != FOLD_SHA256:
        raise ValueError("Locked outer-fold hash changed")
    for status, directory in ((feature_status, W1B5), (route_status, ROUTE_FEATURES)):
        for name, expected in status.get("output_sha256", {}).items():
            if sha256(directory / name) != expected:
                raise ValueError(f"Frozen feature output hash mismatch: {name}")

    OUT_DIR.mkdir(parents=True, exist_ok=False)
    protocol = {"status": "LOCKED_BEFORE_LABEL_JOIN", "locked_at_utc": now(),
                "analysis": "Nested outer-fold subtype probes on R2P bag, R2P bag plus 20 pathway readouts, matched molecular-pretraining baselines, and a UNI2-h mean-pool WSI-only reference.",
                "outer_fold_sha256": FOLD_SHA256,
                "feature_sources": {"frozen_bags": "W1B5 all-patient, fold-specific image embeddings; R2P/w/o Pathway/TANGLE/Shuffled RNA.",
                                    "pathway_readout": "W2-1 all-patient, fold-specific learned-dot 20 Hallmark readouts.",
                                    "WSI_only": "Untrained patient-level mean of UNI2-h patch features across all slides/patches; not a learned MIL comparator."},
                "tasks": {"multiclass": "cbio_merged_subtype_label; label map 0=CIN, 1=GS, 2=MSI, 3=POLE.",
                          "binary": TASKS},
                "probe": "StandardScaler + class-balanced L2 logistic regression; C selected from [0.001,0.01,0.1,1,10,100,1000] in stratified inner 3-fold CV.",
                "multiclass_metrics": "Per-class one-vs-rest AUROC and macro AUROC over classes with positive support in each outer test fold; pooled OOF class-specific AUROC also reported. POLE support is very low and any four-class result is exploratory.",
                "cms_status": "CMS1-CMS4 not evaluated because no authenticated public/locked CMS labels were found in the available Project II evidence; no subtype labels were imputed or derived from test data.",
                "claim_boundary": "Exploratory frozen-feature probes; UNI2-h mean-pooling is a simple WSI-only reference, not the trained WSI-only matched MIL baseline.",
                "w1b5_run_status_sha256": sha256(feature_status_path),
                "route_feature_run_status_sha256": sha256(route_status_path),
                "fold_manifest_sha256": sha256(STEP2 / "paired_5fold.csv"),
                "label_source_sha256": sha256(STEP1 / "tcga_crc_case_master.csv")}
    write_json(OUT_DIR / "protocol.json", protocol)
    status_path = OUT_DIR / "run_status.json"
    write_json(status_path, {"status": "RUNNING", "target_labels_read": False,
                             "protocol_sha256": sha256(OUT_DIR / "protocol.json")})
    try:
        folds = pd.read_csv(STEP2 / "paired_5fold.csv", dtype={"case_id": str})
        folds["case_id"] = folds["case_id"].str.strip()
        folds["fold"] = pd.to_numeric(folds["fold"], errors="raise").astype(int)
        if len(folds) != 344 or folds["case_id"].duplicated().any():
            raise ValueError("Expected 344 unique patient-level outer folds")
        case_ids = folds["case_id"].tolist()

        embedding_archive = np.load(W1B5 / "embeddings.npz", allow_pickle=False)
        embedded_ids = [str(x) for x in embedding_archive["case_ids"].tolist()]
        if set(embedded_ids) != set(case_ids) or len(embedded_ids) != len(case_ids):
            raise ValueError("Frozen embedding case list differs from locked patient list")
        row_index = {case_id: i for i, case_id in enumerate(embedded_ids)}
        features_by_fold = {}
        for fold in range(5):
            method_features = {}
            for method, prefix in EMBED_KEYS.items():
                key = f"{prefix}_fold{fold}"
                matrix = np.asarray(embedding_archive[key], dtype=np.float32)
                if matrix.shape[0] != len(embedded_ids) or not np.isfinite(matrix).all():
                    raise ValueError(f"Malformed frozen embedding array: {key}")
                method_features[method] = matrix[[row_index[c] for c in case_ids]]
            route = pd.read_csv(ROUTE_FEATURES / f"pathway_readouts_model_fold{fold}.csv")
            route = route.loc[route["route_variant"].eq("learned_dot")]
            route_wide = route.pivot(index="case_id", columns="pathway", values="pathway_readout").reindex(case_ids)
            if route_wide.shape != (344, 20) or route_wide.isna().any().any():
                raise ValueError(f"Incomplete learned-dot readouts for model fold {fold}")
            method_features["R2P-bag+20-pathway"] = np.concatenate(
                [method_features["R2P-bag"], route_wide.to_numpy(np.float32)], axis=1)
            features_by_fold[fold] = method_features

        manifest = pd.read_csv(STEP2 / "paired_wsi_rna_case_manifest.csv", dtype={"case_id": str})
        manifest["case_id"] = manifest["case_id"].astype(str).str.strip()
        mean_pool, mean_pool_manifest = mean_pool_wsi(manifest, case_ids)
        np.savez_compressed(OUT_DIR / "wsi_only_meanpool_features.npz",
                            case_ids=np.asarray(case_ids), features=mean_pool)
        write_csv(OUT_DIR / "wsi_only_meanpool_manifest.csv", mean_pool_manifest)
        for fold in range(5):
            features_by_fold[fold]["UNI2-h mean-pool"] = mean_pool

        label_cols = ["case_id", "cbio_merged_subtype_label", "cbio_merged_subtype_label_name", *TASKS.values()]
        label_table = pd.read_csv(STEP1 / "tcga_crc_case_master.csv", usecols=label_cols, dtype={"case_id": str})
        label_table["case_id"] = label_table["case_id"].str.strip()
        labels = folds.merge(label_table, on="case_id", how="left", validate="one_to_one")
        for col in ["cbio_merged_subtype_label", *TASKS.values()]:
            labels[col] = pd.to_numeric(labels[col], errors="coerce")
        class_codes = sorted(int(x) for x in labels["cbio_merged_subtype_label"].dropna().unique())
        if class_codes != [0, 1, 2, 3]:
            raise ValueError(f"Unexpected cBioPortal subtype codes: {class_codes}")
        label_counts = labels["cbio_merged_subtype_label"].value_counts(dropna=True).to_dict()
        if {int(k): int(v) for k, v in label_counts.items()} != {0: 228, 1: 37, 2: 46, 3: 5}:
            raise ValueError(f"Four-class paired-cohort support changed: {label_counts}")

        class_support_rows, fold_rows, prediction_rows = [], [], []
        C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
        for fold in range(5):
            train_mask = labels["fold"].ne(fold)
            test_mask = labels["fold"].eq(fold)
            for task_name, label_col in [("CIN_vs_non_CIN", TASKS["CIN_vs_non_CIN"]),
                                         ("MSI_vs_non_MSI", TASKS["MSI_vs_non_MSI"]),
                                         ("GS_vs_CIN", TASKS["GS_vs_CIN"])]:
                task_labels = labels[["case_id", "fold", label_col]].dropna(subset=[label_col])
                if not set(task_labels[label_col].unique()).issubset({0, 1}):
                    raise ValueError(f"Binary labels are not coded as 0/1: {task_name}")
                valid_train = task_labels.loc[task_labels["fold"].ne(fold)]
                valid_test = task_labels.loc[task_labels["fold"].eq(fold)]
                class_support_rows.append({"task": task_name, "fold": fold, "n_test": len(valid_test),
                                           "n_positive": int(valid_test[label_col].sum()),
                                           "n_negative": int(len(valid_test) - valid_test[label_col].sum())})
                y_train = valid_train.set_index("case_id")[label_col]
                y_test = valid_test.set_index("case_id")[label_col]
                for method in FEATURE_METHODS:
                    X = features_by_fold[fold][method]
                    x_frame = pd.DataFrame(X, index=case_ids)
                    train_ids = y_train.index.tolist()
                    test_ids = y_test.index.tolist()
                    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=20260715 + fold)
                    estimator = Pipeline([("scale", StandardScaler()),
                                          ("model", LogisticRegression(class_weight="balanced", solver="lbfgs",
                                                                        max_iter=5000, random_state=20260715 + fold))])
                    search = GridSearchCV(estimator, {"model__C": C_GRID}, cv=cv, scoring="roc_auc",
                                          refit=True, n_jobs=1)
                    search.fit(x_frame.loc[train_ids].to_numpy(), y_train.to_numpy(dtype=int))
                    probs = search.predict_proba(x_frame.loc[test_ids].to_numpy())[:, 1]
                    truth = y_test.to_numpy(dtype=int)
                    fold_rows.append({"task": task_name, "method": method, "fold": fold,
                                      "n_train": len(train_ids), "n_test": len(test_ids),
                                      "n_positive_test": int(truth.sum()), "best_C": float(search.best_params_["model__C"]),
                                      "auroc": float(roc_auc_score(truth, probs)),
                                      "auprc": float(average_precision_score(truth, probs))})
                    prediction_rows.extend({"task": task_name, "method": method, "fold": fold,
                                            "case_id": case, "y_true": int(y), "probability": float(p)}
                                           for case, y, p in zip(test_ids, truth, probs))

            valid = labels.loc[labels["cbio_merged_subtype_label"].notna()].copy()
            train = valid.loc[valid["fold"].ne(fold)]
            test = valid.loc[valid["fold"].eq(fold)]
            y_train = train.set_index("case_id")["cbio_merged_subtype_label"].astype(int)
            y_test = test.set_index("case_id")["cbio_merged_subtype_label"].astype(int)
            for class_code, class_name in CLASS_MAP.items():
                class_support_rows.append({"task": "CIN_GS_MSI_POLE_4class", "fold": fold,
                                           "class": class_name, "n_test": len(test),
                                           "n_positive": int((y_test == class_code).sum()),
                                           "n_negative": int((y_test != class_code).sum())})
            inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=20260715 + fold)
            estimator = Pipeline([("scale", StandardScaler()),
                                  ("model", LogisticRegression(class_weight="balanced", solver="lbfgs",
                                                                max_iter=5000, random_state=20260715 + fold))])
            search = GridSearchCV(estimator, {"model__C": C_GRID}, cv=inner,
                                  scoring="roc_auc_ovr", refit=True, n_jobs=1)
            for method in FEATURE_METHODS:
                X = pd.DataFrame(features_by_fold[fold][method], index=case_ids)
                train_ids, test_ids = y_train.index.tolist(), y_test.index.tolist()
                search.fit(X.loc[train_ids].to_numpy(), y_train.to_numpy())
                class_order = search.best_estimator_.named_steps["model"].classes_.astype(int)
                prob_matrix = search.predict_proba(X.loc[test_ids].to_numpy())
                per_class = {}
                class_aucs = []
                for col_index, class_code in enumerate(class_order):
                    name = CLASS_MAP[int(class_code)]
                    one_vs_rest = (y_test.to_numpy() == class_code).astype(int)
                    auc = float(roc_auc_score(one_vs_rest, prob_matrix[:, col_index])) if one_vs_rest.sum() > 0 else float("nan")
                    per_class[f"auc_{name}"] = auc
                    if np.isfinite(auc):
                        class_aucs.append(auc)
                fold_rows.append({"task": "CIN_GS_MSI_POLE_4class", "method": method, "fold": fold,
                                  "n_train": len(train_ids), "n_test": len(test_ids),
                                  "n_classes_auc": len(class_aucs), "macro_auroc": float(np.mean(class_aucs)),
                                  "best_C": float(search.best_params_["model__C"]), **per_class})
                for row_idx, case_id in enumerate(test_ids):
                    prediction = int(class_order[np.argmax(prob_matrix[row_idx])])
                    record = {"task": "CIN_GS_MSI_POLE_4class", "method": method, "fold": fold,
                              "case_id": case_id, "y_true": int(y_test.loc[case_id]),
                              "y_true_name": CLASS_MAP[int(y_test.loc[case_id])],
                              "predicted_class": prediction, "predicted_name": CLASS_MAP[prediction]}
                    for col_index, class_code in enumerate(class_order):
                        record[f"p_{CLASS_MAP[int(class_code)]}"] = float(prob_matrix[row_idx, col_index])
                    prediction_rows.append(record)
            print(f"Completed subtype probes for outer fold {fold}", flush=True)

        folds_out = pd.DataFrame(fold_rows)
        preds_out = pd.DataFrame(prediction_rows)
        if preds_out.duplicated(["task", "method", "case_id"]).any():
            raise ValueError("Duplicate outer-fold subtype predictions")
        summary_rows = []
        for (task_name, method), group in folds_out.groupby(["task", "method"], sort=False):
            record = {"task": task_name, "method": method, "n_folds": int(group["fold"].nunique())}
            metric_names = ["macro_auroc"] if task_name == "CIN_GS_MSI_POLE_4class" else ["auroc", "auprc"]
            for metric in metric_names:
                record[f"{metric}_fold_mean"] = float(group[metric].mean())
                record[f"{metric}_fold_sd"] = float(group[metric].std(ddof=1))
            subset = preds_out.loc[preds_out["task"].eq(task_name) & preds_out["method"].eq(method)]
            if task_name == "CIN_GS_MSI_POLE_4class":
                class_auc = {}
                for code, name in CLASS_MAP.items():
                    truth = (subset["y_true"].to_numpy(dtype=int) == code).astype(int)
                    score = subset[f"p_{name}"].to_numpy(dtype=float)
                    class_auc[f"auc_{name}_pooled_oof"] = float(roc_auc_score(truth, score)) if truth.sum() > 0 else float("nan")
                record.update(class_auc)
                record["macro_auroc_pooled_oof"] = float(np.nanmean(list(class_auc.values())))
            else:
                truth = subset["y_true"].to_numpy(dtype=int)
                score = subset["probability"].to_numpy(dtype=float)
                record["auroc_pooled_oof"] = float(roc_auc_score(truth, score))
                record["auprc_pooled_oof"] = float(average_precision_score(truth, score))
            summary_rows.append(record)
        summary = pd.DataFrame(summary_rows)
        write_csv(OUT_DIR / "fold_metrics.csv", folds_out)
        write_csv(OUT_DIR / "oof_predictions.csv", preds_out)
        write_csv(OUT_DIR / "class_support_by_fold.csv", pd.DataFrame(class_support_rows))
        write_csv(OUT_DIR / "summary.csv", summary)
        write_json(OUT_DIR / "label_support.json", {"four_class_counts": {CLASS_MAP[int(k)]: int(v) for k, v in label_counts.items()},
                                                      "binary_counts": {name: labels[col].value_counts(dropna=True).to_dict()
                                                                        for name, col in TASKS.items()}})
        output_hashes = {path.name: sha256(path) for path in sorted(OUT_DIR.iterdir())
                         if path.is_file() and path.name not in {"summary.json", "run_status.json"}}
        result = {"status": "W2_2_EXPANDED_SUBTYPE_PROBES_COMPLETE", "completed_at_utc": now(),
                  "n_paired_patients": 344, "four_class_support": {CLASS_MAP[int(k)]: int(v) for k, v in label_counts.items()},
                  "cms_labels_found": False, "n_oof_predictions": len(preds_out),
                  "summary": summary.to_dict(orient="records"), "output_sha256": output_hashes,
                  "interpretation": "Four-class performance is exploratory because POLE has only five paired cases; CMS was not evaluated without a verifiable label source."}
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
