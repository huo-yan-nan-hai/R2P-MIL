#!/usr/bin/env python
"""Nested outer-fold TITAN frozen-feature probes for six CRC driver mutations."""

from __future__ import annotations

import hashlib
import json
import pickle
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


SCRIPT_DIR = Path(__file__).resolve().parent
REVISION_DIR = SCRIPT_DIR.parent
DRAFT_DIR = REVISION_DIR.parent
EVIDENCE_DIR = DRAFT_DIR / "evidence"
OUTPUT_DIR = REVISION_DIR / "wave1_local_stats" / "1A_5_titan_six_genes"
TITAN_DIR = EVIDENCE_DIR / "titan_public"
FEATURE_FILE = TITAN_DIR / "TCGA_TITAN_features.pkl"
DATA_DIR = EVIDENCE_DIR / "uni2h_snapshot" / "data" / "tcga_crc_multimodal_step2_20260717_hallmark20_hvg_exclude_bad25"
OUTER_FOLD_FILE = EVIDENCE_DIR / "patient_reference" / "paired_5fold.csv"
LABEL_FILE = EVIDENCE_DIR / "patient_reference" / "tcga_patient_labels_and_folds.csv"
ABLATION_PRED_DIR = EVIDENCE_DIR / "extension_verified" / "verified_extension" / "mutation_predictions"
EXPECTED_FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
EXPECTED_FEATURE_SHA256 = "af92e22a324cf164d4d1a57d1df27b2046fd57be64e1fc4788182d87bcfe6256"
SEED = 20260715
C_GRID = np.logspace(-3, 3, 7)
GENES = ["APC", "BRAF", "KRAS", "PIK3CA", "SMAD4", "TP53"]
COMPARATOR_FILES = {"R2P-MIL": "r2p_mil", "TANGLE": "tangle", "ABMIL": "abmil", "WSI-only": "wsi_only"}


class RestrictedNumpyUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str):
        allowed = {
            ("numpy.core.multiarray", "_reconstruct"): np.core.multiarray._reconstruct,
            ("numpy", "ndarray"): np.ndarray,
            ("numpy", "dtype"): np.dtype,
        }
        try:
            return allowed[(module, name)]
        except KeyError as exc:
            raise pickle.UnpicklingError(f"blocked pickle global: {module}.{name}") from exc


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


def load_patient_vectors(manifest: pd.DataFrame, fold_table: pd.DataFrame) -> tuple[dict[str, np.ndarray], dict]:
    with FEATURE_FILE.open("rb") as handle:
        artifact = RestrictedNumpyUnpickler(handle).load()
    embeddings = artifact["embeddings"]
    filenames = [str(name) for name in artifact["filenames"]]
    if embeddings.ndim != 2 or len(filenames) != embeddings.shape[0]:
        raise ValueError("TITAN feature array and slide filename list are inconsistent")
    slide_index = {}
    for index, filename in enumerate(filenames):
        slide_id = filename.split(".", 1)[0]
        if slide_id in slide_index:
            raise ValueError(f"Duplicate TITAN slide identifier: {slide_id}")
        slide_index[slide_id] = index

    manifest["case_id"] = manifest["case_id"].astype(str).str.strip()
    fold_table["case_id"] = fold_table["case_id"].astype(str).str.strip()
    fold_lookup = fold_table.set_index("case_id")["fold"].astype(int).to_dict()
    x_by_case = {}
    mapping_rows = []
    for row in manifest.to_dict("records"):
        case_id = str(row["case_id"])
        slide_ids = [x.removesuffix(".svs") for x in str(row["slide_ids"]).split(";") if x]
        indices = [slide_index[s] for s in slide_ids if s in slide_index]
        if len(indices) != len(slide_ids):
            missing = sorted(set(slide_ids) - set(slide_index))
            raise ValueError(f"Missing frozen TITAN slide embeddings for {case_id}: {missing}")
        if case_id not in fold_lookup:
            raise ValueError(f"Patient absent from locked fold manifest: {case_id}")
        x_by_case[case_id] = embeddings[indices].mean(axis=0, dtype=np.float64).astype(np.float32)
        mapping_rows.append({"case_id": case_id, "fold": fold_lookup[case_id], "n_manifest_slides": len(slide_ids), "slide_ids": ";".join(slide_ids)})
    if set(x_by_case) != set(fold_lookup):
        raise ValueError("Patient set differs between TITAN manifest and locked fold table")
    return x_by_case, {"mapping": pd.DataFrame(mapping_rows), "n_embedding_slides": int(len(filenames)), "embedding_dim": int(embeddings.shape[1])}


def fit_nested_probe(cases: pd.DataFrame, x_by_case: dict[str, np.ndarray], gene: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    predictions = []
    fold_metrics = []
    for fold in sorted(cases["fold"].unique()):
        train = cases.loc[cases["fold"].ne(fold)].copy()
        test = cases.loc[cases["fold"].eq(fold)].copy()
        x_train = np.stack([x_by_case[case] for case in train["case_id"]])
        x_test = np.stack([x_by_case[case] for case in test["case_id"]])
        y_train = train["y_true"].astype(int).to_numpy()
        y_test = test["y_true"].astype(int).to_numpy()
        inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED + int(fold))
        pipeline = Pipeline([
            ("scale", StandardScaler()),
            ("logistic", LogisticRegression(class_weight="balanced", max_iter=5000)),
        ])
        search = GridSearchCV(
            pipeline,
            {"logistic__C": C_GRID},
            scoring="roc_auc",
            cv=inner,
            refit=True,
            n_jobs=1,
            error_score="raise",
        )
        search.fit(x_train, y_train)
        score = search.best_estimator_.decision_function(x_test)
        auc = float(roc_auc_score(y_test, score))
        selected_c = float(search.best_params_["logistic__C"])
        fold_metrics.append({
            "method": "TITAN",
            "gene": gene,
            "fold": int(fold),
            "n_test": int(len(test)),
            "positive": int(y_test.sum()),
            "negative": int(len(y_test) - y_test.sum()),
            "auc": auc,
            "selected_C": selected_c,
        })
        predictions.extend({
            "method": "TITAN",
            "gene": gene,
            "case_id": case_id,
            "fold": int(fold),
            "y_true": int(y),
            "score_logit": float(s),
            "selected_C": selected_c,
        } for case_id, y, s in zip(test["case_id"], y_test, score))
    return pd.DataFrame(predictions), pd.DataFrame(fold_metrics)


def load_comparator(gene: str, method: str, tag: str, fold_lookup: pd.Series) -> pd.DataFrame:
    path = ABLATION_PRED_DIR / f"{gene.lower()}_{tag}.csv"
    df = pd.read_csv(path)
    df["case_id"] = df["case_id"].astype(str).str.strip()
    df["fold"] = pd.to_numeric(df["fold"], errors="raise").astype(int)
    df["y_true"] = pd.to_numeric(df["y_true"], errors="raise").astype(int)
    df["score"] = pd.to_numeric(df["score"], errors="raise")
    if df["case_id"].duplicated().any() or not set(df["case_id"]).issubset(set(fold_lookup.index)):
        raise ValueError(f"Invalid patient keys in {path}")
    if not np.array_equal(df["fold"].to_numpy(), df["case_id"].map(fold_lookup).astype(int).to_numpy()):
        raise ValueError(f"Fold mismatch in {path}")
    df["gene"] = gene
    df["method"] = method
    return df[["case_id", "fold", "y_true", "score", "gene", "method"]]


def main() -> int:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    status_path = OUTPUT_DIR / "run_status.json"
    manifest_path = DATA_DIR / "paired_wsi_rna_case_manifest.csv"
    data_fold_path = DATA_DIR / "paired_5fold.csv"
    input_paths = [FEATURE_FILE, manifest_path, data_fold_path, OUTER_FOLD_FILE, LABEL_FILE]
    input_paths += [ABLATION_PRED_DIR / f"{gene.lower()}_{tag}.csv" for gene in GENES for tag in COMPARATOR_FILES.values()]
    protocol = {
        "experiment": "Wave 1A.5 TITAN six-gene nested probes",
        "created_utc": now_utc(),
        "outer_fold_sha256_expected": EXPECTED_FOLD_SHA256,
        "feature_sha256_expected": EXPECTED_FEATURE_SHA256,
        "feature_aggregation": "unweighted patient mean across exact manifest slides; frozen TITAN embeddings",
        "probe": "StandardScaler + class-balanced L2 logistic regression",
        "inner_cv": {"folds": 3, "stratified": True, "seed": "20260715 + outer fold", "selection": "AUROC", "C_grid": [float(x) for x in C_GRID]},
        "leakage_control": "Outer test-fold patients are excluded from all scaling, inner CV, hyperparameter selection, and fitting; all transforms are inside the inner-CV pipeline.",
        "genes": GENES,
        "comparison_scope": "TITAN nested probes are compared descriptively with same-fold OOF predictions from the verified extension family; no claim of paired statistical significance is made.",
        "input_sha256": {str(path): sha256(path) for path in input_paths},
        "software": {"python": sys.version, "numpy": np.__version__, "pandas": pd.__version__},
        "gpu_used": False,
        "manuscript_tex_modified": False,
    }
    write_json(OUTPUT_DIR / "protocol.json", protocol)
    write_json(status_path, {"status": "running", "started_utc": now_utc(), "outputs": []})

    try:
        feature_hash = sha256(FEATURE_FILE)
        fold_hash = sha256(OUTER_FOLD_FILE)
        data_fold_hash = sha256(data_fold_path)
        if feature_hash.lower() != EXPECTED_FEATURE_SHA256:
            raise ValueError(f"TITAN feature hash mismatch: {feature_hash}")
        if fold_hash.lower() != EXPECTED_FOLD_SHA256 or data_fold_hash.lower() != EXPECTED_FOLD_SHA256:
            raise ValueError(f"Fold hash mismatch: local={fold_hash}, data={data_fold_hash}")

        manifest = pd.read_csv(manifest_path)
        folds = pd.read_csv(OUTER_FOLD_FILE)
        folds["case_id"] = folds["case_id"].astype(str).str.strip()
        folds["fold"] = pd.to_numeric(folds["fold"], errors="raise").astype(int)
        x_by_case, feature_info = load_patient_vectors(manifest, folds)
        fold_lookup = folds.set_index("case_id")["fold"]

        labels = pd.read_csv(LABEL_FILE)
        labels["case_id"] = labels["case_id"].astype(str).str.strip()
        labels["fold"] = pd.to_numeric(labels["fold"], errors="raise").astype(int)
        for gene in GENES:
            labels[f"mutation_{gene.lower()}"] = pd.to_numeric(labels[f"mutation_{gene.lower()}"], errors="coerce")
        if not set(labels["case_id"]).issubset(set(x_by_case)):
            raise ValueError("Patient label set is not covered by TITAN feature vectors")
        if not np.array_equal(labels["fold"].to_numpy(), labels["case_id"].map(fold_lookup).astype(int).to_numpy()):
            raise ValueError("Patient label fold assignments differ from the locked fold table")

        all_predictions = []
        all_fold_metrics = []
        comparison_rows = []
        gene_summary = {}
        for gene in GENES:
            label_col = f"mutation_{gene.lower()}"
            cases = labels.loc[labels[label_col].notna(), ["case_id", "fold", label_col]].rename(columns={label_col: "y_true"}).copy()
            cases["y_true"] = cases["y_true"].astype(int)
            if cases["y_true"].nunique() != 2:
                raise ValueError(f"{gene}: labels do not contain both classes")
            if set(cases["case_id"]) != set(c for c in cases.case_id if c in x_by_case):
                raise ValueError(f"{gene}: case features incomplete")
            titan_predictions, titan_fold = fit_nested_probe(cases.reset_index(drop=True), x_by_case, gene)
            all_predictions.append(titan_predictions)
            all_fold_metrics.append(titan_fold)
            titan_fold_auc = titan_fold["auc"].to_numpy(dtype=float)
            titan_pooled_auc = float(roc_auc_score(titan_predictions["y_true"], titan_predictions["score_logit"]))
            comparison_rows.append({
                "gene": gene,
                "method": "TITAN",
                "n": int(len(titan_predictions)),
                "positive": int(titan_predictions["y_true"].sum()),
                "negative": int(len(titan_predictions) - titan_predictions["y_true"].sum()),
                "fold_mean_auc": float(titan_fold_auc.mean()),
                "fold_auc_sample_sd": float(titan_fold_auc.std(ddof=1)),
                "pooled_oof_auc": titan_pooled_auc,
                "selected_C_by_fold": ";".join(f"{int(row.fold)}:{row.selected_C:g}" for row in titan_fold.itertuples()),
            })

            for method, tag in COMPARATOR_FILES.items():
                comp = load_comparator(gene, method, tag, fold_lookup)
                joined = titan_predictions[["case_id", "fold", "y_true"]].merge(
                    comp[["case_id", "fold", "y_true", "score"]],
                    on="case_id",
                    how="inner",
                    suffixes=("_titan", "_comp"),
                    validate="one_to_one",
                )
                if not np.array_equal(joined["fold_titan"], joined["fold_comp"]) or not np.array_equal(joined["y_true_titan"], joined["y_true_comp"]):
                    raise ValueError(f"{gene}/{method}: fold or label mismatch to TITAN")
                fold_aucs = []
                for fold, fg in joined.groupby("fold_titan", sort=True):
                    fold_aucs.append(float(roc_auc_score(fg["y_true_titan"], fg["score"])))
                comparison_rows.append({
                    "gene": gene,
                    "method": method,
                    "n": int(len(joined)),
                    "positive": int(joined["y_true_titan"].sum()),
                    "negative": int(len(joined) - joined["y_true_titan"].sum()),
                    "fold_mean_auc": float(np.mean(fold_aucs)),
                    "fold_auc_sample_sd": float(np.std(fold_aucs, ddof=1)),
                    "pooled_oof_auc": float(roc_auc_score(joined["y_true_titan"], joined["score"])),
                    "selected_C_by_fold": "",
                })
            gene_summary[gene] = {"n": int(len(cases)), "positive": int(cases.y_true.sum()), "negative": int(len(cases) - cases.y_true.sum()), "fold_counts": {str(k): int(v) for k, v in cases.fold.value_counts().sort_index().items()}}

        predictions = pd.concat(all_predictions, ignore_index=True)
        fold_metrics = pd.concat(all_fold_metrics, ignore_index=True)
        comparison = pd.DataFrame(comparison_rows)
        predictions.to_csv(OUTPUT_DIR / "predictions.csv", index=False, float_format="%.10g")
        fold_metrics.to_csv(OUTPUT_DIR / "fold_metrics.csv", index=False, float_format="%.10g")
        comparison.to_csv(OUTPUT_DIR / "metrics.csv", index=False, float_format="%.10g")
        pd.DataFrame(feature_info["mapping"]).to_csv(OUTPUT_DIR / "patient_slide_mapping.csv", index=False)
        summary = {
            "experiment": protocol["experiment"],
            "completed_utc": now_utc(),
            "fold_manifest_sha256_verified": fold_hash,
            "paired_data_fold_sha256_verified": data_fold_hash,
            "feature_sha256_verified": feature_hash,
            "n_patients_with_titan_vectors": int(len(x_by_case)),
            "n_embedding_slides": feature_info["n_embedding_slides"],
            "embedding_dim": feature_info["embedding_dim"],
            "gene_summary": gene_summary,
            "titan_prediction_rows": int(len(predictions)),
            "comparison_rows": int(len(comparison)),
            "all_models_share_case_fold_label_per_gene": True,
            "interpretation": "AUC comparisons are descriptive; do not infer significance from point estimates alone.",
        }
        write_json(OUTPUT_DIR / "summary.json", summary)
        write_json(status_path, {
            "status": "completed",
            "started_utc": json.loads(status_path.read_text(encoding="utf-8"))["started_utc"],
            "completed_utc": now_utc(),
            "outputs": ["protocol.json", "run_status.json", "metrics.csv", "fold_metrics.csv", "predictions.csv", "patient_slide_mapping.csv", "summary.json"],
            "error": None,
        })
        print(json.dumps(summary, indent=2, ensure_ascii=False))
        return 0
    except Exception as exc:
        write_json(status_path, {"status": "failed", "failed_utc": now_utc(), "error_type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
