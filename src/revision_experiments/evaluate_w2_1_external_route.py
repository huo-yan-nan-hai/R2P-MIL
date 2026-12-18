import os
#!/usr/bin/env python3
"""Evaluate frozen pathway-route outputs against CPTAC and HEST references."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.stats import pearsonr, rankdata, spearmanr
from sklearn.metrics import roc_auc_score


ROOT = Path(os.environ.get("DATA_ROOT", ".")) / "CRC"
PUBLIC = Path("/home/datasets/public_datasets")
REVISION = ROOT / "results/jbhi_major_revision_20261214"
INFERENCE = REVISION / "wave2_zero_shot/W2_1_external_route_inference_20261215_attempt2"
OUT_DIR = REVISION / "wave2_zero_shot/W2_1_external_route_evaluation_20261215_attempt3"
ATTEMPT1_DIR = REVISION / "wave2_zero_shot/W2_1_external_route_evaluation_20261215_attempt1"
HEST_ROOT = PUBLIC / "CRC_public_dataset/multimodal/HEST_CRC"
HEST_MAPPING = REVISION / "wave2_zero_shot/W2_data_contract_audit_retry5_20261215/hest_annotation_feature_mapping.csv"
HEST_ANNOTATIONS = HEST_ROOT / "source_annotations/ZEN/Pathology_SpotAnnotations.zip"
CPTAC_TARGETS = REVISION / "wave1_zero_shot/1B_3_cptac_native_target/cptac_native_targets_by_fold.csv"
FOLD_LOCAL = ROOT / "results/jbhi_resubmission/fold_local_rna"
ROUTES = ("learned_dot", "cosine_tau_0.1", "cosine_tau_0.2")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    def safe(item):
        if isinstance(item, dict):
            return {str(key): safe(val) for key, val in item.items()}
        if isinstance(item, (list, tuple)):
            return [safe(val) for val in item]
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


def corr(x: np.ndarray, y: np.ndarray, method: str) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = np.isfinite(x) & np.isfinite(y)
    if valid.sum() < 3 or np.std(x[valid]) == 0 or np.std(y[valid]) == 0:
        return float("nan")
    result = pearsonr(x[valid], y[valid]).statistic if method == "pearson" else spearmanr(x[valid], y[valid]).statistic
    return float(result)


def paired_column_correlations(x: np.ndarray, y: np.ndarray, rank: bool = False) -> np.ndarray:
    """Correlate corresponding columns without constructing a full correlation matrix."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.shape != y.shape or x.ndim != 2:
        raise ValueError("Paired correlation inputs must have identical 2D shapes")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Non-finite spot values found before paired correlation")
    if rank:
        x = rankdata(x, axis=0)
        y = rankdata(y, axis=0)
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    numerator = np.sum(x * y, axis=0)
    denominator = np.sqrt(np.sum(x * x, axis=0) * np.sum(y * y, axis=0))
    return np.divide(numerator, denominator, out=np.full_like(numerator, np.nan), where=denominator > 0)


def decode(values) -> list[str]:
    return [value.decode("utf-8") if isinstance(value, bytes) else str(value) for value in values]


def source_panels(pathway_names: list[str]) -> dict[int, dict[str, list[str]]]:
    panels = {}
    for fold in range(5):
        manifest_path = FOLD_LOCAL / f"fold{fold}" / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if int(manifest.get("fold", -1)) != fold or manifest.get("outer_fold_sha256") != "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589":
            raise ValueError(f"Fold-local source gene manifest is not bound to locked fold {fold}")
        intersections = manifest.get("gene_intersections", {})
        if set(intersections) != set(pathway_names):
            raise ValueError(f"Fold {fold} pathway gene intersections differ from route output")
        panels[fold] = {name: sorted({str(gene).upper() for gene in intersections[name]}) for name in pathway_names}
    return panels


def read_h5ad_counts(path: Path) -> tuple[sparse.csr_matrix, list[str], list[str]]:
    with h5py.File(path, "r") as h5:
        x = h5["X"]
        if not isinstance(x, h5py.Group) or x.attrs.get("encoding-type", "") != "csr_matrix":
            raise ValueError(f"Expected CSR raw-count matrix in HEST file: {path}")
        shape = tuple(int(v) for v in x.attrs["shape"])
        matrix = sparse.csr_matrix((x["data"][:], x["indices"][:], x["indptr"][:]), shape=shape)
        barcodes = decode(h5["obs"]["_index"][:])
        genes = [name.upper() for name in decode(h5["var"]["_index"][:])]
    if matrix.shape != (len(barcodes), len(genes)) or len(set(barcodes)) != len(barcodes):
        raise ValueError(f"HEST h5ad matrix/index dimensions do not match: {path}")
    return matrix, barcodes, genes


def prepare_hest_expression(matrix: sparse.csr_matrix, genes: list[str],
                            panels_by_fold: dict[int, dict[str, list[str]]]) -> tuple[np.ndarray, dict[str, int]]:
    library = np.asarray(matrix.sum(axis=1)).reshape(-1).astype(np.float64)
    if np.any(library <= 0):
        raise ValueError("HEST contains a spot with zero total counts")
    normalized = matrix.astype(np.float32, copy=False).multiply((1e4 / library).astype(np.float32)[:, None]).tocsr()
    normalized.data = np.log1p(normalized.data)
    genes_available = set(genes)
    all_names = sorted(set(gene for fold_panels in panels_by_fold.values()
                           for pathway in fold_panels.values() for gene in pathway if gene in genes_available))
    if not all_names:
        raise ValueError("No source-panel genes are present in HEST spot expression")
    gene_column = {name: index for index, name in enumerate(all_names)}
    selector_rows = []
    selector_columns = []
    for index, name in enumerate(genes):
        column = gene_column.get(name)
        if column is not None:
            selector_rows.append(index)
            selector_columns.append(column)
    selector = sparse.csr_matrix(
        (np.ones(len(selector_rows), dtype=np.float32), (selector_rows, selector_columns)),
        shape=(len(genes), len(all_names)), dtype=np.float32)
    gene_expression = (normalized @ selector).toarray()
    return gene_expression, gene_column


def hest_targets(gene_expression: np.ndarray, gene_column: dict[str, int], panels: dict[str, list[str]],
                 pathway_names: list[str]) -> tuple[np.ndarray, dict[str, dict[str, float]]]:
    n_spots = gene_expression.shape[0]
    values = np.zeros((n_spots, len(pathway_names)), dtype=np.float64)
    coverage: dict[str, dict[str, float]] = {}
    for pathway_index, pathway in enumerate(pathway_names):
        names = [gene for gene in panels[pathway] if gene in gene_column]
        if len(names) < 10:
            raise ValueError(f"Insufficient measured HEST genes for {pathway}: {len(names)}")
        block = gene_expression[:, [gene_column[name] for name in names]]
        mean = block.mean(axis=0)
        std = block.std(axis=0, ddof=0)
        std[std < 1e-8] = 1.0
        values[:, pathway_index] = ((block - mean) / std).mean(axis=1)
        coverage[pathway] = {"source_genes": len(panels[pathway]), "measured_genes": len(names),
                             "coverage_fraction": len(names) / max(len(panels[pathway]), 1)}
    return values, coverage


def read_annotation(archive: zipfile.ZipFile, member: str) -> pd.DataFrame:
    with archive.open(member) as stream:
        frame = pd.read_csv(stream, dtype=str)
    barcode_col = next((name for name in frame.columns if name.casefold() == "barcode"), None)
    label_candidates = [name for name in frame.columns if "pathologist" in name.casefold()]
    label_col = label_candidates[0] if len(label_candidates) == 1 else None
    if barcode_col is None or label_col is None:
        raise ValueError(f"Unexpected pathologist annotation schema in {member}: {list(frame.columns)}")
    frame = frame[[barcode_col, label_col]].rename(columns={barcode_col: "barcode", label_col: "pathologist_label"})
    frame["source_annotation_column"] = label_col
    if frame["barcode"].duplicated().any():
        raise ValueError(f"Duplicate barcode in pathologist annotation: {member}")
    frame["pathologist_label"] = frame["pathologist_label"].fillna("").astype(str).str.strip()
    return frame


def is_stroma(label: str) -> bool:
    value = label.casefold()
    return any(token in value for token in ("stroma", "fibroblastic", "desmoplastic", "connective tissue"))


def is_immune_rich(label: str) -> bool:
    value = label.casefold()
    if "low" in value:
        return False
    return any(token in value for token in ("ic high", "ic med", "ic aggregate", "ic aggre", "immune", "lymph"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mark-attempt1-aborted", action="store_true")
    args = parser.parse_args()
    if args.mark_attempt1_aborted:
        status_file = ATTEMPT1_DIR / "run_status.json"
        if not status_file.is_file():
            raise FileNotFoundError(status_file)
        original = json.loads(status_file.read_text(encoding="utf-8"))
        record = {"status": "ABORTED_FOR_RUNTIME_OPTIMIZATION",
                  "recorded_at_utc": now(),
                  "prior_run_status": original.get("status"),
                  "reason": "The initial evaluator repeatedly materialized sparse gene columns and recomputed pathway ranks. It processed three of twelve cancer slides in about twelve minutes before the agent-owned process was stopped for a sparse-matrix projection and paired-correlation optimization.",
                  "preserved_run_status_sha256": sha256(status_file),
                  "preserved_log": str(REVISION / "wave2_zero_shot/W2_1_external_route_evaluation_20261215_attempt1.log"),
                  "superseding_output": str(OUT_DIR),
                  "existing_protocol_sha256": sha256(ATTEMPT1_DIR / "protocol.json")}
        write_json(ATTEMPT1_DIR / "attempt_terminal_audit.json", record)
        print(json.dumps(record, indent=2), flush=True)
        return
    if OUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite W2-1 evaluation output: {OUT_DIR}")
    required = [INFERENCE / "protocol.json", INFERENCE / "summary.json", INFERENCE / "run_status.json",
                INFERENCE / "predictions.csv", INFERENCE / "hest_spot_attention.csv", CPTAC_TARGETS,
                HEST_MAPPING, HEST_ANNOTATIONS]
    if any(not path.is_file() for path in required):
        raise FileNotFoundError("Frozen route inference or target references are incomplete")
    inf_protocol = json.loads((INFERENCE / "protocol.json").read_text(encoding="utf-8"))
    inf_summary = json.loads((INFERENCE / "summary.json").read_text(encoding="utf-8"))
    inf_status = json.loads((INFERENCE / "run_status.json").read_text(encoding="utf-8"))
    if inf_summary.get("status") != "W2_1_EXTERNAL_ROUTE_INFERENCE_COMPLETE" or inf_status.get("status") != inf_summary["status"]:
        raise ValueError("External label-free route inference is not complete")
    if inf_status.get("target_data_read") is not False:
        raise ValueError("Inference status indicates external target data were read")
    for name, expected in inf_summary.get("output_sha256", {}).items():
        path = INFERENCE / name
        if not path.is_file() or sha256(path) != expected:
            raise ValueError(f"Frozen inference output hash mismatch: {name}")
    OUT_DIR.mkdir(parents=True, exist_ok=False)
    started = now()
    route_protocol = json.loads((INFERENCE / "protocol.json").read_text(encoding="utf-8"))
    pathway_names = list(route_protocol["pathway_names"])
    panels = source_panels(pathway_names)
    protocol = {"status": "LOCKED_BEFORE_EXTERNAL_TARGET_JOIN", "locked_at_utc": started,
                "analysis": "CPTAC-native Hallmark accuracy and HEST spot-level expression/pathology correspondence for three frozen pathway routes",
                "inference_protocol_sha256": sha256(INFERENCE / "protocol.json"),
                "inference_summary_sha256": sha256(INFERENCE / "summary.json"),
                "cptac_target_sha256": sha256(CPTAC_TARGETS),
                "hest_mapping_sha256": sha256(HEST_MAPPING),
                "hest_annotation_archive_sha256": sha256(HEST_ANNOTATIONS),
                "annotation_schema_audit": "All 14 CSV headers in the supplied pathologist archive were inspected; the unique field containing 'pathologist' is selected, covering Pathologist Annotation(s), capitalization variants, and Pathologist_KH.",
                "target_definition": "For each HEST slide and source fold, log1p(CPM10k) is computed from raw spot counts; each source-intersection gene is z-scored across spots within that slide, then averaged per pathway. No model fitting or target-cohort calibration is performed.",
                "pathology_zone_rules": {"stroma": "Label contains stroma, fibroblastic, desmoplastic, or connective tissue.",
                                         "immune_rich": "Label contains IC high, IC med, IC aggregate, immune, or lymph; labels containing low are not immune-rich.",
                                         "excluded_from_zone_contrasts": "Pathologist label contains exclude or is missing."},
                "cptac_metrics": "Per fold/pathway Pearson, Spearman, and RMSE; cross-pathway 20x20 predicted-pathway versus target-pathway Pearson matrix; fold-macro summaries.",
                "hest_metrics": "Per slide/fold/pathway spot-level Pearson/Spearman between normalized pathway attention and within-slide pathway gene score; EMT-to-stroma and IFNG-to-immune-rich zone AUC/enrichment are exploratory.",
                "patient_cluster_rule": "HEST slide metrics are averaged across folds and sections within the four audited patient clusters; no patient-independent inferential claim is made.",
                "no_target_fitting": True, "no_route_selection_by_target": True,
                "route_variants": list(ROUTES), "pathway_names": pathway_names}
    write_json(OUT_DIR / "protocol.json", protocol)
    status_path = OUT_DIR / "run_status.json"
    write_json(status_path, {"status": "EVALUATION_RUNNING", "started_at_utc": started,
                             "target_data_read": False, "protocol_sha256": sha256(OUT_DIR / "protocol.json")})
    try:
        route_pred = pd.read_csv(INFERENCE / "predictions.csv", dtype={"case_id": str})
        cptac_targets = pd.read_csv(CPTAC_TARGETS, dtype={"case_id": str})
        cptac_pred = route_pred.loc[route_pred["cohort"].eq("CPTAC-COAD")].copy()
        if len(cptac_pred) != 106 * 5 * 3 * 20:
            raise ValueError("CPTAC route prediction coverage is incomplete")
        cptac_join = cptac_pred.merge(cptac_targets, on=["case_id", "patient_id", "fold", "pathway"],
                                      how="left", validate="many_to_one")
        if cptac_join["target_native_score"].isna().any() or len(cptac_join) != len(cptac_pred):
            raise ValueError("CPTAC route predictions do not have one native target per case/fold/pathway")
        if set(cptac_join["route_variant"]) != set(ROUTES):
            raise ValueError("Unexpected CPTAC route variants")
        cptac_metrics = []
        for (route, fold, pathway), group in cptac_join.groupby(["route_variant", "fold", "pathway"], sort=False):
            pred = group["pathway_readout"].to_numpy(dtype=float)
            target = group["target_native_score"].to_numpy(dtype=float)
            cptac_metrics.append({"analysis": "CPTAC_native_Hallmark", "cohort": "CPTAC-COAD",
                                  "route_variant": route, "fold": int(fold), "pathway": pathway,
                                  "n": len(group), "pearson_r": corr(pred, target, "pearson"),
                                  "spearman_rho": corr(pred, target, "spearman"),
                                  "rmse": float(np.sqrt(np.mean((pred - target) ** 2)))})
        cptac_metrics_df = pd.DataFrame(cptac_metrics)
        cptac_fold_macro = cptac_metrics_df.groupby(["route_variant", "fold"], sort=False)[
            ["pearson_r", "spearman_rho", "rmse"]].mean().reset_index()
        cptac_summary = cptac_fold_macro.groupby("route_variant", sort=False).agg(
            n_folds=("fold", "nunique"),
            pearson_r_five_fold_mean=("pearson_r", "mean"), pearson_r_five_fold_sd=("pearson_r", "std"),
            spearman_rho_five_fold_mean=("spearman_rho", "mean"), spearman_rho_five_fold_sd=("spearman_rho", "std"),
            rmse_five_fold_mean=("rmse", "mean"), rmse_five_fold_sd=("rmse", "std")).reset_index()

        cross_rows = []
        for (route, fold), group in cptac_join.groupby(["route_variant", "fold"], sort=False):
            pwide = group.pivot(index="case_id", columns="pathway", values="pathway_readout").reindex(columns=pathway_names)
            ywide = group.pivot(index="case_id", columns="pathway", values="target_native_score").reindex(columns=pathway_names)
            pwide = pwide.reindex(sorted(pwide.index))
            ywide = ywide.reindex(pwide.index)
            matrix = np.empty((len(pathway_names), len(pathway_names)), dtype=float)
            for i, predicted_pathway in enumerate(pathway_names):
                for j, target_pathway in enumerate(pathway_names):
                    matrix[i, j] = corr(pwide[predicted_pathway].to_numpy(), ywide[target_pathway].to_numpy(), "pearson")
                    cross_rows.append({"route_variant": route, "fold": int(fold),
                                       "predicted_pathway": predicted_pathway,
                                       "target_pathway": target_pathway, "pearson_r": matrix[i, j]})

        mapping = pd.read_csv(HEST_MAPPING, dtype=str)
        hest_rows = []
        with zipfile.ZipFile(HEST_ANNOTATIONS) as archive:
            members = set(archive.namelist())
            attention_columns = [f"attn_{name}" for name in pathway_names]
            hest_spot = pd.read_csv(
                INFERENCE / "hest_spot_attention.csv",
                usecols=["case_id", "sample_id", "patient_id", "fold", "route_variant", "barcode"] + attention_columns,
                dtype={"case_id": str, "sample_id": str, "patient_id": str, "barcode": str})
            expected_rows = int(inf_summary["n_hest_spot_attention_rows"])
            if len(hest_spot) != expected_rows or hest_spot.duplicated(["case_id", "fold", "route_variant", "barcode"]).any():
                raise ValueError("HEST spot attention row coverage or keys are invalid")
            target_frames, annotation_frames, coverage_rows = [], [], []
            for row in mapping.itertuples(index=False):
                if str(row.feature_exists).lower() != "true" or not str(row.hest_id).strip():
                    continue
                metadata = json.loads(row.metadata)
                if metadata.get("disease_state") != "Cancer":
                    continue
                hest_id = str(row.hest_id)
                sample_id = str(row.annotation_sample_id)
                patient_id = sample_id.split("_")[0]
                member = str(row.annotation_member)
                if member not in members:
                    raise FileNotFoundError(member)
                feature_path = Path(str(row.feature_path))
                h5ad_path = HEST_ROOT / "st" / f"{hest_id}.h5ad"
                if not h5ad_path.is_file():
                    raise FileNotFoundError(h5ad_path)
                matrix, expression_barcodes, genes = read_h5ad_counts(h5ad_path)
                with h5py.File(feature_path, "r") as h5:
                    feature_barcodes = decode(h5["barcode"][:])
                annotation = read_annotation(archive, member)
                if set(expression_barcodes) != set(feature_barcodes) or set(annotation["barcode"]) != set(feature_barcodes):
                    raise ValueError(f"HEST barcode set mismatch for {hest_id}")
                if len(set(expression_barcodes)) != len(expression_barcodes) or len(set(feature_barcodes)) != len(feature_barcodes):
                    raise ValueError(f"Duplicate HEST barcodes for {hest_id}")
                gene_expression, gene_column = prepare_hest_expression(matrix, genes, panels)
                targets_by_fold = {}
                for fold in range(5):
                    target, coverage = hest_targets(gene_expression, gene_column, panels[fold], pathway_names)
                    targets_by_fold[fold] = target
                    for pathway, detail in coverage.items():
                        coverage_rows.append({"case_id": hest_id, "patient_id": patient_id, "sample_id": sample_id,
                                              "fold": fold, "pathway": pathway, **detail})
                    target_frame = pd.DataFrame(target, columns=[f"target_{name}" for name in pathway_names])
                    target_frame.insert(0, "barcode", expression_barcodes)
                    target_frame.insert(0, "fold", fold)
                    target_frame.insert(0, "patient_id", patient_id)
                    target_frame.insert(0, "sample_id", sample_id)
                    target_frame.insert(0, "case_id", hest_id)
                    target_frames.append(target_frame)
                annotation["case_id"] = hest_id
                annotation["patient_id"] = patient_id
                annotation["sample_id"] = sample_id
                annotation_frames.append(annotation)
                spot_case = hest_spot.loc[hest_spot["case_id"].eq(hest_id)].copy()
                for fold in range(5):
                    fold_case = spot_case.loc[spot_case["fold"].astype(int).eq(fold)]
                    target = targets_by_fold[fold]
                    target_frame = pd.DataFrame(target, columns=[f"target_{name}" for name in pathway_names])
                    target_frame["barcode"] = expression_barcodes
                    target_frame["case_id"] = hest_id
                    target_frame["fold"] = fold
                    for route in ROUTES:
                        attention = fold_case.loc[fold_case["route_variant"].eq(route)].copy()
                        if len(attention) != len(feature_barcodes):
                            raise ValueError(f"Incomplete HEST attention for {hest_id}/fold{fold}/{route}")
                        joined = attention.merge(target_frame, on=["case_id", "fold", "barcode"],
                                                 how="left", validate="one_to_one")
                        joined = joined.merge(annotation[["case_id", "barcode", "pathologist_label"]],
                                              on=["case_id", "barcode"], how="left", validate="many_to_one")
                        if joined[[f"target_{name}" for name in pathway_names] + ["pathologist_label"]].isna().any().any():
                            raise ValueError(f"Missing HEST target or annotation after barcode join: {hest_id}")
                        labels = joined["pathologist_label"].astype(str)
                        valid_zone = labels.ne("") & ~labels.str.casefold().str.contains("exclude", regex=False)
                        stroma_flag = labels.map(is_stroma).to_numpy()
                        immune_flag = labels.map(is_immune_rich).to_numpy()
                        nonexclude = valid_zone.to_numpy()
                        attention_matrix = joined[attention_columns].to_numpy(dtype=float)
                        target_matrix = joined[[f"target_{name}" for name in pathway_names]].to_numpy(dtype=float)
                        pearson_values = paired_column_correlations(attention_matrix, target_matrix)
                        spearman_values = paired_column_correlations(attention_matrix, target_matrix, rank=True)
                        for pathway_index, pathway in enumerate(pathway_names):
                            attention_values = attention_matrix[:, pathway_index]
                            target_values = target_matrix[:, pathway_index]
                            metric = {"analysis": "HEST_spot_expression", "cohort": "HEST-CRC",
                                      "case_id": hest_id, "sample_id": sample_id, "patient_id": patient_id,
                                      "fold": fold, "route_variant": route, "pathway": pathway,
                                      "n_spots": int(len(joined)),
                                      "pearson_r": float(pearson_values[pathway_index]),
                                      "spearman_rho": float(spearman_values[pathway_index])}
                            hest_rows.append(metric)
                            if pathway == "HALLMARK_EPITHELIAL_MESENCHYMAL_TRANSITION":
                                focus_flag = stroma_flag
                                focus_name = "stroma"
                            elif pathway == "HALLMARK_INTERFERON_GAMMA_RESPONSE":
                                focus_flag = immune_flag
                                focus_name = "immune_rich"
                            else:
                                continue
                            usable = nonexclude & np.isfinite(attention_values)
                            y_zone = focus_flag[usable].astype(int)
                            score = attention_values[usable]
                            zone_auc = float(roc_auc_score(y_zone, score)) if len(np.unique(y_zone)) == 2 else float("nan")
                            pos = score[y_zone == 1]
                            neg = score[y_zone == 0]
                            hest_rows.append({**metric, "analysis": "HEST_pathology_zone",
                                              "pathway": pathway, "zone": focus_name,
                                              "n_spots": int(usable.sum()), "n_zone_spots": int(len(pos)),
                                              "n_other_spots": int(len(neg)),
                                              "zone_attention_auc": zone_auc,
                                              "zone_attention_mean": float(pos.mean()) if len(pos) else float("nan"),
                                              "other_attention_mean": float(neg.mean()) if len(neg) else float("nan"),
                                              "zone_attention_enrichment": float(pos.mean() / max(score.mean(), 1e-15)) if len(pos) else float("nan")})
                print(f"HEST target and spot metrics: {hest_id} ({sample_id}), {matrix.shape[0]} spots", flush=True)

        hest_targets_df = pd.concat(target_frames, ignore_index=True)
        hest_annotations_df = pd.concat(annotation_frames, ignore_index=True)
        if hest_targets_df.duplicated(["case_id", "fold", "barcode"]).any():
            raise ValueError("Duplicate HEST expression-target keys")
        hest_metric_df = pd.DataFrame(hest_rows)
        hest_spot_metric = hest_metric_df.loc[hest_metric_df["analysis"].eq("HEST_spot_expression")].copy()
        hest_zone_metric = hest_metric_df.loc[hest_metric_df["analysis"].eq("HEST_pathology_zone")].copy()
        patient_group = hest_spot_metric.groupby(["route_variant", "pathway", "patient_id"], sort=False)[
            ["pearson_r", "spearman_rho"]].mean().reset_index()
        cluster_summary = patient_group.groupby(["route_variant", "pathway"], sort=False).agg(
            n_patient_clusters=("patient_id", "nunique"),
            patient_equal_mean_pearson=("pearson_r", "mean"), patient_cluster_sd_pearson=("pearson_r", "std"),
            patient_equal_mean_spearman=("spearman_rho", "mean"), patient_cluster_sd_spearman=("spearman_rho", "std")).reset_index()
        zone_patient = hest_zone_metric.groupby(["route_variant", "pathway", "zone", "patient_id"], sort=False)[
            ["zone_attention_auc", "zone_attention_enrichment"]].mean().reset_index()
        zone_summary = zone_patient.groupby(["route_variant", "pathway", "zone"], sort=False).agg(
            n_patient_clusters=("patient_id", "nunique"),
            patient_equal_mean_zone_auc=("zone_attention_auc", "mean"),
            patient_cluster_sd_zone_auc=("zone_attention_auc", "std"),
            patient_min_zone_auc=("zone_attention_auc", "min"), patient_max_zone_auc=("zone_attention_auc", "max"),
            patient_equal_mean_attention_enrichment=("zone_attention_enrichment", "mean")).reset_index()

        cptac_cross = pd.DataFrame(cross_rows)
        cross_summary_rows = []
        for (route, fold), group in cptac_cross.groupby(["route_variant", "fold"], sort=False):
            diag = group.loc[group["predicted_pathway"].eq(group["target_pathway"]), "pearson_r"].to_numpy(float)
            off = group.loc[~group["predicted_pathway"].eq(group["target_pathway"]), "pearson_r"].to_numpy(float)
            cross_summary_rows.append({"route_variant": route, "fold": int(fold),
                                       "mean_diagonal_pearson": float(np.nanmean(diag)),
                                       "mean_offdiagonal_pearson": float(np.nanmean(off)),
                                       "diagonal_minus_offdiagonal": float(np.nanmean(diag) - np.nanmean(off)),
                                       "n_diagonal": int(np.isfinite(diag).sum()),
                                       "n_offdiagonal": int(np.isfinite(off).sum())})
        cross_summary = pd.DataFrame(cross_summary_rows)
        cross_macro = cross_summary.groupby("route_variant", sort=False).agg(
            mean_diagonal_pearson=("mean_diagonal_pearson", "mean"),
            mean_offdiagonal_pearson=("mean_offdiagonal_pearson", "mean"),
            diagonal_minus_offdiagonal=("diagonal_minus_offdiagonal", "mean")).reset_index()

        prediction_export = cptac_join.assign(prediction=lambda d: d["pathway_readout"])[
            ["cohort", "case_id", "patient_id", "fold", "route_variant", "pathway", "prediction", "target_native_score"]]
        if prediction_export.duplicated(["cohort", "case_id", "fold", "route_variant", "pathway"]).any():
            raise ValueError("Duplicate patient-level/slide-level prediction rows")

        cptac_long = cptac_metrics_df.melt(
            id_vars=["analysis", "cohort", "route_variant", "fold", "pathway", "n"],
            value_vars=["pearson_r", "spearman_rho", "rmse"], var_name="metric", value_name="value")
        cptac_macro_long = cptac_fold_macro.melt(id_vars=["route_variant", "fold"],
                                                value_vars=["pearson_r", "spearman_rho", "rmse"],
                                                var_name="metric", value_name="value")
        cptac_macro_long["analysis"] = "CPTAC_native_Hallmark_macro"
        cptac_macro_long["cohort"] = "CPTAC-COAD"
        cptac_macro_long["pathway"] = "__macro_20_Hallmarks__"
        cptac_macro_long["n"] = 106
        cptac_macro_long = cptac_macro_long[["analysis", "cohort", "route_variant", "fold", "pathway", "n", "metric", "value"]]
        hest_long = hest_spot_metric.melt(
            id_vars=["analysis", "cohort", "case_id", "sample_id", "patient_id", "fold", "route_variant", "pathway", "n_spots"],
            value_vars=["pearson_r", "spearman_rho"], var_name="metric", value_name="value").rename(columns={"n_spots": "n"})
        hest_long = hest_long[["analysis", "cohort", "case_id", "sample_id", "patient_id", "route_variant", "fold", "pathway", "n", "metric", "value"]]
        zone_long = hest_zone_metric.rename(columns={"n_spots": "n"}).melt(
            id_vars=["analysis", "cohort", "case_id", "sample_id", "patient_id", "fold", "route_variant", "pathway", "zone", "n"],
            value_vars=["zone_attention_auc", "zone_attention_enrichment", "zone_attention_mean", "other_attention_mean"],
            var_name="metric", value_name="value")
        metrics_all = pd.concat([cptac_long, cptac_macro_long, hest_long, zone_long], ignore_index=True, sort=False)

        write_csv(OUT_DIR / "predictions.csv", prediction_export)
        write_csv(OUT_DIR / "metrics.csv", metrics_all)
        write_csv(OUT_DIR / "cptac_pathway_metrics_by_fold.csv", cptac_metrics_df)
        write_csv(OUT_DIR / "cptac_pathway_summary.csv", cptac_summary)
        write_csv(OUT_DIR / "cptac_cross_pathway_matrix_by_fold.csv", cptac_cross)
        write_csv(OUT_DIR / "cptac_cross_pathway_specificity_by_fold.csv", cross_summary)
        write_csv(OUT_DIR / "cptac_cross_pathway_specificity_summary.csv", cross_macro)
        write_csv(OUT_DIR / "hest_spot_pathway_metrics.csv", hest_spot_metric)
        write_csv(OUT_DIR / "hest_pathology_zone_metrics.csv", hest_zone_metric)
        write_csv(OUT_DIR / "hest_patient_cluster_summary.csv", cluster_summary)
        write_csv(OUT_DIR / "hest_zone_patient_cluster_summary.csv", zone_summary)
        write_csv(OUT_DIR / "hest_spot_pathway_targets.csv", hest_targets_df)
        write_csv(OUT_DIR / "hest_pathology_annotations.csv", hest_annotations_df)
        write_csv(OUT_DIR / "hest_gene_coverage.csv", pd.DataFrame(coverage_rows))
        output_hashes = {path.name: sha256(path) for path in sorted(OUT_DIR.iterdir())
                         if path.is_file() and path.name not in {"summary.json", "run_status.json"}}
        summary = {"status": "W2_1_EXTERNAL_ROUTE_EVALUATION_COMPLETE", "completed_at_utc": now(),
                   "n_cptac_cases": 106, "n_cptac_fold_route_pathway_predictions": int(len(cptac_join)),
                   "n_cptac_pathway_metric_rows": int(len(cptac_metrics_df)),
                   "cptac_macro_summary": cptac_summary.to_dict(orient="records"),
                   "cptac_cross_pathway_specificity": cross_macro.to_dict(orient="records"),
                   "n_hest_cancer_slides": int(hest_targets_df["case_id"].nunique()),
                   "n_hest_patient_clusters": int(hest_targets_df["patient_id"].nunique()),
                   "n_hest_spots": int(hest_annotations_df.groupby("case_id").size().sum()),
                   "hest_patient_cluster_pathway_summary": cluster_summary.to_dict(orient="records"),
                   "hest_zone_summary": zone_summary.to_dict(orient="records"),
                   "target_model_fitting": False, "target_route_selection": False,
                   "claim_boundary": "CPTAC metrics assess cross-platform bulk pathway association. HEST metrics assess exploratory spot-level correspondence and enrichment in pathologist-labeled zones; attention is model routing relevance, not pathway activity or causal localization.",
                   "output_sha256": output_hashes}
        write_json(OUT_DIR / "summary.json", summary)
        write_json(status_path, {"status": summary["status"], "completed_at_utc": summary["completed_at_utc"],
                                 "target_data_read": True, "target_model_fitting": False,
                                 "protocol_sha256": sha256(OUT_DIR / "protocol.json"),
                                 "output_sha256": output_hashes})
        print(json.dumps(summary, indent=2, allow_nan=False), flush=True)
    except Exception as exc:
        write_json(status_path, {"status": "FAILED", "error": f"{type(exc).__name__}: {exc}",
                                 "failed_at_utc": now(), "target_model_fitting": False,
                                 "protocol_sha256": sha256(OUT_DIR / "protocol.json")})
        raise


if __name__ == "__main__":
    main()
