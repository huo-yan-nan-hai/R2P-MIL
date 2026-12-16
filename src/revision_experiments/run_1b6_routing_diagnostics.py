#!/usr/bin/env python3
"""Label-free prototype and pathway-routing diagnostics for TCGA/CPTAC WSIs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr


ROOT = Path("/home/datasets/public_datasets/zyb_data/CRC")
PUBLIC = Path("/home/datasets/public_datasets/CRC_public_dataset/multimodal/CPTAC_COAD_WSI_RNA")
STEP2 = ROOT / "data/tcga_crc_multimodal_step2_20260717_hallmark20_hvg_exclude_bad25"
RESULTS = ROOT / "results/jbhi_resubmission"
FOLD_LOCAL = RESULTS / "fold_local_rna"
SCRIPTS = ROOT / "results/jbhi_major_revision_20261214/scripts"
INFERENCE_ROOT = ROOT / "results/jbhi_major_revision_20261214/wave1_zero_shot"
TCGA_FEATURE_MANIFEST = STEP2 / "paired_wsi_rna_case_manifest.csv"
TCGA_FOLDS = STEP2 / "paired_5fold.csv"
CPTAC_FEATURE_MANIFEST = INFERENCE_ROOT / "1B_3_cptac_hallmark_frozen/feature_manifest.csv"
CPTAC_RNA_MANIFEST = PUBLIC / "manifests/cptac_coad_wsi_rna_case_manifest.csv"
OUT_DIR = INFERENCE_ROOT / "1B_6_routing_diagnostics"
GPU_INDEX = 4
GPU_UUID = "GPU-d7b6159f-317b-3293-0ae7-f0b131e28f9a"
GRID_SIZE = 3584.0
SEED = 20260715
EXPECTED_FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
CHECKPOINT_FOLDER = "r2p_foldlocal"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_safe(value):
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path: Path, payload: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(json_safe(payload), indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, index=False, float_format="%.12g")
    temp.replace(path)


def route_divergence(region_weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(region_weights, dtype=np.float64)
    weights = np.maximum(weights, 1e-15)
    weights /= weights.sum(axis=0, keepdims=True)
    pathways = weights.shape[1]
    result = np.zeros((pathways, pathways), dtype=np.float64)
    log_two = np.log(2.0)
    for left in range(pathways):
        p = weights[:, left]
        for right in range(left + 1, pathways):
            q = weights[:, right]
            mid = 0.5 * (p + q)
            js = 0.5 * np.sum(p * np.log(p / mid)) + 0.5 * np.sum(q * np.log(q / mid))
            result[left, right] = result[right, left] = float(js / log_two)
    return result


def summarize_route(patch_pathway: np.ndarray, region_id: np.ndarray, n_regions: int,
                    pathway_names: list[str], pathway_readout: np.ndarray,
                    cohort: str, case_id: str, patient_id: str, fold: int,
                    n_slides: int) -> tuple[dict, list[dict], np.ndarray]:
    weights = np.asarray(patch_pathway, dtype=np.float64)
    region_id = np.asarray(region_id, dtype=np.int64)
    if weights.ndim != 2 or weights.shape[1] != len(pathway_names) or weights.shape[0] != len(region_id):
        raise ValueError(f"Malformed patch routing array for {cohort}/{case_id}/fold{fold}")
    if region_id.min(initial=0) < 0 or region_id.max(initial=0) >= n_regions or not np.isfinite(weights).all():
        raise ValueError(f"Invalid region identifiers or routing values for {cohort}/{case_id}/fold{fold}")
    patch_sums = weights.sum(axis=0)
    if not np.allclose(patch_sums, 1.0, rtol=0, atol=3e-4):
        raise ValueError(f"Pathway patch weights do not sum to one: {cohort}/{case_id}/fold{fold}")
    region_weights = np.zeros((n_regions, len(pathway_names)), dtype=np.float64)
    np.add.at(region_weights, region_id, weights)
    if not np.allclose(region_weights.sum(axis=0), 1.0, rtol=0, atol=3e-4):
        raise ValueError(f"Region pathway weights do not sum to one: {cohort}/{case_id}/fold{fold}")
    entropy = -np.sum(np.where(region_weights > 0, region_weights * np.log(np.maximum(region_weights, 1e-15)), 0), axis=0)
    norm_entropy = entropy / np.log(max(n_regions, 2))
    top_mass = region_weights.max(axis=0)
    js = route_divergence(region_weights)
    offdiag = js[np.triu_indices(len(pathway_names), k=1)]
    patient_row = {
        "cohort": cohort, "case_id": case_id, "patient_id": patient_id, "fold": int(fold),
        "n_slides": int(n_slides), "n_patches": int(len(weights)), "n_regions": int(n_regions),
        "mean_normalized_region_entropy": float(norm_entropy.mean()),
        "mean_effective_regions": float(np.exp(entropy).mean()),
        "mean_top_region_mass": float(top_mass.mean()),
        "mean_pairwise_pathway_js": float(offdiag.mean()),
    }
    pathway_rows = [{
        "cohort": cohort, "case_id": case_id, "patient_id": patient_id, "fold": int(fold),
        "pathway": pathway_names[index], "normalized_region_entropy": float(norm_entropy[index]),
        "effective_regions": float(np.exp(entropy[index])), "top_region_mass": float(top_mass[index]),
        "pathway_readout": float(pathway_readout[index]),
    } for index in range(len(pathway_names))]
    return patient_row, pathway_rows, js


def validate_inputs(retrieval, trainer) -> dict:
    if sha256(TCGA_FOLDS) != EXPECTED_FOLD_SHA256:
        raise ValueError("Locked TCGA fold manifest hash changed")
    folds = pd.read_csv(TCGA_FOLDS, dtype={"case_id": str})
    folds["case_id"] = folds["case_id"].astype(str).str.strip()
    folds["fold"] = pd.to_numeric(folds["fold"], errors="raise").astype(int)
    if len(folds) != 344 or folds["case_id"].duplicated().any() or set(folds["fold"]) != set(range(5)):
        raise ValueError("TCGA locked folds must contain 344 unique cases across five folds")

    tcga = pd.read_csv(TCGA_FEATURE_MANIFEST, usecols=["case_id", "uni2h_feature_h5s"], dtype=str)
    tcga["case_id"] = tcga["case_id"].astype(str).str.strip()
    if len(tcga) != 344 or tcga["case_id"].duplicated().any() or set(tcga["case_id"]) != set(folds["case_id"]):
        raise ValueError("TCGA feature manifest differs from the locked patient set")
    tcga["patient_id"] = tcga["case_id"]
    tcga["cohort"] = "TCGA"
    tcga["n_slides"] = tcga["uni2h_feature_h5s"].fillna("").map(lambda value: len([p for p in value.split(";") if p]))

    cptac = pd.read_csv(CPTAC_FEATURE_MANIFEST, dtype={"case_id": str, "patient_id": str, "uni2h_feature_h5s": str})
    if not {"case_id", "patient_id", "uni2h_feature_h5s", "n_slides"}.issubset(cptac.columns):
        raise ValueError("CPTAC frozen feature manifest schema differs")
    cptac["case_id"] = cptac["case_id"].astype(str).str.strip()
    cptac["patient_id"] = cptac["patient_id"].astype(str).str.strip()
    cptac["cohort"] = "CPTAC-COAD"
    cptac["n_slides"] = pd.to_numeric(cptac["n_slides"], errors="raise").astype(int)
    if len(cptac) != 106 or cptac["case_id"].duplicated().any() or int(cptac["n_slides"].sum()) != 223:
        raise ValueError("CPTAC feature manifest must cover 106 cases and 223 slides")
    if not set(tcga["case_id"]).isdisjoint(set(cptac["case_id"])):
        raise ValueError("TCGA and CPTAC case identifiers unexpectedly overlap")

    tissue = pd.read_csv(CPTAC_RNA_MANIFEST, usecols=["case_id", "patient_id", "sample_type", "wsi_count"],
                         dtype={"case_id": str, "patient_id": str, "sample_type": str})
    tissue["case_id"] = tissue["case_id"].astype(str).str.strip()
    tissue["patient_id"] = tissue["patient_id"].astype(str).str.strip()
    tissue["wsi_count"] = pd.to_numeric(tissue["wsi_count"], errors="raise").astype(int)
    if len(tissue) != 106 or tissue["case_id"].duplicated().any() or set(tissue["case_id"]) != set(cptac["case_id"]):
        raise ValueError("CPTAC sample-type metadata does not map one-to-one to WSI feature cases")
    if not tissue.set_index("case_id")["patient_id"].eq(cptac.set_index("case_id")["patient_id"]).all():
        raise ValueError("CPTAC sample-type and WSI feature patient identifiers differ")
    if not tissue.set_index("case_id")["wsi_count"].eq(cptac.set_index("case_id")["n_slides"]).all():
        raise ValueError("CPTAC sample-type metadata and feature slide counts differ")
    if not tissue["sample_type"].eq("Primary Tumor").all() or int(tissue["wsi_count"].sum()) != 223:
        raise ValueError("The locked paired CPTAC cohort is not all primary tumor / 223 slides")

    combined = pd.concat([tcga, cptac], ignore_index=True)[["case_id", "patient_id", "uni2h_feature_h5s", "cohort", "n_slides"]]
    feature_rows = []
    for row in combined.itertuples(index=False):
        paths = [Path(value) for value in str(row.uni2h_feature_h5s).split(";") if value]
        if len(paths) != int(row.n_slides):
            raise ValueError(f"Slide count mismatch for {row.cohort}/{row.case_id}")
        for path in paths:
            if not path.is_file():
                raise FileNotFoundError(path)
            with h5py.File(path, "r") as handle:
                if "features" not in handle or "coords" not in handle:
                    raise ValueError(f"Missing UNI2-h datasets in {path}")
                shape = tuple(handle["features"].shape)
                coords_shape = tuple(handle["coords"].shape)
                if len(shape) != 2 or shape[1] != 1536 or coords_shape != (shape[0], 2) or shape[0] < 1:
                    raise ValueError(f"Invalid UNI2-h H5 feature contract: {path}")
                feature_rows.append({"cohort": row.cohort, "case_id": row.case_id, "patient_id": row.patient_id,
                                     "feature_h5": str(path), "n_patches": int(shape[0]),
                                     "feature_dim": int(shape[1]), "feature_dtype": str(handle["features"].dtype),
                                     "file_size_bytes": path.stat().st_size})

    checkpoints, pathway_names, pathway_genes = {}, None, {}
    for fold in range(5):
        protocol_path = RESULTS / CHECKPOINT_FOLDER / f"protocol_fold{fold}.json"
        checkpoint_path = RESULTS / CHECKPOINT_FOLDER / "pretraining" / f"fold{fold}.pt"
        completion_path = RESULTS / CHECKPOINT_FOLDER / "pretraining" / f"fold{fold}_completion.json"
        if not all(path.is_file() for path in (protocol_path, checkpoint_path, completion_path)):
            raise FileNotFoundError(f"Missing R2P-MIL source fold {fold} checkpoint/protocol")
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        completion = json.loads(completion_path.read_text(encoding="utf-8"))
        checkpoint_hash = sha256(checkpoint_path)
        if protocol.get("method") != "r2p" or protocol.get("outer_fold_sha256") != EXPECTED_FOLD_SHA256:
            raise ValueError(f"R2P fold {fold} protocol/fold lock mismatch")
        if completion.get("status") != "completed" or completion.get("sha256") != checkpoint_hash:
            raise ValueError(f"R2P fold {fold} checkpoint completion/hash mismatch")
        payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if int(payload.get("fold", -1)) != fold or payload.get("protocol_id") != protocol.get("protocol_id"):
            raise ValueError(f"R2P fold {fold} checkpoint is not bound to its protocol")
        heldout = set(folds.loc[folds["fold"].eq(fold), "case_id"].astype(str))
        train_cases = set(map(str, payload.get("train_cases", [])))
        val_cases = set(map(str, payload.get("validation_cases", [])))
        if heldout & (train_cases | val_cases):
            raise ValueError(f"TCGA heldout cases leaked into R2P fold {fold} pretraining splits")
        names = list(payload.get("rna_preprocessing_manifest", {}).get("pathway_names", []))
        if len(names) != 20 or (pathway_names is not None and names != pathway_names):
            raise ValueError(f"R2P fold {fold} Hallmark pathway order differs")
        pathway_names = names
        source_manifest_path = FOLD_LOCAL / f"fold{fold}" / "manifest.json"
        source_manifest = json.loads(source_manifest_path.read_text(encoding="utf-8"))
        if int(source_manifest.get("fold", -1)) != fold or source_manifest.get("outer_fold_sha256") != EXPECTED_FOLD_SHA256:
            raise ValueError(f"Fold-local source gene-set manifest mismatch at fold {fold}")
        intersections = source_manifest.get("gene_intersections", {})
        if list(source_manifest.get("pathway_names", [])) != pathway_names or set(intersections) != set(pathway_names):
            raise ValueError(f"R2P fold {fold} gene intersections do not match pathway order")
        pathway_genes[fold] = {name: set(map(str.upper, intersections[name])) for name in pathway_names}
        checkpoints[fold] = {"protocol": protocol_path, "checkpoint": checkpoint_path,
                             "completion": completion_path, "protocol_id": protocol["protocol_id"],
                             "checkpoint_sha256": checkpoint_hash,
                             "source_gene_manifest": source_manifest_path,
                             "source_gene_manifest_sha256": sha256(source_manifest_path)}
        del payload

    if len(feature_rows) != sum(int(row) for row in combined["n_slides"]):
        raise ValueError("H5 feature audit slide count differs from case manifests")
    return {"folds": folds, "tcga": tcga, "cptac": cptac, "tissue": tissue,
            "combined_manifest": combined, "feature_rows": feature_rows,
            "checkpoints": checkpoints, "pathway_names": pathway_names, "pathway_genes": pathway_genes}


def prototype_diagnostics(model, fold: int, pathway_names: list[str], pathway_genes: dict[str, set[str]]) -> tuple[list[dict], dict]:
    prototype = F.normalize(model.pathway_proto.detach().float(), dim=1).cpu().numpy().astype(np.float64)
    cosine = prototype @ prototype.T
    pairs, proto_values, jaccard_values = [], [], []
    for i, left in enumerate(pathway_names):
        for j, right in enumerate(pathway_names):
            if i == j:
                continue
            a, b = pathway_genes[left], pathway_genes[right]
            union = len(a | b)
            jaccard = len(a & b) / union if union else 0.0
            pairs.append({"fold": fold, "pathway_i": left, "pathway_j": right,
                          "prototype_cosine": float(cosine[i, j]), "gene_set_jaccard": float(jaccard)})
            if i < j:
                proto_values.append(float(cosine[i, j]))
                jaccard_values.append(float(jaccard))
    rho = float(spearmanr(proto_values, jaccard_values).statistic)
    summary = {"fold": fold, "prototype_mean_offdiagonal_cosine": float(np.mean(proto_values)),
               "prototype_mean_absolute_offdiagonal_cosine": float(np.mean(np.abs(proto_values))),
               "prototype_max_absolute_offdiagonal_cosine": float(np.max(np.abs(proto_values))),
               "prototype_vs_gene_overlap_spearman": rho, "n_pathway_pairs": len(proto_values)}
    return pairs, summary


def gpu_snapshot(retrieval) -> dict:
    result = subprocess.run(["nvidia-smi", f"--id={GPU_INDEX}", "--query-gpu=index,uuid,memory.used,utilization.gpu",
                             "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True)
    fields = [part.strip() for part in result.stdout.strip().split(",")]
    observed = {"index": int(fields[0]), "uuid": fields[1], "memory_used_mib": int(fields[2]),
                "utilization_percent": int(fields[3])}
    if observed["index"] != GPU_INDEX or observed["uuid"] != GPU_UUID:
        raise RuntimeError(f"GPU4 identity mismatch: {observed}")
    if observed["memory_used_mib"] >= 500 or observed["utilization_percent"] != 0:
        raise RuntimeError(f"GPU4 is not idle enough for this run: {observed}")
    apps = subprocess.run(["nvidia-smi", f"--id={GPU_INDEX}", "--query-compute-apps=pid,process_name,used_memory",
                           "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True)
    if apps.stdout.strip():
        raise RuntimeError(f"GPU4 has active compute processes: {apps.stdout.strip()}")
    return observed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "4")
    sys.path.insert(0, str(SCRIPTS))
    import run_1b4_tcga_crossmodal_retrieval as retrieval

    trainer = retrieval.imports()
    assets = validate_inputs(retrieval, trainer)
    pathway_names = assets["pathway_names"]
    if args.preflight_only:
        print(json.dumps({"status": "1B6_PREFLIGHT_PASS", "n_tcga_cases": len(assets["tcga"]),
                          "n_cptac_cases": len(assets["cptac"]), "n_cptac_slides": int(assets["cptac"]["n_slides"].sum()),
                          "n_feature_files": len(assets["feature_rows"]), "pathways": pathway_names,
                          "cptac_primary_tumor_cases": int(assets["tissue"]["sample_type"].eq("Primary Tumor").sum()),
                          "per_slide_tissue_type_available": False, "outcome_labels_read": False}, indent=2), flush=True)
        return
    if OUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite routing diagnostics output: {OUT_DIR}")
    if (os.environ.get("CUDA_EXPERIMENT_MODE") != "gated"
            or os.environ.get("CRC_EXPERIMENT_GPU_INDEX") != str(GPU_INDEX)
            or os.environ.get("CRC_EXPERIMENT_GPU_UUID") != GPU_UUID
            or os.environ.get("CUDA_VISIBLE_DEVICES") != str(GPU_INDEX)):
        raise RuntimeError("GPU environment is not explicitly gated to the approved GPU4 UUID")
    gpu_before = gpu_snapshot(retrieval)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing CPU fallback")

    OUT_DIR.mkdir(parents=True, exist_ok=False)
    started = now()
    source_hashes = {"tcga_folds": sha256(TCGA_FOLDS), "tcga_feature_manifest": sha256(TCGA_FEATURE_MANIFEST),
                     "cptac_feature_manifest": sha256(CPTAC_FEATURE_MANIFEST), "cptac_rna_manifest": sha256(CPTAC_RNA_MANIFEST),
                     "cptac_frozen_inference_protocol": sha256(INFERENCE_ROOT / "1B_3_cptac_hallmark_frozen/protocol.json"),
                     "retrieval_helper": sha256(SCRIPTS / "run_1b4_tcga_crossmodal_retrieval.py")}
    for fold, paths in assets["checkpoints"].items():
        source_hashes[f"r2p_fold{fold}_checkpoint"] = paths["checkpoint_sha256"]
        source_hashes[f"r2p_fold{fold}_protocol"] = sha256(paths["protocol"])
        source_hashes[f"r2p_fold{fold}_gene_manifest"] = paths["source_gene_manifest_sha256"]
    protocol = {
        "status": "LOCKED_BEFORE_LABEL_FREE_ROUTING_INFERENCE", "locked_at_utc": started,
        "analysis": "Exploratory R2P-MIL prototype and pathway-conditioned region-routing summaries",
        "tcga_case_rule": "Each patient is evaluated with only the R2P-MIL source checkpoint whose outer fold holds that patient out.",
        "cptac_case_rule": "Each CPTAC case is evaluated with all five frozen TCGA R2P-MIL pretraining checkpoints; route metrics are summarized across source folds.",
        "cptac_sample_type_audit": "The paired CPTAC RNA/WSI case manifest marks all 106 matched cases as Primary Tumor and maps 223 WSIs. Per-slide tissue-type annotations are absent from the locked feature manifest; no per-slide tumor-only sensitivity analysis is inferred.",
        "routing_definition": "patch_pathway = within-region patch attention multiplied by pathway-to-region attention; region distributions are recovered by summing patch weights within each region.",
        "reported_diagnostics": ["normalized region entropy", "effective number of regions", "maximum single-region mass", "mean pairwise pathway Jensen-Shannon divergence", "prototype cosine similarity", "prototype similarity versus Hallmark gene-set Jaccard"],
        "pathway_names": pathway_names, "n_tcga_cases": 344, "n_cptac_cases": 106, "n_cptac_slides": 223,
        "grid_size_level0": GRID_SIZE, "patch_coordinates_used": True,
        "target_rna_read": False, "outcome_labels_read": False, "checkpoint_fitting": False,
        "feature_manifest_hashes": source_hashes, "gpu_index": GPU_INDEX, "gpu_uuid": GPU_UUID,
        "gpu_prelaunch_snapshot": gpu_before, "feature_h5_contracts": assets["feature_rows"],
        "claim_boundary": "Attention summaries quantify model routing only; they are not local pathway-expression estimates or spatial biological validation.",
        "per_slide_tissue_type_available": False, "manuscript_tex_modified": False,
    }
    protocol_path = OUT_DIR / "protocol.json"
    write_json(protocol_path, protocol)
    status_path = OUT_DIR / "run_status.json"
    write_json(status_path, {"status": "RUNNING", "started_at_utc": started, "outcome_labels_read": False,
                             "target_rna_read": False, "completed_folds": [], "protocol_sha256": sha256(protocol_path)})

    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats()
    feature_store = trainer.PatientFeatures(assets["combined_manifest"])
    feature_store.region_cache = trainer.regional.RegionFeatureCache(
        assets["combined_manifest"], "uni2h", 0, SEED, resample_each_epoch=False
    )
    tcga_by_fold = {fold: sorted(assets["folds"].loc[assets["folds"]["fold"].eq(fold), "case_id"].astype(str).tolist())
                    for fold in range(5)}
    cptac_cases = assets["cptac"].sort_values("case_id").to_dict("records")
    tcga_patient = assets["tcga"].set_index("case_id")["patient_id"].astype(str).to_dict()
    cptac_patient = assets["cptac"].set_index("case_id")["patient_id"].astype(str).to_dict()
    cptac_slides = assets["cptac"].set_index("case_id")["n_slides"].astype(int).to_dict()
    tcga_slides = assets["tcga"].set_index("case_id")["n_slides"].astype(int).to_dict()
    all_patient_rows, all_pathway_rows, all_proto_rows, all_proto_summaries = [], [], [], []
    js_fold_matrices = []
    try:
        for fold in range(5):
            paths = assets["checkpoints"][fold]
            payload = torch.load(paths["checkpoint"], map_location="cpu", weights_only=False)
            model, gene_encoder = retrieval.build_r2p(trainer, payload, "full", device)
            model.eval()
            del gene_encoder
            proto_rows, proto_summary = prototype_diagnostics(
                model, fold, pathway_names, assets["pathway_genes"][fold]
            )
            all_proto_rows.extend(proto_rows)
            all_proto_summaries.append(proto_summary)
            fold_patient_rows, fold_pathway_rows = [], []
            js_sums = {"TCGA": np.zeros((20, 20), dtype=np.float64), "CPTAC-COAD": np.zeros((20, 20), dtype=np.float64)}
            js_counts = {"TCGA": 0, "CPTAC-COAD": 0}

            case_groups = [("TCGA", case, tcga_patient[case], tcga_slides[case]) for case in tcga_by_fold[fold]]
            case_groups += [("CPTAC-COAD", row["case_id"], cptac_patient[row["case_id"]], cptac_slides[row["case_id"]])
                            for row in cptac_cases]
            with torch.inference_mode():
                for index, (cohort, case_id, patient_id, n_slides) in enumerate(case_groups, start=1):
                    x, region_id, n_regions, centers, region_slide, local, coords, _ = trainer.regional.prepare_case_region(
                        feature_store.region_cache, case_id, GRID_SIZE, device, resample=False
                    )
                    result = model(x, region_id, n_regions, centers, region_slide, local, want_heatmap=True)
                    patch_weights = result["patch_pathway"].detach().float().cpu().numpy()
                    region_ids = result["region_id"].detach().cpu().numpy()
                    pathway_readout = result["pathway"].detach().float().cpu().numpy()
                    patient_row, pathway_rows, js = summarize_route(
                        patch_weights, region_ids, n_regions, pathway_names, pathway_readout,
                        cohort, str(case_id), str(patient_id), fold, n_slides
                    )
                    fold_patient_rows.append(patient_row)
                    fold_pathway_rows.extend(pathway_rows)
                    js_sums[cohort] += js
                    js_counts[cohort] += 1
                    retrieval.clear_region_case(feature_store.region_cache, str(case_id))
                    feature_store.cache.pop(str(case_id), None)
                    del x, region_id, centers, region_slide, local, coords, result, patch_weights, region_ids, pathway_readout
                    if index % 20 == 0:
                        print(f"fold{fold}: {index}/{len(case_groups)} cases", flush=True)
            for cohort in ("TCGA", "CPTAC-COAD"):
                if js_counts[cohort]:
                    matrix = js_sums[cohort] / js_counts[cohort]
                    for i, left in enumerate(pathway_names):
                        for j, right in enumerate(pathway_names):
                            js_fold_matrices.append({"cohort": cohort, "fold": fold, "pathway_i": left,
                                                    "pathway_j": right, "mean_js_divergence": float(matrix[i, j]),
                                                    "n_cases": int(js_counts[cohort])})
            all_patient_rows.extend(fold_patient_rows)
            all_pathway_rows.extend(fold_pathway_rows)
            write_csv(OUT_DIR / f"routing_patient_fold{fold}.csv", pd.DataFrame(fold_patient_rows))
            write_csv(OUT_DIR / f"routing_pathway_fold{fold}.csv", pd.DataFrame(fold_pathway_rows))
            write_json(status_path, {"status": "RUNNING", "started_at_utc": started,
                                     "updated_at_utc": now(), "outcome_labels_read": False,
                                     "target_rna_read": False, "completed_folds": list(range(fold + 1)),
                                     "completed_case_fold_rows": len(all_patient_rows),
                                     "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                                     "protocol_sha256": sha256(protocol_path)})
            del payload, model
            feature_store.cache.clear()
            feature_store.region_cache._cache.clear()
            feature_store.region_cache._region_cache.clear()
            torch.cuda.empty_cache()
            print(f"COMPLETED fold{fold}: TCGA={len(tcga_by_fold[fold])}; CPTAC={len(cptac_cases)}", flush=True)

        patient_fold = pd.DataFrame(all_patient_rows)
        pathway_fold = pd.DataFrame(all_pathway_rows)
        prototype_pairs = pd.DataFrame(all_proto_rows)
        prototype_summary = pd.DataFrame(all_proto_summaries)
        js_matrices = pd.DataFrame(js_fold_matrices)
        if len(patient_fold) != 344 + 5 * 106 or len(pathway_fold) != (344 + 5 * 106) * 20:
            raise ValueError("Incomplete TCGA/CPTAC routing coverage")
        if patient_fold.duplicated(["cohort", "case_id", "fold"]).any() or pathway_fold.duplicated(["cohort", "case_id", "fold", "pathway"]).any():
            raise ValueError("Duplicate case-fold routing rows")
        if not patient_fold.loc[patient_fold["cohort"].eq("TCGA")].groupby("case_id")["fold"].nunique().eq(1).all():
            raise ValueError("TCGA heldout cases were not routed by exactly one source fold")
        if not patient_fold.loc[patient_fold["cohort"].eq("CPTAC-COAD")].groupby("case_id")["fold"].nunique().eq(5).all():
            raise ValueError("CPTAC cases do not have all five source-fold routes")
        write_csv(OUT_DIR / "routing_patient_fold_metrics.csv", patient_fold)
        write_csv(OUT_DIR / "routing_pathway_fold_metrics.csv", pathway_fold)
        write_csv(OUT_DIR / "prototype_cosine_vs_gene_overlap.csv", prototype_pairs)
        write_csv(OUT_DIR / "prototype_diagnostics_by_fold.csv", prototype_summary)
        write_csv(OUT_DIR / "pathway_route_js_matrices_by_fold.csv", js_matrices)

        group_rows = []
        for cohort, group in patient_fold.groupby("cohort", sort=False):
            for metric in ("mean_normalized_region_entropy", "mean_effective_regions", "mean_top_region_mass", "mean_pairwise_pathway_js"):
                vals = group[metric].to_numpy(dtype=float)
                group_rows.append({"cohort": cohort, "metric": metric, "mean": float(np.mean(vals)),
                                   "sd": float(np.std(vals, ddof=1)), "n_case_fold_rows": int(len(vals)),
                                   "n_unique_cases": int(group["case_id"].nunique()),
                                   "n_source_fold_routes": int(group["fold"].nunique())})
        write_csv(OUT_DIR / "routing_diagnostics_summary.csv", pd.DataFrame(group_rows))
        tissue_audit = assets["tissue"].copy()
        tissue_audit["per_slide_tissue_type_available"] = False
        tissue_audit["interpretation"] = "Case-level paired RNA sample type is Primary Tumor; no per-slide tissue-type field in locked WSI feature manifest."
        write_csv(OUT_DIR / "cptac_sample_type_audit.csv", tissue_audit)
        write_csv(OUT_DIR / "feature_file_contracts.csv", pd.DataFrame(assets["feature_rows"]))
        output_hashes = {path.name: sha256(path) for path in sorted(OUT_DIR.iterdir())
                         if path.is_file() and path.name not in {"summary.json", "run_status.json"}}
        summary = {
            "status": "WAVE1B6_PROTOTYPE_ROUTING_DIAGNOSTICS_COMPLETE",
            "finished_at_utc": now(), "runtime_seconds": None,
            "n_tcga_cases": 344, "n_tcga_case_fold_routes": 344,
            "n_cptac_cases": 106, "n_cptac_case_fold_routes": 530, "n_cptac_slides": 223,
            "n_case_fold_route_rows": len(patient_fold), "n_pathway_case_fold_rows": len(pathway_fold),
            "n_feature_h5_files_audited": len(assets["feature_rows"]), "n_prototype_pair_rows": len(prototype_pairs),
            "n_js_matrix_rows": len(js_matrices), "cptac_primary_tumor_cases": int(assets["tissue"]["sample_type"].eq("Primary Tumor").sum()),
            "per_slide_tissue_type_available": False, "tumor_only_sensitivity": "not indicated/estimable: all paired cases are primary-tumor samples and slide-level tissue labels are absent",
            "target_rna_read": False, "outcome_labels_read": False,
            "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
            "interpretation_boundary": "Pathway routing and prototype diagnostics describe model attention structure, not local expression or biological pathway activation.",
            "output_sha256": output_hashes,
        }
        write_json(OUT_DIR / "summary.json", summary)
        write_json(status_path, {"status": summary["status"], "finished_at_utc": summary["finished_at_utc"],
                                 "outcome_labels_read": False, "target_rna_read": False,
                                 "n_case_fold_route_rows": len(patient_fold), "n_pathway_case_fold_rows": len(pathway_fold),
                                 "gpu_peak_allocated_bytes": summary["gpu_peak_allocated_bytes"],
                                 "protocol_sha256": sha256(protocol_path), "output_sha256": output_hashes})
        print(json.dumps(summary, indent=2), flush=True)
    except Exception:
        write_json(status_path, {"status": "FAILED_WAVE1B6_ROUTING_DIAGNOSTICS", "failed_at_utc": now(),
                                 "outcome_labels_read": False, "target_rna_read": False,
                                 "completed_folds": json.loads(status_path.read_text()).get("completed_folds", []),
                                 "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
