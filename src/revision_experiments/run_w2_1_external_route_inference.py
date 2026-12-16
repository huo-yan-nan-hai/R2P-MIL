#!/usr/bin/env python3
"""Label-free CPTAC/HEST inference for frozen cosine pathway-route variants."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch


ROOT = Path("/home/datasets/public_datasets/zyb_data/CRC")
PUBLIC = Path("/home/datasets/public_datasets")
REVISION = ROOT / "results/jbhi_major_revision_20261214"
SCRIPTS = REVISION / "scripts"
OUT_DIR = REVISION / "wave2_zero_shot/W2_1_external_route_inference_20261215_attempt2"
HEST_ROOT = PUBLIC / "CRC_public_dataset/multimodal/HEST_CRC"
HEST_FEATURES = ROOT / "wsi_features/HEST_CRC_UNI2H_20x224"
HEST_MAPPING = REVISION / "wave2_zero_shot/W2_data_contract_audit_retry5_20261215/hest_annotation_feature_mapping.csv"
HEST_ANNOTATIONS = HEST_ROOT / "source_annotations/ZEN/Pathology_SpotAnnotations.zip"
GPU_INDEX = 4
GPU_UUID = "GPU-d7b6159f-317b-3293-0ae7-f0b131e28f9a"
GRID_SIZE = 3584.0
SEED = 20260715
EXPECTED_FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, index=False, float_format="%.12g")
    temp.replace(path)


def gpu_snapshot(check_compute_apps: bool = True) -> dict:
    query = subprocess.run(["nvidia-smi", f"--id={GPU_INDEX}",
                            "--query-gpu=index,uuid,memory.used,utilization.gpu",
                            "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True)
    fields = [item.strip() for item in query.stdout.strip().split(",")]
    snapshot = {"index": int(fields[0]), "uuid": fields[1], "memory_used_mib": int(fields[2]),
                "utilization_percent": int(fields[3])}
    if snapshot["index"] != GPU_INDEX or snapshot["uuid"] != GPU_UUID:
        raise RuntimeError(f"GPU4 identity mismatch: {snapshot}")
    if snapshot["memory_used_mib"] >= 500 or snapshot["utilization_percent"] != 0:
        raise RuntimeError(f"GPU4 is not idle enough: {snapshot}")
    if check_compute_apps:
        apps = subprocess.run(["nvidia-smi", f"--id={GPU_INDEX}",
                               "--query-compute-apps=pid,process_name,used_memory",
                               "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True)
        if apps.stdout.strip():
            raise RuntimeError(f"GPU4 has active compute applications: {apps.stdout.strip()}")
    return snapshot


def load_hest_manifest() -> tuple[pd.DataFrame, dict[str, str]]:
    if not HEST_MAPPING.is_file() or not HEST_ANNOTATIONS.is_file():
        raise FileNotFoundError("Audited HEST mapping or source annotation archive is missing")
    mapping = pd.read_csv(HEST_MAPPING, dtype=str)
    required = {"annotation_member", "annotation_sample_id", "hest_id", "metadata", "feature_path", "feature_exists", "barcode_match"}
    if not required.issubset(mapping.columns):
        raise ValueError(f"HEST mapping schema mismatch: {sorted(mapping.columns)}")
    rows = []
    with zipfile.ZipFile(HEST_ANNOTATIONS) as archive:
        archive_names = set(archive.namelist())
    for row in mapping.itertuples(index=False):
        if str(row.feature_exists).lower() != "true" or not str(row.hest_id).strip():
            continue
        metadata = json.loads(row.metadata)
        if metadata.get("disease_state") != "Cancer":
            continue
        member = str(row.annotation_member)
        if member not in archive_names:
            raise FileNotFoundError(f"Mapped pathology source member is absent: {member}")
        match = json.loads(row.barcode_match)
        if not (match.get("annotation_coverage") == 1.0 and match.get("feature_coverage") == 1.0
                and match.get("annotation_n") == match.get("feature_n") == match.get("intersection")):
            raise ValueError(f"HEST barcode coverage is not exact for {row.hest_id}")
        feature = Path(str(row.feature_path))
        if not feature.is_file() or sha256(feature) != str(row.feature_sha256):
            raise ValueError(f"HEST UNI2-h feature hash differs from the audited mapping: {feature}")
        with h5py.File(feature, "r") as h5:
            if tuple(h5["features"].shape)[1:] != (1536,) or "barcode" not in h5 or "coords" not in h5:
                raise ValueError(f"Invalid HEST UNI2-h feature contract: {feature}")
            if len(h5["features"]) != len(h5["barcode"]) or tuple(h5["coords"].shape) != (len(h5["features"]), 2):
                raise ValueError(f"HEST feature/barcode/coordinate row mismatch: {feature}")
        rows.append({"case_id": str(row.hest_id), "patient_id": str(row.annotation_sample_id).split("_")[0],
                     "sample_id": str(row.annotation_sample_id), "feature_h5": str(feature),
                     "uni2h_feature_h5s": str(feature), "annotation_member": member,
                     "disease_state": metadata["disease_state"], "n_slides": 1,
                     "n_spots": int(match["feature_n"]), "metadata_path": metadata.get("metadata_path")})
    frame = pd.DataFrame(rows).sort_values(["patient_id", "sample_id"]).reset_index(drop=True)
    if len(frame) != 12 or frame["case_id"].duplicated().any():
        raise ValueError(f"Expected 12 unique Cancer HEST slides; found {len(frame)}")
    members = dict(zip(frame["case_id"], frame["annotation_member"]))
    return frame, members


def load_model(retrieval, trainer, checkpoint: Path, device):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model, gene_encoder = retrieval.build_r2p(trainer, payload, "full", device)
    del gene_encoder
    model.eval()
    return model, payload


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "4")
    sys.path.insert(0, str(SCRIPTS))
    import run_1b4_tcga_crossmodal_retrieval as retrieval
    import run_1b6_routing_diagnostics as w1b6
    import run_w2_1_cosine_route_sensitivity as route_code

    trainer = retrieval.imports()
    assets = w1b6.validate_inputs(retrieval, trainer)
    hest, hest_members = load_hest_manifest()
    if args.preflight_only:
        print(json.dumps({"status": "W2_1_EXTERNAL_PREFLIGHT_PASS", "cptac_cases": len(assets["cptac"]),
                          "cptac_slides": int(assets["cptac"]["n_slides"].sum()),
                          "hest_cancer_slides": len(hest), "hest_patients": int(hest["patient_id"].nunique()),
                          "hest_spots": int(hest["n_spots"].sum()), "pathways": assets["pathway_names"],
                          "fold_hash": EXPECTED_FOLD_SHA256, "labels_or_expression_read": False,
                          "annotation_members_opened": False}, indent=2), flush=True)
        return
    if OUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite W2-1 external inference output: {OUT_DIR}")
    if (os.environ.get("CUDA_EXPERIMENT_MODE") != "gated"
            or os.environ.get("CRC_EXPERIMENT_GPU_INDEX") != str(GPU_INDEX)
            or os.environ.get("CRC_EXPERIMENT_GPU_UUID") != GPU_UUID
            or os.environ.get("CUDA_VISIBLE_DEVICES") != str(GPU_INDEX)):
        raise RuntimeError("CUDA environment is not explicitly gated to the approved GPU4")
    gpu_before = gpu_snapshot()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing CPU fallback")

    OUT_DIR.mkdir(parents=True, exist_ok=False)
    started = now()
    start_clock = time.monotonic()
    checkpoint_hashes = {f"fold{fold}": paths["checkpoint_sha256"] for fold, paths in assets["checkpoints"].items()}
    hest_source_hashes = {str(row.case_id): sha256(Path(row.feature_h5)) for row in hest.itertuples(index=False)}
    protocol = {
        "status": "LOCKED_BEFORE_EXTERNAL_LABEL_FREE_INFERENCE", "locked_at_utc": started,
        "analysis": "Frozen R2P-MIL pathway-route sensitivity on CPTAC-COAD and HEST CRC spot features; no retraining",
        "route_variants": ["learned_dot", "cosine_tau_0.1", "cosine_tau_0.2"],
        "source_checkpoint_rule": "Use all five existing TCGA source-fold pretraining checkpoints; no HEST/CPTAC model fitting or model selection.",
        "cptac_rule": "Every CPTAC case is processed independently by each of the five frozen TCGA source-fold checkpoints.",
        "hest_rule": "Use all 12 HEST slides with metadata disease_state=Cancer and exact audited UNI2-h feature/annotation barcode coverage; one Healthy slide is excluded from the cancer-primary analysis and retained only for separate descriptive review.",
        "hest_grouping": "One slide per case; patient cluster is the prefix before the first underscore in the audited annotation sample ID.",
        "grid_size_level0": GRID_SIZE, "seed": SEED,
        "pathway_readout_and_patch_weight_formula": "Pathway route weights are computed with the existing frozen checkpoint; the cosine variants L2-normalize region keys and prototypes and divide by tau before softmax over regions.",
        "target_data_access": {"CPTAC_RNA": False, "TCGA_outcome_labels": False,
                               "HEST_spot_expression": False, "HEST_pathologist_label_values": False},
        "input_hashes": {"tcga_fold_manifest": sha256(w1b6.TCGA_FOLDS),
                         "cptac_feature_manifest": sha256(w1b6.CPTAC_FEATURE_MANIFEST),
                         "hest_audit_mapping": sha256(HEST_MAPPING),
                         "hest_feature_sha256": hest_source_hashes,
                         "r2p_fold_checkpoint_sha256": checkpoint_hashes},
        "outer_fold_sha256": EXPECTED_FOLD_SHA256,
        "n_cptac_cases": int(len(assets["cptac"])), "n_cptac_slides": int(assets["cptac"]["n_slides"].sum()),
        "n_hest_cancer_slides": int(len(hest)), "n_hest_patient_clusters": int(hest["patient_id"].nunique()),
        "n_hest_spots": int(hest["n_spots"].sum()), "hest_annotation_members": hest_members,
        "pathway_names": assets["pathway_names"], "gpu_index": GPU_INDEX,
        "gpu_uuid": GPU_UUID, "gpu_prelaunch_snapshot": gpu_before,
    }
    protocol_path = OUT_DIR / "protocol.json"
    write_json(protocol_path, protocol)
    status_path = OUT_DIR / "run_status.json"
    write_json(status_path, {"status": "RUNNING", "started_at_utc": started,
                             "completed_folds": [], "target_data_read": False,
                             "protocol_sha256": sha256(protocol_path)})
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats()

    cptac_store = trainer.PatientFeatures(assets["cptac"])
    cptac_store.region_cache = trainer.regional.RegionFeatureCache(
        assets["cptac"], "uni2h", 0, SEED, resample_each_epoch=False)
    hest_store = trainer.PatientFeatures(hest)
    hest_store.region_cache = trainer.regional.RegionFeatureCache(
        hest, "uni2h", 0, SEED, resample_each_epoch=False)
    cptac_rows = assets["cptac"].sort_values("case_id").to_dict("records")
    hest_rows = hest.sort_values("case_id").to_dict("records")
    route_rows, case_rows, spot_frames = [], [], []
    try:
        with torch.inference_mode():
            for fold in range(5):
                model, payload = load_model(retrieval, trainer, assets["checkpoints"][fold]["checkpoint"], device)
                fold_route_rows, fold_case_rows, fold_spot_frames = [], [], []
                cohorts = [("CPTAC-COAD", cptac_rows, cptac_store), ("HEST-CRC", hest_rows, hest_store)]
                for cohort, cohort_rows, store in cohorts:
                    for index, row in enumerate(cohort_rows, start=1):
                        case_id = str(row["case_id"])
                        x, region_id, n_regions, centers, region_slide, local, coords, _ = trainer.regional.prepare_case_region(
                            store.region_cache, case_id, GRID_SIZE, device, resample=False)
                        variants = route_code.pathway_routes(model, x, region_id, n_regions, centers,
                                                            region_slide, local, trainer.regional)
                        if index == 1 and cohort == "CPTAC-COAD":
                            reference = model(x, region_id, n_regions, centers, region_slide, local, want_heatmap=True)
                            base_weights, base_readout = variants["learned_dot"]
                            if not torch.allclose(base_readout, reference["pathway"], atol=2e-5, rtol=2e-5):
                                raise ValueError(f"Fold {fold}: learned-dot pathway readout differs from checkpoint forward")
                            if not torch.allclose(base_weights, reference["patch_pathway"], atol=2e-5, rtol=2e-5):
                                raise ValueError(f"Fold {fold}: learned-dot patch routing differs from checkpoint forward")
                            del reference
                        patch_ids = region_id.detach().cpu().numpy()
                        n_slides = int(row["n_slides"])
                        patient_id = str(row.get("patient_id", case_id))
                        for variant, (patch_weights, pathway_score) in variants.items():
                            case_metric, per_pathway, _ = w1b6.summarize_route(
                                patch_weights.detach().float().cpu().numpy(), patch_ids, n_regions,
                                assets["pathway_names"], pathway_score.detach().float().cpu().numpy(),
                                cohort, case_id, patient_id, fold, n_slides)
                            case_metric["route_variant"] = variant
                            fold_case_rows.append(case_metric)
                            for item in per_pathway:
                                item.update({"route_variant": variant})
                            fold_route_rows.extend(per_pathway)
                            if cohort == "HEST-CRC":
                                feature_path = Path(str(row["feature_h5"]))
                                with h5py.File(feature_path, "r") as feature:
                                    barcodes = [v.decode("utf-8") if isinstance(v, bytes) else str(v)
                                                for v in feature["barcode"][:]]
                                weights_np = patch_weights.detach().float().cpu().numpy()
                                if len(barcodes) != len(weights_np) or len(coords) != len(weights_np):
                                    raise ValueError(f"HEST spot route row mismatch for {case_id}/fold{fold}")
                                spot = pd.DataFrame(weights_np, columns=[f"attn_{name}" for name in assets["pathway_names"]])
                                spot.insert(0, "coord_y", coords[:, 1])
                                spot.insert(0, "coord_x", coords[:, 0])
                                spot.insert(0, "barcode", barcodes)
                                spot.insert(0, "route_variant", variant)
                                spot.insert(0, "fold", fold)
                                spot.insert(0, "patient_id", patient_id)
                                spot.insert(0, "sample_id", str(row["sample_id"]))
                                spot.insert(0, "case_id", case_id)
                                fold_spot_frames.append(spot)
                        retrieval.clear_region_case(store.region_cache, case_id)
                        store.cache.pop(case_id, None)
                        if cohort == "CPTAC-COAD":
                            store.region_cache._cache.clear()
                            store.region_cache._region_cache.clear()
                        if index % 20 == 0 or index == len(cohort_rows):
                            print(f"fold{fold} {cohort}: {index}/{len(cohort_rows)}", flush=True)
                        del x, region_id, centers, region_slide, local, coords, variants, patch_ids
                route_path = OUT_DIR / f"route_scores_fold{fold}.csv"
                case_path = OUT_DIR / f"route_case_metrics_fold{fold}.csv"
                write_csv(route_path, pd.DataFrame(fold_route_rows))
                write_csv(case_path, pd.DataFrame(fold_case_rows))
                spot_path = OUT_DIR / f"hest_spot_attention_fold{fold}.csv"
                write_csv(spot_path, pd.concat(fold_spot_frames, ignore_index=True))
                route_rows.extend(fold_route_rows)
                case_rows.extend(fold_case_rows)
                status_payload = {"status": "RUNNING", "started_at_utc": started,
                                  "completed_folds": list(range(fold + 1)), "target_data_read": False,
                                  "last_fold_output_sha256": {route_path.name: sha256(route_path),
                                                               case_path.name: sha256(case_path),
                                                               spot_path.name: sha256(spot_path)},
                                  "protocol_sha256": sha256(protocol_path)}
                write_json(status_path, status_payload)
                del model, payload
                torch.cuda.empty_cache()

        route_frame = pd.DataFrame(route_rows)
        case_frame = pd.DataFrame(case_rows)
        if len(route_frame) != (106 + 12) * 5 * 3 * 20:
            raise ValueError(f"Unexpected external pathway prediction coverage: {len(route_frame)}")
        if case_frame.duplicated(["cohort", "case_id", "fold", "route_variant"]).any():
            raise ValueError("Duplicate external case/fold/route summaries")
        if route_frame.duplicated(["cohort", "case_id", "fold", "pathway", "route_variant"]).any():
            raise ValueError("Duplicate external pathway prediction keys")
        if not (route_frame["cohort"].eq("CPTAC-COAD").sum() == 106 * 5 * 3 * 20
                and route_frame["cohort"].eq("HEST-CRC").sum() == 12 * 5 * 3 * 20):
            raise ValueError("CPTAC/HEST pathway row counts are not exact")
        write_csv(OUT_DIR / "predictions.csv", route_frame)
        write_csv(OUT_DIR / "metrics.csv", case_frame)
        for fold in range(5):
            spot_frames.append(pd.read_csv(OUT_DIR / f"hest_spot_attention_fold{fold}.csv"))
        spot_all = pd.concat(spot_frames, ignore_index=True)
        write_csv(OUT_DIR / "hest_spot_attention.csv", spot_all)
        outputs = {path.name: sha256(path) for path in sorted(OUT_DIR.iterdir())
                   if path.is_file() and path.name not in {"summary.json", "run_status.json"}}
        summary = {"status": "W2_1_EXTERNAL_ROUTE_INFERENCE_COMPLETE", "finished_at_utc": now(),
                   "runtime_seconds": time.monotonic() - start_clock,
                   "n_prediction_rows": int(len(route_frame)), "n_case_route_rows": int(len(case_frame)),
                   "n_hest_spot_attention_rows": int(len(spot_all)), "n_cptac_cases": 106,
                   "n_hest_cancer_slides": 12, "route_variants": 3,
                   "learned_dot_reproduced_by_model_forward": True,
                   "target_data_read": False,
                   "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                   "gpu_postrun": gpu_snapshot(check_compute_apps=False), "output_sha256": outputs}
        write_json(OUT_DIR / "summary.json", summary)
        write_json(status_path, {**summary, "protocol_sha256": sha256(protocol_path), "started_at_utc": started})
        print(json.dumps(summary, indent=2), flush=True)
    except Exception as exc:
        write_json(status_path, {"status": "FAILED", "error": f"{type(exc).__name__}: {exc}",
                                 "failed_at_utc": now(), "target_data_read": False,
                                 "protocol_sha256": sha256(protocol_path)})
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
