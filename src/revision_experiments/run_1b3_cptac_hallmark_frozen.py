#!/usr/bin/env python3
"""Label-free CPTAC Hallmark inference from the locked five-fold checkpoints."""
from __future__ import annotations

import pathlib as _pathlib, sys as _sys
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[2]
for _p in (_REPO_ROOT, _REPO_ROOT / 'src' / 'core', _REPO_ROOT / 'src' / 'revision_experiments'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import torch


ROOT = Path(os.environ.get("DATA_ROOT", ".")) / "CRC"
PROJECT = ROOT / "projects/02_tcga_multimodal_mol_guided"
RESULTS = ROOT / "results/jbhi_resubmission"
TASK_MANIFEST = ROOT / "data/cptac_coad_downstream_20260801/cptac_coad_wsi_task_manifest.csv"
FEATURE_DIR = ROOT / "wsi_features/CPTAC_COAD_UNI2H_20x224"
FOLD_FILE = ROOT / "data/tcga_crc_multimodal_step2_20260717_hallmark20_hvg_exclude_bad25/paired_5fold.csv"
FOLD_LOCAL = RESULTS / "fold_local_rna"
EXPECTED_FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
EXPECTED_ENCODER_SHA256 = "6e077eda234bebc595868d918d3458d9dd32a050199b0ff04443b2f46a0a3b1e"
REGION_GRID_LEVEL0 = 3584.0
OUT_DIR = ROOT / "results/jbhi_major_revision_20261214/wave1_zero_shot/1B_3_cptac_hallmark_frozen"
GPU_INDEX = 4
GPU_UUID = "GPU-d7b6159f-317b-3293-0ae7-f0b131e28f9a"
METHODS = {
    "R2P-MIL": ("r2p_foldlocal", "full", False),
    "w/o Global": ("ablations/no_global", "no_global", False),
    "w/o Region": ("ablations/no_region", "full", True),
    "Shuffled RNA": ("ablations/shuffled_rna", "full", False),
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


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


def imports():
    sys.path[:0] = [str(PROJECT / "scripts"), str(PROJECT / "scripts/jbhi_resubmission"), str(PROJECT), str(ROOT)]
    import train_foldlocal_jbhi_models as trainer
    import run_no_region_final_protocol as flat
    return trainer, flat


def build_feature_manifest() -> tuple[pd.DataFrame, dict[str, str], dict[str, dict]]:
    if sha256(FOLD_FILE) != EXPECTED_FOLD_SHA256:
        raise ValueError("Locked outer-fold file hash changed")
    columns = ["case_id", "patient_id", "slide_id", "uni2h_feature_h5"]
    source = pd.read_csv(TASK_MANIFEST, usecols=columns, dtype={"case_id": str, "patient_id": str, "slide_id": str, "uni2h_feature_h5": str})
    if source.isna().any().any() or source["slide_id"].duplicated().any():
        raise ValueError("CPTAC feature manifest has missing values or duplicate slide identifiers")
    rows, feature_hashes, contracts = [], {}, {}
    for case_id, group in source.groupby("case_id", sort=True):
        if group["patient_id"].nunique() != 1:
            raise ValueError(f"Multiple patient IDs for case {case_id}")
        paths = sorted(set(group["uni2h_feature_h5"].astype(str)))
        if len(paths) != len(group):
            raise ValueError(f"Duplicate feature path under case {case_id}")
        patch_count = 0
        for raw_path in paths:
            path = Path(raw_path)
            if not path.is_file() or path.parent.resolve() != FEATURE_DIR.resolve():
                raise FileNotFoundError(f"Missing/out-of-root UNI2-h feature file: {path}")
            with h5py.File(path, "r") as handle:
                if "features" not in handle or "coords" not in handle:
                    raise ValueError(f"Missing required features/coords keys: {path}")
                shape = tuple(handle["features"].shape)
                coord_shape = tuple(handle["coords"].shape)
                feature_dtype = str(handle["features"].dtype)
                if len(shape) != 2 or shape[1] != 1536 or coord_shape != (shape[0], 2) or shape[0] < 1:
                    raise ValueError(f"Invalid UNI2-h feature contract in {path}: {shape}, {coord_shape}")
                patch_count += shape[0]
            feature_hashes[str(path)] = sha256(path)
            contracts[str(path)] = {"n_patches": shape[0], "feature_dim": shape[1], "coords_shape": list(coord_shape),
                                    "feature_dtype": feature_dtype}
        rows.append({"case_id": str(case_id), "patient_id": str(group["patient_id"].iloc[0]),
                     "uni2h_feature_h5s": ";".join(paths), "n_slides": len(paths), "n_patches": patch_count})
    manifest = pd.DataFrame(rows)
    if len(source) != 223 or len(manifest) != 106 or manifest["patient_id"].duplicated().any():
        raise ValueError(f"Unexpected feature coverage: slides={len(source)}, cases={len(manifest)}")
    if set(manifest["case_id"]) != set(source["case_id"].unique()):
        raise ValueError("Patient-level feature manifest construction lost cases")
    return manifest, feature_hashes, contracts


def validate_source_models(trainer, flat, device: torch.device | None = None) -> tuple[dict, dict]:
    model_hashes, scaler_hashes, model_configs = {}, {}, {}
    expected_pathways = None
    for method, (folder, variant, no_region) in METHODS.items():
        method_dir = RESULTS / folder
        for fold in range(5):
            protocol_path = method_dir / f"protocol_fold{fold}.json"
            checkpoint_path = method_dir / "pretraining" / f"fold{fold}.pt"
            completion_path = method_dir / "pretraining" / f"fold{fold}_completion.json"
            protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
            completion = json.loads(completion_path.read_text(encoding="utf-8"))
            checkpoint_hash = sha256(checkpoint_path)
            if completion.get("status") != "completed" or checkpoint_hash != completion.get("sha256"):
                raise ValueError(f"Pretraining checkpoint completion/hash mismatch: {method}/fold{fold}")
            pathway_readout = protocol.get("pathway_readout_trained", protocol.get("r2p_variant") == "full")
            if protocol.get("outer_fold_sha256") != EXPECTED_FOLD_SHA256 or pathway_readout is not True:
                raise ValueError(f"Fold/protocol/pathway-readout contract failed: {method}/fold{fold}")
            if protocol.get("r2p_configuration", {}).get("grid_size") != REGION_GRID_LEVEL0:
                raise ValueError(f"Unexpected region grid: {method}/fold{fold}")
            expected_method = {"R2P-MIL": "r2p", "w/o Global": "no_global", "w/o Region": "no_region", "Shuffled RNA": "shuffled_rna"}[method]
            if protocol.get("method") != expected_method:
                raise ValueError(f"Unexpected method tag: {method}/fold{fold}")
            scaler_path = FOLD_LOCAL / f"fold{fold}" / "scalers.npz"
            scaler_manifest_path = FOLD_LOCAL / f"fold{fold}" / "manifest.json"
            scaler_hashes[str(scaler_path)] = sha256(scaler_path)
            scaler_manifest = json.loads(scaler_manifest_path.read_text(encoding="utf-8"))
            if int(scaler_manifest.get("fold", -1)) != fold or scaler_manifest.get("outer_fold_sha256") != EXPECTED_FOLD_SHA256:
                raise ValueError(f"Source normalization metadata mismatch in fold {fold}")
            names = list(scaler_manifest.get("pathway_names", []))
            if len(names) != 20 or (expected_pathways is not None and names != expected_pathways):
                raise ValueError("The source folds do not share the same 20-pathway order")
            expected_pathways = names
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            if int(payload.get("fold", -1)) != fold or payload.get("protocol_id") != protocol.get("protocol_id"):
                raise ValueError(f"Checkpoint/protocol linkage mismatch: {method}/fold{fold}")
            args = SimpleNamespace(seed=20260715, r2p_variant=variant)
            original_build, original_prepare = trainer.regional.build, trainer.regional.prepare_case_region
            model = None
            try:
                if no_region:
                    trainer.regional.build = flat.build_no_region
                    trainer.regional.prepare_case_region = flat.prepare_case_flat
                model = trainer.R2PTaskModel(args, payload, device or torch.device("cpu"))
                model.eval()
                if device is not None:
                    model.to(device)
                model_hashes[f"{method}/fold{fold}"] = {
                    "checkpoint": str(checkpoint_path), "checkpoint_sha256": checkpoint_hash,
                    "protocol": str(protocol_path), "protocol_sha256": sha256(protocol_path),
                    "completion_sha256": sha256(completion_path), "protocol_id": protocol["protocol_id"],
                }
                model_configs[f"{method}/fold{fold}"] = protocol.get("r2p_configuration", {})
            finally:
                trainer.regional.build, trainer.regional.prepare_case_region = original_build, original_prepare
                del payload
                if model is not None:
                    del model
                if device is not None and torch.cuda.is_available():
                    torch.cuda.empty_cache()
    return {"model_hashes": model_hashes, "pathway_names": expected_pathways, "model_configs": model_configs}, scaler_hashes


def verify_free_gpu(index: int, expected_uuid: str) -> dict:
    result = subprocess.run(["nvidia-smi", f"--id={index}", "--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
                           check=True, capture_output=True, text=True)
    fields = [part.strip() for part in result.stdout.strip().split(",")]
    if len(fields) != 4:
        raise RuntimeError(f"Could not parse GPU snapshot: {result.stdout!r}")
    observed = {"index": int(fields[0]), "uuid": fields[1], "memory_used_mib": int(fields[2]), "utilization_percent": int(fields[3])}
    if observed != {"index": index, "uuid": expected_uuid, "memory_used_mib": observed["memory_used_mib"], "utilization_percent": observed["utilization_percent"]}:
        raise RuntimeError(f"GPU identity mismatch: {observed}")
    if observed["memory_used_mib"] >= 500 or observed["utilization_percent"] != 0:
        raise RuntimeError(f"Refusing to use a non-idle GPU: {observed}")
    processes = subprocess.run(["nvidia-smi", f"--id={index}", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
                               check=True, capture_output=True, text=True)
    if processes.stdout.strip():
        raise RuntimeError(f"Refusing to share GPU with compute process: {processes.stdout.strip()}")
    return observed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", action="store_true", help="CPU-only validation; do not write outputs")
    args_cli = parser.parse_args()
    trainer, flat = imports()
    if OUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite: {OUT_DIR}")
    manifest, feature_hashes, feature_contracts = build_feature_manifest()
    model_metadata, scaler_hashes = validate_source_models(trainer, flat)
    preflight = {
        "status": "CPTAC_HALLMARK_LABEL_FREE_PREFLIGHT_PASS", "cases": len(manifest),
        "slides": int(manifest["n_slides"].sum()), "feature_files": len(feature_hashes),
        "methods": list(METHODS), "folds": 5, "pathways": len(model_metadata["pathway_names"]),
        "fold_sha256": EXPECTED_FOLD_SHA256, "labels_read": False,
    }
    if args_cli.preflight_only:
        print(json.dumps(preflight, indent=2), flush=True)
        return
    if os.environ.get("CUDA_EXPERIMENT_MODE") != "gated":
        raise RuntimeError("Set CUDA_EXPERIMENT_MODE=gated only after the read-only GPU/disk preflight")
    if (os.environ.get("CRC_EXPERIMENT_GPU_INDEX") != str(GPU_INDEX)
            or os.environ.get("CRC_EXPERIMENT_GPU_UUID") != GPU_UUID
            or os.environ.get("CUDA_VISIBLE_DEVICES") != str(GPU_INDEX)):
        raise RuntimeError("Physical GPU index/UUID/CUDA_VISIBLE_DEVICES do not match the external gate")
    gpu_snapshot = verify_free_gpu(GPU_INDEX, GPU_UUID)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing CPU fallback")
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    OUT_DIR.mkdir(parents=True, exist_ok=False)
    manifest.to_csv(OUT_DIR / "feature_manifest.csv", index=False)
    protocol = {
        "status": "LOCKED_BEFORE_FROZEN_INFERENCE", "locked_at_utc": now(),
        "analysis": "CPTAC external 20-Hallmark predictions from frozen source-fold pathway readouts",
        "methods": list(METHODS), "outer_fold_sha256": EXPECTED_FOLD_SHA256,
        "encoder": "public frozen UNI2-h", "encoder_checkpoint_sha256": EXPECTED_ENCODER_SHA256,
        "n_cases": len(manifest), "n_slides": int(manifest["n_slides"].sum()),
        "n_folds": 5, "n_pathways": 20, "pathway_names": model_metadata["pathway_names"],
        "test_time_input": "UNI2-h H&E features and coordinates only; CPTAC RNA and outcome labels are not read during inference",
        "target_rna_read": False, "outcome_labels_read": False, "target_fitting": False,
        "fine_tuning": False, "calibration": False, "threshold_selection": False,
        "grid_size_level0_px": REGION_GRID_LEVEL0,
        "feature_hashes": feature_hashes, "feature_contracts": feature_contracts,
        "scaler_hashes_source_only": scaler_hashes, "model_assets_source_only": model_metadata["model_hashes"],
        "model_configs": model_metadata["model_configs"],
        "feature_manifest_sha256": sha256(OUT_DIR / "feature_manifest.csv"),
        "gpu_prelaunch_snapshot": gpu_snapshot, "gpu_index": GPU_INDEX, "gpu_uuid": GPU_UUID,
        "claim_boundary": "Frozen pathway readout transfer only; CPTAC RNA is reserved for the separate evaluation stage. No claim of spatial pathway localization is made.",
    }
    write_json(OUT_DIR / "protocol.json", protocol)
    started_utc = now()
    start = time.monotonic()
    write_json(OUT_DIR / "run_status.json", {"status": "RUNNING_FROZEN_INFERENCE_NO_RNA_NO_LABELS",
                                               "started_utc": started_utc, "labels_read": False, "rna_read": False,
                                               "n_cases": len(manifest), "methods": list(METHODS), "gpu_uuid": GPU_UUID})
    try:
        models = {}
        for method, (folder, variant, no_region) in METHODS.items():
            for fold in range(5):
                checkpoint_path = RESULTS / folder / "pretraining" / f"fold{fold}.pt"
                payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
                original_build, original_prepare = trainer.regional.build, trainer.regional.prepare_case_region
                try:
                    if no_region:
                        trainer.regional.build = flat.build_no_region
                        trainer.regional.prepare_case_region = flat.prepare_case_flat
                    model = trainer.R2PTaskModel(SimpleNamespace(seed=20260715, r2p_variant=variant), payload, device).to(device)
                    model.eval().requires_grad_(False)
                    models[(method, fold)] = model
                finally:
                    trainer.regional.build, trainer.regional.prepare_case_region = original_build, original_prepare
                    del payload
        cache = trainer.regional.RegionFeatureCache(manifest, "uni2h", 0, 20261014, resample_each_epoch=False)
        rows = []
        for case_index, row in manifest.iterrows():
            case_id = str(row["case_id"])
            region_input = trainer.regional.prepare_case_region(cache, case_id, REGION_GRID_LEVEL0, device, resample=False)
            flat_input = flat.prepare_case_flat(cache, case_id, REGION_GRID_LEVEL0, device, resample=False)
            x_r, ids, n_regions, centers, region_slide, local_r, coords, _ = region_input
            x_f, ids_f, n_regions_f, centers_f, region_slide_f, local_f, _, _ = flat_input
            if x_r.ndim != 2 or x_r.shape[1] != 1536 or not torch.isfinite(x_r).all():
                raise ValueError(f"Invalid feature bag for {case_id}: {tuple(x_r.shape)}")
            if x_f.shape != x_r.shape:
                raise ValueError(f"Flat/region feature bags differ for {case_id}")
            with torch.inference_mode():
                for (method, fold), model in models.items():
                    if method == "w/o Region":
                        output = model.trunk(x_f, ids_f, n_regions_f, centers_f, region_slide_f, local_f, want_heatmap=False)
                    else:
                        output = model.trunk(x_r, ids, n_regions, centers, region_slide, local_r, want_heatmap=False)
                    pathway = output["pathway"].float().cpu().numpy()
                    if pathway.shape != (20,) or not np.isfinite(pathway).all():
                        raise ValueError(f"Invalid pathway output: {method}/fold{fold}/{case_id}: {pathway.shape}")
                    for pathway_name, score in zip(model_metadata["pathway_names"], pathway):
                        rows.append({"case_id": case_id, "patient_id": row["patient_id"], "fold": fold,
                                     "method": method, "pathway": pathway_name, "prediction": float(score),
                                     "n_slides": int(row["n_slides"]), "n_patches": int(row["n_patches"]),
                                     "n_regions": int(n_regions if method != "w/o Region" else 1)})
            cache._cache.pop(case_id, None)
            del region_input, flat_input, x_r, x_f, ids, ids_f, centers, centers_f, region_slide, region_slide_f, local_r, local_f, coords
            torch.cuda.empty_cache()
            if (case_index + 1) % 20 == 0:
                print(json.dumps({"cases_completed": case_index + 1, "total": len(manifest)}), flush=True)
        predictions_by_fold = pd.DataFrame(rows)
        expected_rows = len(manifest) * len(METHODS) * 5 * 20
        if len(predictions_by_fold) != expected_rows or predictions_by_fold.duplicated(["case_id", "fold", "method", "pathway"]).any():
            raise ValueError(f"Invalid fold pathway table: got {len(predictions_by_fold)}, expected {expected_rows}")
        predictions = predictions_by_fold.groupby(["case_id", "patient_id", "method", "pathway"], as_index=False).agg(
            prediction=("prediction", "mean"), n_slides=("n_slides", "first"), n_patches=("n_patches", "first"))
        if len(predictions) != len(manifest) * len(METHODS) * 20:
            raise ValueError("Patient-level pathway prediction rows are incomplete")
        predictions_by_fold.to_csv(OUT_DIR / "fold_predictions.csv", index=False, float_format="%.12g")
        predictions.to_csv(OUT_DIR / "predictions.csv", index=False, float_format="%.12g")
        pd.DataFrame([{"scope": "CPTAC Hallmark evaluation", "status": "not_computed",
                       "reason": "RNA targets are reserved for the separate post-inference evaluation stage."}]).to_csv(OUT_DIR / "metrics.csv", index=False)
        elapsed = time.monotonic() - start
        summary = {
            "status": "CPTAC_HALLMARK_FROZEN_INFERENCE_COMPLETE_NO_RNA_NO_LABELS",
            "finished_utc": now(), "n_cases": len(manifest), "n_slides": int(manifest["n_slides"].sum()),
            "n_fold_prediction_rows": len(predictions_by_fold), "n_patient_method_pathway_predictions": len(predictions),
            "methods": list(METHODS), "n_pathways": 20, "n_folds": 5,
            "rna_read": False, "labels_read": False, "target_fitting": False,
            "elapsed_seconds": elapsed, "gpu_peak_memory_bytes": int(torch.cuda.max_memory_allocated(0)),
            "gpu_uuid": GPU_UUID,
            "output_sha256": {name: sha256(OUT_DIR / name) for name in ["fold_predictions.csv", "predictions.csv", "protocol.json", "feature_manifest.csv"]},
            "claim_boundary": protocol["claim_boundary"],
        }
        write_json(OUT_DIR / "summary.json", summary)
        write_json(OUT_DIR / "run_status.json", {"status": summary["status"], "started_utc": started_utc,
                                                  "finished_utc": summary["finished_utc"], "rna_read": False,
                                                  "labels_read": False, "n_cases": len(manifest),
                                                  "n_fold_rows": len(predictions_by_fold), "n_patient_rows": len(predictions),
                                                  "elapsed_seconds": elapsed, "gpu_peak_memory_bytes": summary["gpu_peak_memory_bytes"],
                                                  "gpu_uuid": GPU_UUID})
        print(json.dumps({"status": summary["status"], "n_cases": len(manifest), "slides": summary["n_slides"],
                          "fold_rows": len(predictions_by_fold), "patient_rows": len(predictions),
                          "elapsed_seconds": elapsed, "gpu_peak_memory_bytes": summary["gpu_peak_memory_bytes"]}, indent=2), flush=True)
    except Exception:
        write_json(OUT_DIR / "run_status.json", {"status": "FAILED_FROZEN_INFERENCE_NO_RNA_NO_LABELS",
                                                  "failed_utc": now(), "rna_read": False, "labels_read": False,
                                                  "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
