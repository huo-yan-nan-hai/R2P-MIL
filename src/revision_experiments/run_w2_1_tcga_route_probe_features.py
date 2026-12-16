#!/usr/bin/env python3
"""Extract all-case TCGA pathway-route features for outer-fold downstream probes."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path("/home/datasets/public_datasets/zyb_data/CRC")
PUBLIC = Path("/home/datasets/public_datasets")
REVISION = ROOT / "results/jbhi_major_revision_20261214"
SCRIPTS = REVISION / "scripts"
OUT_DIR = REVISION / "wave2_zero_shot/W2_1_tcga_route_probe_features_20261215"
GPU_INDEX = 4
GPU_UUID = "GPU-d7b6159f-317b-3293-0ae7-f0b131e28f9a"
GRID_SIZE = 3584.0
SEED = 20260715
EXPECTED_FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
ROUTES = ("learned_dot", "cosine_tau_0.1", "cosine_tau_0.2")


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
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
    result = {"index": int(fields[0]), "uuid": fields[1], "memory_used_mib": int(fields[2]),
              "utilization_percent": int(fields[3])}
    if result["index"] != GPU_INDEX or result["uuid"] != GPU_UUID:
        raise RuntimeError(f"GPU4 identity mismatch: {result}")
    if result["memory_used_mib"] >= 500 or result["utilization_percent"] != 0:
        raise RuntimeError(f"GPU4 is not idle enough: {result}")
    if check_compute_apps:
        apps = subprocess.run(["nvidia-smi", f"--id={GPU_INDEX}",
                               "--query-compute-apps=pid,process_name,used_memory",
                               "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True)
        if apps.stdout.strip():
            raise RuntimeError(f"GPU4 has active compute applications: {apps.stdout.strip()}")
    return result


def main() -> None:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "4")
    if (os.environ.get("CUDA_EXPERIMENT_MODE") != "gated"
            or os.environ.get("CRC_EXPERIMENT_GPU_INDEX") != str(GPU_INDEX)
            or os.environ.get("CRC_EXPERIMENT_GPU_UUID") != GPU_UUID
            or os.environ.get("CUDA_VISIBLE_DEVICES") != str(GPU_INDEX)):
        raise RuntimeError("CUDA environment is not explicitly gated to approved GPU4")
    if OUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite route-probe feature output: {OUT_DIR}")

    sys.path.insert(0, str(SCRIPTS))
    import run_1b4_tcga_crossmodal_retrieval as retrieval
    import run_1b6_routing_diagnostics as w1b6
    import run_w2_1_cosine_route_sensitivity as route_code

    trainer = retrieval.imports()
    assets = w1b6.validate_inputs(retrieval, trainer)
    if sha256(w1b6.TCGA_FOLDS) != EXPECTED_FOLD_SHA256 or len(assets["tcga"]) != 344:
        raise ValueError("TCGA feature cases or locked outer-fold manifest changed")
    gpu_before = gpu_snapshot()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing CPU fallback")

    OUT_DIR.mkdir(parents=True, exist_ok=False)
    started = now()
    protocol = {
        "status": "LOCKED_BEFORE_LABEL_FREE_INFERENCE", "locked_at_utc": started,
        "analysis": "Extract all 344 TCGA cases with each of five frozen source-fold checkpoints for a nested downstream probe of pathway readouts.",
        "outer_fold_sha256": EXPECTED_FOLD_SHA256,
        "outer_fold_role": "Each pathway feature is later evaluated only in the matching outer test fold; a single model_fold checkpoint is used consistently for that fold's train and test patients.",
        "model_fold_role": "Frozen fold-specific pretraining checkpoint; no parameter updates during route feature extraction.",
        "route_variants": list(ROUTES), "grid_size_level0": GRID_SIZE, "seed": SEED,
        "target_access": {"clinical_labels": False, "TCGA_RNA": False, "CPTAC_RNA": False, "HEST_expression": False},
        "downstream_probe_boundary": "The fitted route-feature probe uses only the 20 pathway readouts. The standard slide/bag embedding is computed independently of pathway routing and is not changed by these post-hoc route variants.",
        "n_cases": 344, "n_model_folds": 5, "pathway_names": assets["pathway_names"],
        "gpu_index": GPU_INDEX, "gpu_uuid": GPU_UUID, "gpu_prelaunch_snapshot": gpu_before,
        "input_sha256": {"tcga_fold_manifest": sha256(w1b6.TCGA_FOLDS),
                         "tcga_feature_manifest": sha256(w1b6.TCGA_FEATURE_MANIFEST),
                         **{f"fold{fold}_checkpoint": value["checkpoint_sha256"]
                            for fold, value in assets["checkpoints"].items()}},
    }
    protocol_path = OUT_DIR / "protocol.json"
    write_json(protocol_path, protocol)
    status_path = OUT_DIR / "run_status.json"
    write_json(status_path, {"status": "RUNNING", "started_at_utc": started,
                             "target_data_read": False, "completed_model_folds": [],
                             "protocol_sha256": sha256(protocol_path)})
    started_clock = time.monotonic()
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats()
    feature_store = trainer.PatientFeatures(assets["combined_manifest"])
    feature_store.region_cache = trainer.regional.RegionFeatureCache(
        assets["combined_manifest"], "uni2h", 0, SEED, resample_each_epoch=False)
    patients = assets["tcga"].sort_values("case_id").to_dict("records")
    fold_lookup = assets["folds"].set_index("case_id")["fold"].astype(int).to_dict()
    input_rows = []
    try:
        with torch.inference_mode():
            for model_fold in range(5):
                checkpoint = assets["checkpoints"][model_fold]["checkpoint"]
                model, _payload = retrieval.build_r2p(trainer, torch.load(checkpoint, map_location="cpu", weights_only=False), "full", device)
                model.eval()
                rows = []
                for index, record in enumerate(patients, start=1):
                    case_id = str(record["case_id"])
                    x, region_id, n_regions, centers, region_slide, local, _coords, _ = trainer.regional.prepare_case_region(
                        feature_store.region_cache, case_id, GRID_SIZE, device, resample=False)
                    variants = route_code.pathway_routes(model, x, region_id, n_regions, centers,
                                                        region_slide, local, trainer.regional)
                    if set(variants) != set(ROUTES):
                        raise ValueError(f"Route set mismatch for model fold {model_fold}")
                    if index == 1:
                        reference = model(x, region_id, n_regions, centers, region_slide, local)
                        if not torch.allclose(variants["learned_dot"][1], reference["pathway"], atol=2e-5, rtol=2e-5):
                            raise ValueError(f"Fold {model_fold} learned-dot readout differs from checkpoint forward")
                        del reference
                    for route, (_patch_weights, pathway_score) in variants.items():
                        values = pathway_score.detach().float().cpu().numpy()
                        if values.shape != (len(assets["pathway_names"]),) or not np.isfinite(values).all():
                            raise ValueError(f"Malformed pathway features for {case_id}/fold{model_fold}/{route}")
                        for pathway, score in zip(assets["pathway_names"], values):
                            rows.append({"case_id": case_id, "patient_id": case_id,
                                         "assigned_outer_fold": fold_lookup[case_id],
                                         "model_fold": model_fold, "route_variant": route,
                                         "pathway": pathway, "pathway_readout": float(score),
                                         "n_regions": int(n_regions)})
                    feature_store.cache.pop(case_id, None)
                    del x, region_id, centers, region_slide, local, variants
                    if index % 50 == 0:
                        print(f"model fold {model_fold}: {index}/344 patients", flush=True)
                frame = pd.DataFrame(rows)
                if len(frame) != 344 * 3 * 20 or frame.duplicated(["case_id", "route_variant", "pathway"]).any():
                    raise ValueError(f"Incomplete/duplicate route features in model fold {model_fold}")
                path = OUT_DIR / f"pathway_readouts_model_fold{model_fold}.csv"
                write_csv(path, frame)
                input_rows.append(len(frame))
                completed = [*range(model_fold + 1)]
                write_json(status_path, {"status": "RUNNING", "started_at_utc": started,
                                         "target_data_read": False, "completed_model_folds": completed,
                                         "protocol_sha256": sha256(protocol_path)})
                print(f"completed model fold {model_fold}; rows={len(frame)}", flush=True)
                del model, _payload
                torch.cuda.empty_cache()

        output_hashes = {path.name: sha256(path) for path in sorted(OUT_DIR.iterdir())
                         if path.is_file() and path.name not in {"summary.json", "run_status.json"}}
        summary = {"status": "W2_1_TCGAROUTE_FEATURES_COMPLETE", "completed_at_utc": now(),
                   "runtime_seconds": time.monotonic() - started_clock,
                   "n_cases": 344, "n_model_folds": 5, "n_route_features": int(sum(input_rows)),
                   "n_feature_rows_expected": 5 * 344 * 3 * 20,
                   "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                   "gpu_postrun": gpu_snapshot(check_compute_apps=False),
                   "target_data_read": False, "output_sha256": output_hashes}
        if summary["n_route_features"] != summary["n_feature_rows_expected"]:
            raise ValueError("Five-fold all-case route-feature coverage is incomplete")
        write_json(OUT_DIR / "summary.json", summary)
        write_json(status_path, {**summary, "protocol_sha256": sha256(protocol_path),
                                 "started_at_utc": started})
        print(json.dumps(summary, indent=2), flush=True)
    except Exception as exc:
        write_json(status_path, {"status": "FAILED", "failed_at_utc": now(),
                                 "error": f"{type(exc).__name__}: {exc}",
                                 "completed_model_folds": json.loads(status_path.read_text()).get("completed_model_folds", []),
                                 "target_data_read": False,
                                 "protocol_sha256": sha256(protocol_path)})
        raise


if __name__ == "__main__":
    main()
