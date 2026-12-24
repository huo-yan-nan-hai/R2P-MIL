#!/usr/bin/env python3
"""Forward only the inner-validation cases through the five locked R2P MSI models."""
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
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch


ROOT = Path(os.environ.get("DATA_ROOT", ".")) / "CRC"
STEP2 = ROOT / "data/tcga_crc_multimodal_step2_20260717_hallmark20_hvg_exclude_bad25"
RESULTS = ROOT / "results/jbhi_resubmission/r2p_foldlocal"
PROJECT_SCRIPTS = ROOT / "projects/02_tcga_multimodal_mol_guided/scripts/jbhi_resubmission"
REVISION_ROOT = ROOT / "results/jbhi_major_revision_20261214"
OUT_DIR = REVISION_ROOT / "wave1_local_stats/1A_4_inner_validation_logits_retry_20261215"
FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
GPU_INDEX = 4
GPU_UUID = "GPU-d7b6159f-317b-3293-0ae7-f0b131e28f9a"
SEED = 20260715


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, index=False, float_format="%.12g")
    temp.replace(path)


def gpu_snapshot() -> dict:
    import subprocess
    query = subprocess.run(["nvidia-smi", f"--id={GPU_INDEX}",
                            "--query-gpu=index,uuid,memory.used,utilization.gpu",
                            "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True)
    fields = [x.strip() for x in query.stdout.strip().split(",")]
    observed = {"index": int(fields[0]), "uuid": fields[1], "memory_used_mib": int(fields[2]),
                "utilization_percent": int(fields[3])}
    if observed["index"] != GPU_INDEX or observed["uuid"] != GPU_UUID:
        raise RuntimeError(f"GPU4 identity mismatch: {observed}")
    if observed["memory_used_mib"] >= 500 or observed["utilization_percent"] != 0:
        raise RuntimeError(f"GPU4 is not idle enough: {observed}")
    apps = subprocess.run(["nvidia-smi", f"--id={GPU_INDEX}",
                           "--query-compute-apps=pid,process_name,used_memory",
                           "--format=csv,noheader,nounits"], check=True, capture_output=True, text=True)
    if apps.stdout.strip():
        raise RuntimeError(f"GPU4 has active compute processes: {apps.stdout.strip()}")
    return observed


def main() -> None:
    if (os.environ.get("CUDA_EXPERIMENT_MODE") != "gated"
            or os.environ.get("CRC_EXPERIMENT_GPU_INDEX") != str(GPU_INDEX)
            or os.environ.get("CRC_EXPERIMENT_GPU_UUID") != GPU_UUID
            or os.environ.get("CUDA_VISIBLE_DEVICES") != str(GPU_INDEX)):
        raise RuntimeError("GPU environment is not explicitly gated to approved GPU4")
    if OUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite validation-forward output: {OUT_DIR}")
    fold_file = STEP2 / "paired_5fold.csv"
    feature_file = STEP2 / "paired_wsi_rna_case_manifest.csv"
    if sha256(fold_file) != FOLD_SHA256:
        raise ValueError("Locked TCGA fold manifest hash changed")
    folds = pd.read_csv(fold_file, dtype={"case_id": str})
    folds["case_id"] = folds["case_id"].astype(str).str.strip()
    folds["fold"] = pd.to_numeric(folds["fold"], errors="raise").astype(int)
    if len(folds) != 344 or folds["case_id"].duplicated().any():
        raise ValueError("Expected 344 unique locked TCGA cases")
    feature_manifest = pd.read_csv(feature_file, dtype={"case_id": str})
    feature_manifest["case_id"] = feature_manifest["case_id"].astype(str).str.strip()
    if len(feature_manifest) != 344 or feature_manifest["case_id"].duplicated().any() or set(feature_manifest["case_id"]) != set(folds["case_id"]):
        raise ValueError("Feature manifest differs from the locked TCGA patient set")

    fold_specs = {}
    for fold in range(5):
        checkpoint = RESULTS / "fold_checkpoints" / f"msi_mantis_fold{fold}.pt"
        pretrain = RESULTS / "pretraining" / f"fold{fold}.pt"
        protocol = RESULTS / f"protocol_fold{fold}.json"
        completion = RESULTS / "fold_outputs" / f"msi_mantis_fold{fold}_completion.json"
        for path in (checkpoint, pretrain, protocol, completion):
            if not path.is_file():
                raise FileNotFoundError(path)
        protocol_data = json.loads(protocol.read_text(encoding="utf-8"))
        completion_data = json.loads(completion.read_text(encoding="utf-8"))
        checkpoint_hash, pretrain_hash = sha256(checkpoint), sha256(pretrain)
        if completion_data.get("sha256") != checkpoint_hash:
            raise ValueError(f"Official MSI fold{fold} checkpoint hash differs from completion record")
        fold_specs[fold] = {"checkpoint": checkpoint, "pretrain": pretrain, "protocol": protocol,
                            "completion": completion, "checkpoint_sha256": checkpoint_hash,
                            "pretrain_sha256": pretrain_hash, "protocol_data": protocol_data}

    gpu_before = gpu_snapshot()
    script_hash = sha256(Path(__file__))
    source_hashes = {"fold_manifest": sha256(fold_file), "feature_manifest": sha256(feature_file),
                     "training_adapter": sha256(PROJECT_SCRIPTS / "train_foldlocal_jbhi_models.py")}
    for fold, spec in fold_specs.items():
        source_hashes[f"msi_checkpoint_fold{fold}"] = spec["checkpoint_sha256"]
        source_hashes[f"pretrain_checkpoint_fold{fold}"] = spec["pretrain_sha256"]
        source_hashes[f"protocol_fold{fold}"] = sha256(spec["protocol"])
        source_hashes[f"completion_fold{fold}"] = sha256(spec["completion"])
    protocol = {"status": "LOCKED_BEFORE_INNER_VALIDATION_FORWARD",
                "locked_at_utc": now(), "analysis": "Inner-validation R2P-MIL MSI probabilities for fold-internal calibration",
                "checkpoint_source": str(RESULTS / "fold_checkpoints"),
                "fold_rule": "For each source fold, forward only the checkpoint's stored inner-validation case IDs. Outer held-out fold cases are excluded.",
                "output": "Raw R2P downstream MSI logits and sigmoid probabilities; no calibration is fit in this forward pass.",
                "labels_read": False, "outer_test_predictions_or_labels_read": False,
                "rna_or_molecular_features_read": False, "gpu_index": GPU_INDEX, "gpu_uuid": GPU_UUID,
                "gpu_prelaunch_snapshot": gpu_before, "input_sha256": source_hashes,
                "inference_script_sha256": script_hash, "manuscript_tex_modified": False}
    OUT_DIR.mkdir(parents=True, exist_ok=False)
    protocol_path = OUT_DIR / "protocol.json"
    write_json(protocol_path, protocol)
    status_path = OUT_DIR / "run_status.json"
    started = now()
    write_json(status_path, {"status": "RUNNING", "started_at_utc": started,
                             "labels_read": False, "outer_test_predictions_or_labels_read": False,
                             "completed_folds": [], "protocol_sha256": sha256(protocol_path)})

    try:
        sys.path.insert(0, str(PROJECT_SCRIPTS))
        import train_foldlocal_jbhi_models as training
        torch.set_num_threads(2)
        torch.cuda.set_device(0)
        device = torch.device("cuda:0")
        features = training.PatientFeatures(feature_manifest)
        features.region_cache = training.regional.RegionFeatureCache(
            feature_manifest, "uni2h", 0, SEED, resample_each_epoch=False
        )
        fold_map = folds.set_index("case_id")["fold"].to_dict()
        all_rows = []
        for fold in range(5):
            spec = fold_specs[fold]
            task_payload = torch.load(spec["checkpoint"], map_location="cpu", weights_only=False)
            pretrain_payload = torch.load(spec["pretrain"], map_location="cpu", weights_only=False)
            if int(task_payload.get("fold", -1)) != fold or task_payload.get("task") != "msi_mantis" or task_payload.get("method") != "r2p":
                raise ValueError(f"Unexpected downstream checkpoint metadata for fold {fold}")
            if task_payload.get("protocol_id") != spec["protocol_data"].get("protocol_id"):
                raise ValueError(f"Checkpoint/protocol ID mismatch for fold {fold}")
            if task_payload.get("pretrain_sha256") != spec["pretrain_sha256"]:
                raise ValueError(f"Downstream checkpoint is not bound to the frozen pretraining fold {fold}")
            val_cases = list(map(str, task_payload.get("validation_cases", [])))
            train_cases = set(map(str, task_payload.get("train_cases", [])))
            if not val_cases or len(set(val_cases)) != len(val_cases) or train_cases.intersection(val_cases):
                raise ValueError(f"Invalid inner train/validation case split in fold {fold}")
            heldout = set(folds.loc[folds["fold"].eq(fold), "case_id"].astype(str))
            if heldout.intersection(val_cases) or not set(val_cases).issubset(set(feature_manifest["case_id"].astype(str))):
                raise ValueError(f"Validation cases overlap outer test or lack features in fold {fold}")
            args = argparse.Namespace(r2p_variant="full", seed=SEED)
            model = training.R2PTaskModel(args, pretrain_payload, device).to(device)
            model.load_state_dict(task_payload["state_dict"], strict=True)
            model.eval()
            rows = []
            with torch.inference_mode():
                for index, case_id in enumerate(val_cases, start=1):
                    logit = float(training.forward_patient(model, features, case_id, device).detach().float().cpu().item())
                    probability = float(torch.sigmoid(torch.tensor(logit)).item())
                    if not np.isfinite(logit) or not (0.0 <= probability <= 1.0):
                        raise ValueError(f"Invalid validation probability in fold {fold}/{case_id}")
                    rows.append({"source_fold": fold, "case_id": case_id,
                                 "patient_outer_fold": int(fold_map[case_id]),
                                 "raw_logit": logit, "raw_probability": probability,
                                 "checkpoint_sha256": spec["checkpoint_sha256"],
                                 "n_inner_validation_cases": len(val_cases)})
                    if index % 10 == 0:
                        print(f"fold{fold}: {index}/{len(val_cases)} inner validation cases", flush=True)
            fold_frame = pd.DataFrame(rows)
            if fold_frame["case_id"].duplicated().any() or len(fold_frame) != len(val_cases):
                raise ValueError(f"Incomplete validation forward for fold {fold}")
            write_csv(OUT_DIR / f"inner_validation_fold{fold}.csv", fold_frame)
            all_rows.extend(rows)
            write_json(status_path, {"status": "RUNNING", "started_at_utc": started, "updated_at_utc": now(),
                                     "labels_read": False, "outer_test_predictions_or_labels_read": False,
                                     "completed_folds": list(range(fold + 1)), "n_validation_rows": len(all_rows),
                                     "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                                     "protocol_sha256": sha256(protocol_path)})
            del model, task_payload, pretrain_payload
            features.cache.clear()
            features.region_cache._cache.clear()
            features.region_cache._region_cache.clear()
            torch.cuda.empty_cache()
            print(f"COMPLETED fold{fold}: {len(val_cases)} inner validation cases", flush=True)

        all_frame = pd.DataFrame(all_rows)
        if all_frame.duplicated(["source_fold", "case_id"]).any() or len(all_frame) != sum(
                len(pd.read_csv(OUT_DIR / f"inner_validation_fold{fold}.csv")) for fold in range(5)):
            raise ValueError("Invalid merged validation output coverage")
        write_csv(OUT_DIR / "inner_validation_logits.csv", all_frame)
        output_hashes = {p.name: sha256(p) for p in sorted(OUT_DIR.iterdir())
                         if p.is_file() and p.name not in {"summary.json", "run_status.json"}}
        summary = {"status": "R2P_MSI_INNER_VALIDATION_FORWARD_COMPLETE",
                   "finished_at_utc": now(), "n_source_folds": 5,
                   "n_validation_rows": len(all_frame),
                   "validation_cases_per_fold": {str(f): int((all_frame["source_fold"] == f).sum()) for f in range(5)},
                   "all_validation_cases_outside_own_outer_test_fold": bool(
                       (all_frame["source_fold"] != all_frame["patient_outer_fold"]).all()),
                   "labels_read": False, "outer_test_predictions_or_labels_read": False,
                   "gpu_peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
                   "output_sha256": output_hashes}
        write_json(OUT_DIR / "summary.json", summary)
        write_json(status_path, {**summary, "started_at_utc": started,
                                 "protocol_sha256": sha256(protocol_path)})
        print(json.dumps(summary, indent=2), flush=True)
    except Exception:
        write_json(status_path, {"status": "FAILED_R2P_MSI_INNER_VALIDATION_FORWARD",
                                 "failed_at_utc": now(), "labels_read": False,
                                 "outer_test_predictions_or_labels_read": False,
                                 "completed_folds": json.loads(status_path.read_text()).get("completed_folds", []),
                                 "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
