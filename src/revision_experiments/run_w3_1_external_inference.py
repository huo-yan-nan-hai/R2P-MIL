#!/usr/bin/env python3
"""Label-blind CPTAC-COAD and PAIP 2020 inference for the two W3-1 arms."""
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
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pandas as pd
import torch

ROOT = Path(os.environ.get("DATA_ROOT", ".")) / "CRC"
PROJECT = ROOT / "projects/02_tcga_multimodal_mol_guided"
REVISION = ROOT / "results/jbhi_major_revision_20261214"
EXP_ROOT = REVISION / "wave3/W3_1"
GPU_INDEX = 4
GPU_UUID = "GPU-d7b6159f-317b-3293-0ae7-f0b131e28f9a"
GRID_SIZE = 3584.0
FEATURE_DIM = 1536
PAIP_FEATURE_DIR = ROOT / "experiments/project1_v2_multimag_202612/stage2/paip2020/features_20x_uni2h_20261213_r3"
ARMS = {
    "flat_abmil_r2p_global": EXP_ROOT / "flat_abmil_r2p_global_20261215_attempt2",
    "r2p_hier_tangle_schedule": EXP_ROOT / "r2p_hier_tangle_schedule_20261215_attempt1",
}

sys.path[:0] = [
    str(REVISION / "scripts"),
    str(PROJECT / "scripts"),
    str(PROJECT / "scripts/jbhi_resubmission"),
    str(PROJECT),
    str(ROOT),
]

import train_foldlocal_jbhi_models as trainer
import run_no_region_final_protocol as flat
import run_1b3_cptac_hallmark_frozen as cptac_ref
import run_w3_1_crossed_arch_schedule as w3


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    temp.replace(path)


class PAIPFeatureCache:
    def __init__(self, paths: dict[str, Path]):
        self.paths = paths
        self._cache = {}

    def get(self, case_id: str, resample=None):
        if case_id not in self._cache:
            path = self.paths[case_id]
            with h5py.File(path, "r") as handle:
                features = np.asarray(handle["20x/features"], dtype=np.float32)
                coords = np.asarray(handle["coords_level0"], dtype=np.float64)
            if features.ndim != 2 or features.shape[1] != FEATURE_DIM or coords.shape != (len(features), 2):
                raise RuntimeError(f"Invalid PAIP features/coordinates: {path}")
            self._cache[case_id] = (features, coords, np.zeros(len(features), dtype=np.int64), None)
        return self._cache[case_id]

    def get_regions(self, case_id, grid_size, resample=None, coords=None, slide_id=None):
        if coords is None or slide_id is None:
            _, coords, slide_id, _ = self.get(case_id)
        return trainer.regional.assign_grid_regions_by_slide(coords, slide_id, float(grid_size))

    def drop(self, case_id: str):
        self._cache.pop(case_id, None)


def build_external_cache(cohort: str, seed: int):
    if cohort == "CPTAC-COAD":
        manifest, hashes, contracts = cptac_ref.build_feature_manifest()
        cache = trainer.regional.RegionFeatureCache(
            manifest, "uni2h", 0, seed, resample_each_epoch=False
        )
        cases = manifest.case_id.astype(str).tolist()
        if len(cases) != 106 or int(manifest.n_slides.sum()) != 223:
            raise RuntimeError("Unexpected audited CPTAC patient/slide coverage")
        rows = manifest.copy()
        rows["cohort"] = cohort
        return cases, cache, rows, hashes, contracts

    if cohort == "PAIP-2020":
        files = sorted(PAIP_FEATURE_DIR.glob("*_20x.h5"))
        paths = {path.name.removesuffix("_20x.h5"): path for path in files}
        if len(paths) != 47 or len(files) != 47:
            raise RuntimeError(f"Expected 47 PAIP feature bags, found {len(paths)}")
        hashes, rows = {}, []
        for case_id, path in sorted(paths.items()):
            with h5py.File(path, "r") as handle:
                features = handle["20x/features"]
                coords = handle["coords_level0"]
                attrs = dict(handle.attrs)
                if features.ndim != 2 or features.shape[1] != FEATURE_DIM:
                    raise RuntimeError(f"Invalid PAIP feature shape: {path}")
                if coords.shape != (features.shape[0], 2):
                    raise RuntimeError(f"Invalid PAIP coordinate shape: {path}")
                if str(attrs.get("encoder", "")) != "uni2h" or str(attrs.get("encoder_retrained", "")) != "False":
                    raise RuntimeError(f"Unexpected PAIP encoder provenance: {path}")
                if int(attrs.get("patch_size_level0", -1)) != 448:
                    raise RuntimeError(f"Unexpected PAIP patch geometry: {path}")
                if str(attrs.get("msi_labels_read", "")) != "False":
                    raise RuntimeError(f"PAIP feature provenance is not label-blind: {path}")
                n_patches = int(features.shape[0])
            digest = sha256(path)
            hashes[str(path)] = digest
            rows.append({"cohort": cohort, "case_id": case_id, "n_slides": 1,
                         "n_patches": n_patches, "feature_file": str(path), "sha256": digest})
        cache = PAIPFeatureCache(paths)
        return sorted(paths), cache, pd.DataFrame(rows), hashes, {}

    raise ValueError(f"Unsupported external cohort: {cohort}")


def load_external_model(arm: str, task: str, fold: int, device: torch.device):
    base_dir = ARMS[arm]
    protocol = json.loads((base_dir / "protocol.json").read_text())
    status = json.loads((base_dir / "run_status.json").read_text())
    if protocol.get("arm") != arm or status.get("status") != "completed":
        raise RuntimeError(f"W3-1 source arm is not complete: {arm}")
    if fold not in status.get("folds_completed", []):
        raise RuntimeError(f"Source fold not complete: {arm}/fold{fold}")

    pre_path = base_dir / "pretraining" / f"fold{fold}.pt"
    pre_done_path = base_dir / "pretraining" / f"fold{fold}_completion.json"
    task_path = base_dir / "fold_checkpoints" / f"{task}_fold{fold}.pt"
    if not all(path.is_file() for path in (pre_path, pre_done_path, task_path)):
        raise FileNotFoundError(f"Missing source checkpoint for {arm}/{task}/fold{fold}")
    pre_done = json.loads(pre_done_path.read_text())
    pre_hash, task_hash = sha256(pre_path), sha256(task_path)
    if pre_done.get("status") != "completed" or pre_done.get("checkpoint_sha256") != pre_hash:
        raise RuntimeError(f"Pretraining checkpoint integrity failure: {arm}/fold{fold}")
    pretrained = torch.load(pre_path, map_location="cpu", weights_only=False)
    task_payload = torch.load(task_path, map_location="cpu", weights_only=False)
    if task_payload.get("arm") != arm or task_payload.get("task") != task or int(task_payload.get("fold", -1)) != fold:
        raise RuntimeError(f"Task checkpoint identity mismatch: {arm}/{task}/fold{fold}")
    if task_payload.get("pretrain_sha256") != pre_hash:
        raise RuntimeError(f"Task/pretraining hash link mismatch: {arm}/{task}/fold{fold}")

    if arm == "flat_abmil_r2p_global":
        model = w3.FlatR2PTaskModel()
    else:
        args = SimpleNamespace(r2p_variant="full", seed=int(protocol.get("seed", 20260715)))
        model = trainer.R2PTaskModel(args, pretrained, device)
    model.load_state_dict(task_payload["state_dict"], strict=True)
    model.to(device).eval().requires_grad_(False)
    meta = {
        "arm": arm, "task": task, "fold": fold,
        "protocol_id": protocol.get("protocol_id"),
        "pretraining_checkpoint": str(pre_path), "pretraining_sha256": pre_hash,
        "task_checkpoint": str(task_path), "task_checkpoint_sha256": task_hash,
        "selected_epoch": task_payload.get("best_epoch"),
        "target_center": float(task_payload.get("target_center", 0.0)),
        "target_scale": float(task_payload.get("target_scale", 1.0)),
    }
    return model, task_payload, meta


def predict_case(arm: str, model, cache, case_id: str, task: str, center: float,
                 scale: float, device: torch.device) -> float:
    with torch.inference_mode():
        if arm == "flat_abmil_r2p_global":
            x, *_ = flat.prepare_case_flat(cache, case_id, GRID_SIZE, device, resample=False)
            raw = model.head(model.trunk(x)["embedding"]).reshape(())
        else:
            features = SimpleNamespace(region_cache=cache)
            raw = model.forward_case(features, case_id, device)
        value = float(raw.float().cpu().item())
    if task == "msi_mantis":
        return float(torch.sigmoid(torch.tensor(value)).item())
    return value * scale + center


def drop_case(cache, case_id: str) -> None:
    if hasattr(cache, "drop"):
        cache.drop(case_id)
    elif hasattr(cache, "_cache"):
        cache._cache.pop(case_id, None)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--seed", type=int, default=20261215)
    args = parser.parse_args()
    out = Path(args.out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite external inference output: {out}")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(GPU_INDEX):
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES=4 to restrict this job to the approved GPU")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing CPU fallback")
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    actual_uuid = str(getattr(props, "uuid", "")).removeprefix("GPU-").lower()
    expected_uuid = GPU_UUID.removeprefix("GPU-").lower()
    if actual_uuid and actual_uuid != expected_uuid:
        raise RuntimeError(f"Visible GPU UUID mismatch: {props.uuid}")

    started = time.time()
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "run_status.json", {"status": "running", "target_labels_read": False,
                                          "completed_cohorts": [], "started_at_unix": started})
    protocol = {
        "experiment": "W3-1 source-only external inference for crossed architecture/schedule arms",
        "arms": {name: {"source_dir": str(path),
                        "source_protocol_sha256": sha256(path / "protocol.json")}
                 for name, path in ARMS.items()},
        "cohorts": ["CPTAC-COAD", "PAIP-2020"],
        "tasks": {"CPTAC-COAD": ["msi_mantis", "tmb_continuous"],
                  "PAIP-2020": ["msi_mantis"]},
        "external_folds": 5,
        "prediction_aggregation": "arithmetic mean of five frozen source-fold probabilities or continuous predictions per patient",
        "target_fit": False, "target_finetuning": False, "target_calibration": False,
        "target_threshold_selection": False, "target_labels_read": False,
        "test_time_inputs": "precomputed UNI2-h H&E features and coordinates only",
        "gpu_index": GPU_INDEX, "gpu_uuid": GPU_UUID,
    }
    write_json(out / "protocol.json", protocol)
    all_rows, feature_manifest_rows, all_assets = [], [], {}
    try:
        for cohort in ("CPTAC-COAD", "PAIP-2020"):
            cases, cache, manifest, hashes, contracts = build_external_cache(cohort, args.seed)
            feature_manifest_rows.append(manifest)
            all_assets.update(hashes)
            cohort_rows = []
            tasks = ["msi_mantis", "tmb_continuous"] if cohort == "CPTAC-COAD" else ["msi_mantis"]
            model_bundles = []
            for arm in ARMS:
                for task in tasks:
                    for fold in range(5):
                        model, task_payload, model_meta = load_external_model(arm, task, fold, device)
                        all_assets[model_meta["task_checkpoint"]] = model_meta["task_checkpoint_sha256"]
                        all_assets[model_meta["pretraining_checkpoint"]] = model_meta["pretraining_sha256"]
                        model_bundles.append((arm, task, fold, model, model_meta))
                        del task_payload
            for case_id in cases:
                for arm, task, fold, model, model_meta in model_bundles:
                    prediction = predict_case(
                        arm, model, cache, str(case_id), task,
                        model_meta["target_center"], model_meta["target_scale"], device
                    )
                    if not np.isfinite(prediction):
                        raise RuntimeError(f"Non-finite prediction: {cohort}/{arm}/{task}/{fold}/{case_id}")
                    cohort_rows.append({"cohort": cohort, "arm": arm, "task": task,
                                        "fold": fold, "case_id": str(case_id),
                                        "prediction": prediction,
                                        "selected_epoch": model_meta["selected_epoch"],
                                        "task_checkpoint_sha256": model_meta["task_checkpoint_sha256"],
                                        "pretraining_sha256": model_meta["pretraining_sha256"]})
                drop_case(cache, str(case_id))
                if (len(cohort_rows) // max(1, len(model_bundles))) % 10 == 0:
                    print(json.dumps({"cohort": cohort, "cases_completed":
                                      len(cohort_rows) // max(1, len(model_bundles)),
                                      "total_cases": len(cases)}), flush=True)
            for _, _, _, model, _ in model_bundles:
                del model
            del model_bundles
            torch.cuda.empty_cache()
            expected_rows = len(cases) * 5 * (2 * len(tasks))
            if len(cohort_rows) != expected_rows:
                raise RuntimeError(f"Incomplete predictions for {cohort}: {len(cohort_rows)} != {expected_rows}")
            frame = pd.DataFrame(cohort_rows)
            if frame.duplicated(["cohort", "arm", "task", "fold", "case_id"]).any():
                raise RuntimeError(f"Duplicate patient/fold predictions in {cohort}")
            all_rows.extend(cohort_rows)
            status = json.loads((out / "run_status.json").read_text())
            status["completed_cohorts"].append(cohort)
            status["last_completed_cases"] = len(cases)
            write_json(out / "run_status.json", status)

        fold_predictions = pd.DataFrame(all_rows)
        expected_total = (106 * 5 * 4) + (47 * 5 * 2)
        if len(fold_predictions) != expected_total:
            raise RuntimeError(f"Unexpected total fold prediction rows: {len(fold_predictions)}")
        predictions = fold_predictions.groupby(["cohort", "arm", "task", "case_id"], as_index=False).agg(
            prediction=("prediction", "mean"), n_source_folds=("fold", "nunique"))
        if not predictions.n_source_folds.eq(5).all():
            raise RuntimeError("Every patient prediction must average five source folds")
        fold_predictions.to_csv(out / "fold_predictions.csv", index=False, float_format="%.12g")
        predictions.to_csv(out / "predictions.csv", index=False, float_format="%.12g")
        pd.concat(feature_manifest_rows, ignore_index=True, sort=False).to_csv(
            out / "feature_manifest.csv", index=False, float_format="%.12g"
        )
        summary = {
            "status": "W3_1_EXTERNAL_LABEL_FREE_INFERENCE_COMPLETE",
            "completed_at_unix": time.time(), "n_fold_predictions": len(fold_predictions),
            "n_patient_predictions": len(predictions),
            "rows_by_cohort": {str(k): int(v) for k, v in fold_predictions.groupby("cohort").size().items()},
            "target_labels_read": False, "target_fit": False, "target_calibration": False,
            "target_threshold_selection": False,
            "gpu_peak_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
            "elapsed_seconds": time.time() - started,
            "feature_assets_sha256": all_assets,
            "output_sha256": {name: sha256(out / name) for name in
                              ("protocol.json", "feature_manifest.csv", "fold_predictions.csv", "predictions.csv")},
        }
        write_json(out / "summary.json", summary)
        status = {"status": summary["status"], "target_labels_read": False,
                  "completed_cohorts": ["CPTAC-COAD", "PAIP-2020"],
                  "n_fold_predictions": len(fold_predictions),
                  "n_patient_predictions": len(predictions),
                  "finished_at_unix": time.time()}
        write_json(out / "run_status.json", status)
        print(json.dumps(summary, indent=2), flush=True)
    except Exception as exc:
        status = {"status": "failed", "target_labels_read": False,
                  "error": repr(exc), "traceback": traceback.format_exc(),
                  "failed_at_unix": time.time()}
        write_json(out / "run_status.json", status)
        raise


if __name__ == "__main__":
    main()
