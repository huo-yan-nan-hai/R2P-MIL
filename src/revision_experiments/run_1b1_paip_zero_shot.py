#!/usr/bin/env python3
"""Frozen six-method PAIP 2020 MSI inference; target labels are never opened."""
from __future__ import annotations

import pathlib as _pathlib, sys as _sys
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[2]
for _p in (_REPO_ROOT, _REPO_ROOT / 'src' / 'core', _REPO_ROOT / 'src' / 'revision_experiments'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import hashlib
import json
import os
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


CRC_ROOT = Path(os.environ.get("DATA_ROOT", ".")) / "CRC"
PROJECT = CRC_ROOT / "projects/02_tcga_multimodal_mol_guided"
SCRIPT_ROOT = PROJECT / "scripts"
TRAINER_DIR = SCRIPT_ROOT / "jbhi_resubmission"
EXP_ROOT = CRC_ROOT / "results/jbhi_major_revision_20261214"
OUT_DIR = EXP_ROOT / "wave1_zero_shot/1B_1_paip2020_msi"
RESULTS = CRC_ROOT / "results/jbhi_resubmission"
FEATURE_DIR = CRC_ROOT / "experiments/project1_v2_multimag_202612/stage2/paip2020/features_20x_uni2h_20261213_r3"
EXPECTED_FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
EXPECTED_TANGLE_COMMIT = "266a756a2574e18baab0b56a6809b5b274d48f14"
EXPECTED_TANGLE_CORE_SHA256 = {
    "core/models/mmssl.py": "f898f244ab7d90a629d9e625438034c9bf134765933b6523a9e622c0bddcce38",
    "core/models/abmil.py": "8148b4fcd2f04936b22e24d8b7a0c82ce27eced530f7e025580e9e085c9b1f2f",
    "core/loss/tangle_loss.py": "2d8c8d6ffaf9b233194b07f20d67f7ffd21f1ae81a6641a1b9d8adc81d21a9ce",
    "core/utils/learning.py": "f099aba563c16c605c0b95d1b8ba27026c627d8293cdf4fad0f3aa58fff8a2ab",
}
GROUPS = {
    "R2P-MIL": ("r2p_foldlocal", "r2p"),
    "w/o Pathway": ("ablations/no_pathway", "no_pathway"),
    "TANGLE": ("tangle_official_foldlocal", "tangle"),
    "ABMIL": ("abmil", "abmil"),
    "WSI-only": ("wsi_only_matched", "wsi"),
    "Shuffled RNA": ("ablations/shuffled_rna", "shuffled"),
}
GRID_SIZE = 3584.0
FEATURE_DIM = 1536


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


class PAIPFeatureCache:
    """Expose read-only PAIP H5 layout through the existing regional cache contract."""

    def __init__(self, paths: dict[str, Path], regional):
        self.paths = paths
        self.regional = regional
        self.cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, None]] = {}

    def get(self, case_id: str, resample=None):
        if case_id not in self.cache:
            path = self.paths[case_id]
            with h5py.File(path, "r") as handle:
                features = np.asarray(handle["20x/features"], dtype=np.float32)
                coords = np.asarray(handle["coords_level0"], dtype=np.float64)
            if features.ndim != 2 or features.shape[1] != FEATURE_DIM or coords.shape != (len(features), 2):
                raise ValueError(f"Unexpected PAIP feature/coordinate shape for {path.name}")
            if len(features) < 10 or not np.isfinite(features).all() or not np.isfinite(coords).all():
                raise ValueError(f"Invalid PAIP feature values for {path.name}")
            slide_id = np.zeros(len(features), dtype=np.int64)
            self.cache[case_id] = (features, coords, slide_id, None)
        return self.cache[case_id]

    def get_regions(self, case_id, grid_size, resample=None, coords=None, slide_id=None):
        if coords is None or slide_id is None:
            _, coords, slide_id, _ = self.get(case_id)
        return self.regional.assign_grid_regions_by_slide(coords, slide_id, float(grid_size))

    def drop(self, case_id: str):
        self.cache.pop(case_id, None)


def model_paths(relative: str, fold: int) -> dict[str, Path]:
    base = RESULTS / relative
    return {
        "base": base,
        "protocol": base / f"protocol_fold{fold}.json",
        "status": base / f"status_fold{fold}.json",
        "task": base / "fold_checkpoints" / f"msi_mantis_fold{fold}.pt",
        "task_completion": base / "fold_outputs" / f"msi_mantis_fold{fold}_completion.json",
        "oof": base / "fold_outputs" / f"msi_mantis_fold{fold}_predictions.csv",
        "pretrain": base / "pretraining" / f"fold{fold}.pt",
        "pretrain_completion": base / "pretraining" / f"fold{fold}_completion.json",
    }


def load_task_and_pretrain(paths: dict[str, Path], fold: int, needs_pretrain: bool):
    protocol = json.loads(paths["protocol"].read_text(encoding="utf-8"))
    status = json.loads(paths["status"].read_text(encoding="utf-8"))
    completion = json.loads(paths["task_completion"].read_text(encoding="utf-8"))
    if protocol.get("outer_fold_sha256") != EXPECTED_FOLD_SHA256:
        raise ValueError(f"Locked fold hash mismatch: {paths['protocol']}")
    if int(protocol.get("fold", fold)) != fold or status.get("status") != "completed":
        raise ValueError(f"Source method fold is not complete: {paths['base']} fold {fold}")
    if completion.get("status") != "completed" or int(completion.get("fold", fold)) != fold:
        raise ValueError(f"Task completion record invalid: {paths['task_completion']}")
    task_sha = sha256(paths["task"])
    if task_sha != completion.get("sha256"):
        raise ValueError(f"Task checkpoint hash mismatch: {paths['task']}")
    task = torch.load(paths["task"], map_location="cpu", weights_only=False)
    if int(task.get("fold", -1)) != fold or task.get("protocol_id") != protocol.get("protocol_id"):
        raise ValueError(f"Task checkpoint/protocol mismatch: {paths['task']}")
    assets = {str(paths[k]): sha256(paths[k]) for k in ("protocol", "status", "task", "task_completion")}
    pretrained = None
    if needs_pretrain:
        pre_completion = json.loads(paths["pretrain_completion"].read_text(encoding="utf-8"))
        if pre_completion.get("status") != "completed" or int(pre_completion.get("fold", -1)) != fold:
            raise ValueError(f"Pretraining completion record invalid: {paths['pretrain_completion']}")
        pre_sha = sha256(paths["pretrain"])
        if pre_sha != pre_completion.get("sha256") or task.get("pretrain_sha256") != pre_sha:
            raise ValueError(f"Task checkpoint is not linked to source pretraining: {paths['base']}")
        pretrained = torch.load(paths["pretrain"], map_location="cpu", weights_only=False)
        assets[str(paths["pretrain"])] = pre_sha
        assets[str(paths["pretrain_completion"])] = sha256(paths["pretrain_completion"])
    return protocol, task, pretrained, assets


def source_threshold(relative: str, fold_ids=range(5)) -> tuple[float, dict]:
    frames = []
    for fold in fold_ids:
        path = model_paths(relative, fold)["oof"]
        frame = pd.read_csv(path)
        if not {"case_id", "fold", "y_true", "score"}.issubset(frame.columns):
            raise ValueError(f"Unexpected source OOF schema: {path}")
        if frame["case_id"].duplicated().any() or not np.isfinite(frame[["y_true", "score"]].to_numpy(dtype=float)).all():
            raise ValueError(f"Invalid source OOF predictions: {path}")
        if not frame["score"].between(0, 1).all():
            raise ValueError(f"Source OOF score is not a probability: {path}")
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    if data["case_id"].duplicated().any() or data["y_true"].nunique() != 2:
        raise ValueError(f"Invalid pooled source OOF predictions for {relative}")
    y = data["y_true"].to_numpy(dtype=int)
    score = data["score"].to_numpy(dtype=float)
    candidates = np.unique(score)
    valid = [float(thr) for thr in candidates if float(np.mean(score[y == 1] >= thr)) >= 0.95]
    if not valid:
        raise ValueError(f"No source threshold reaches 95% sensitivity for {relative}")
    threshold = max(valid)
    info = {
        "source_oof_n": int(len(data)),
        "source_positive": int(y.sum()),
        "source_negative": int(len(y) - y.sum()),
        "threshold": threshold,
        "source_sensitivity": float(np.mean(score[y == 1] >= threshold)),
        "source_specificity": float(np.mean(score[y == 0] < threshold)),
        "source_prediction_files_sha256": {str(model_paths(relative, f)["oof"]): sha256(model_paths(relative, f)["oof"]) for f in fold_ids},
    }
    return threshold, info


def load_fold_models(fold: int, trainer, device, r2p_template: dict) -> tuple[dict, dict]:
    models, assets, protocols = {}, {}, {}
    for display, (relative, kind) in GROUPS.items():
        paths = model_paths(relative, fold)
        uses_pretrain = kind in {"r2p", "no_pathway", "tangle", "shuffled"}
        protocol, task, pretrained, method_assets = load_task_and_pretrain(paths, fold, uses_pretrain)
        if kind == "r2p":
            args = SimpleNamespace(r2p_variant="full", seed=int(protocol.get("seed", 20260715)))
            model = trainer.R2PTaskModel(args, pretrained, device)
        elif kind == "no_pathway":
            args = SimpleNamespace(r2p_variant="no_pathway", seed=int(protocol.get("seed", 20260715)))
            model = trainer.R2PTaskModel(args, pretrained, device)
        elif kind == "shuffled":
            args = SimpleNamespace(r2p_variant="full", seed=int(protocol.get("seed", 20260715)))
            model = trainer.R2PTaskModel(args, pretrained, device)
        elif kind == "wsi":
            args = SimpleNamespace(r2p_variant="full", seed=int(protocol.get("seed", 20260715)))
            model = trainer.R2PTaskModel(args, r2p_template, device)
        elif kind == "tangle":
            config = task.get("config")
            if not isinstance(config, dict):
                raise ValueError(f"Missing official TANGLE config for fold {fold}")
            model = trainer.OfficialTaskModel(config, pretrained["state_dict"])
            official_root = PROJECT / "external_baselines/TANGLE_official_266a756"
            if protocol.get("official_commit") != EXPECTED_TANGLE_COMMIT:
                raise ValueError("TANGLE commit differs from locked source")
            for relative_file, expected_hash in EXPECTED_TANGLE_CORE_SHA256.items():
                source_file = official_root / relative_file
                if sha256(source_file) != expected_hash:
                    raise ValueError(f"TANGLE core code hash mismatch: {source_file}")
                method_assets[str(source_file)] = expected_hash
        else:
            cfg = SimpleNamespace(hidden_dim=512, embed_dim=256, dropout=0.25)
            model = trainer.baselines.make_model(cfg, "abmil", FEATURE_DIM, device)
        model.load_state_dict(task["state_dict"], strict=True)
        model.to(device).eval()
        models[display] = (model, kind)
        protocols[display] = {"protocol_id": protocol["protocol_id"], "method": protocol.get("method"), "r2p_configuration": protocol.get("r2p_configuration")}
        assets.update(method_assets)
    return models, {"protocols": protocols, "assets_sha256": assets}


def main() -> None:
    if OUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite existing PAIP experiment output: {OUT_DIR}")
    if os.environ.get("CUDA_EXPERIMENT_MODE") != "gated":
        raise RuntimeError("CUDA launch refused without external GPU preflight gate")
    physical_gpu = int(os.environ.get("CRC_EXPERIMENT_GPU_INDEX", "-1"))
    gpu_uuid = os.environ.get("CRC_EXPERIMENT_GPU_UUID", "")
    if physical_gpu < 0 or not gpu_uuid or os.environ.get("CUDA_VISIBLE_DEVICES") != str(physical_gpu):
        raise RuntimeError("Physical GPU index/UUID and CUDA_VISIBLE_DEVICES do not match the preflight")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing CPU fallback for full PAIP inference")
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")

    files = sorted(FEATURE_DIR.glob("*_20x.h5"))
    if len(files) != 47:
        raise ValueError(f"Expected all 47 PAIP 20x UNI2-h feature files, found {len(files)}")
    paths = {path.name.removesuffix("_20x.h5"): path for path in files}
    if len(paths) != 47:
        raise ValueError("Duplicate PAIP case identifiers from feature filenames")
    feature_manifest = []
    feature_hashes = {}
    for case_id, path in sorted(paths.items()):
        with h5py.File(path, "r") as handle:
            features = handle["20x/features"]
            coords = handle["coords_level0"]
            attrs = dict(handle.attrs)
            if features.ndim != 2 or features.shape[1] != FEATURE_DIM or coords.shape != (features.shape[0], 2):
                raise ValueError(f"PAIP UNI2-h feature contract mismatch: {path}")
            if str(attrs.get("encoder", "")) != "uni2h" or str(attrs.get("encoder_retrained", "")) != "False":
                raise ValueError(f"Unexpected or retrained encoder for {path}")
            if int(attrs.get("patch_size_level0", -1)) != 448 or str(attrs.get("msi_labels_read", "")) != "False":
                raise ValueError(f"Unexpected patch geometry or label provenance for {path}")
            n_patches = int(features.shape[0])
        digest = sha256(path)
        feature_hashes[str(path)] = digest
        feature_manifest.append({"case_id": case_id, "feature_file": str(path), "n_patches": n_patches, "sha256": digest})

    thresholds, threshold_details = {}, {}
    for display, (relative, _) in GROUPS.items():
        thresholds[display], threshold_details[display] = source_threshold(relative)

    output_parent = OUT_DIR.parent
    output_parent.mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=False)
    (OUT_DIR / "case_feature_manifest.csv").write_text(pd.DataFrame(feature_manifest).to_csv(index=False), encoding="utf-8")
    fold_file = CRC_ROOT / "data/tcga_crc_multimodal_step2_20260717_hallmark20_hvg_exclude_bad25/paired_5fold.csv"
    if sha256(fold_file) != EXPECTED_FOLD_SHA256:
        raise ValueError("Remote locked outer-fold file hash mismatch")
    started = now()
    protocol = {
        "experiment": "Wave 1B.1 PAIP 2020 frozen-source zero-shot MSI",
        "status": "LOCKED_BEFORE_TARGET_INFERENCE",
        "locked_at_utc": started,
        "outer_fold_sha256": EXPECTED_FOLD_SHA256,
        "methods": list(GROUPS),
        "target_cases": sorted(paths),
        "target_case_count": len(paths),
        "test_time_input": "precomputed H&E UNI2-h features only; PAIP labels and RNA are not loaded by this inference program",
        "training": False, "target_fitting": False, "target_calibration": False, "target_threshold_selection": False,
        "probability_aggregation": "arithmetic mean of the five source-fold sigmoid probabilities per case and method",
        "operating_point": "one method-specific probability threshold selected from its source TCGA pooled OOF predictions at sensitivity >=0.95, fixed before target evaluation",
        "source_thresholds_and_source_metrics": threshold_details,
        "feature_contract": {"encoder": "UNI2-h", "feature_dim": FEATURE_DIM, "patch_size_level0": 448,
                             "physical_fov_um": 112.0, "region_grid_level0": GRID_SIZE,
                             "source_h5_layout": "20x/features and coords_level0", "target_labels_read": False},
        "feature_h5_sha256": feature_hashes,
        "locked_source_fold_models": {},
        "gpu": {"physical_index": physical_gpu, "uuid": gpu_uuid},
        "manuscript_tex_modified": False,
    }
    write_json(OUT_DIR / "protocol.json", protocol)
    pd.DataFrame([{"status": "pending post-inference label evaluation", "labels_loaded": False}]).to_csv(
        OUT_DIR / "metrics.csv", index=False
    )
    write_json(OUT_DIR / "run_status.json", {"status": "running", "started_utc": started, "completed_cases": 0, "target_labels_read": False})
    write_json(OUT_DIR / "summary.json", {"status": "inference_running", "n_cases": 47, "target_labels_read": False})

    try:
        sys.path[:0] = [str(SCRIPT_ROOT), str(TRAINER_DIR), str(PROJECT)]
        import train_foldlocal_jbhi_models as trainer
        template = torch.load(RESULTS / "r2p_foldlocal/pretraining/fold0.pt", map_location="cpu", weights_only=False)
        cache = PAIPFeatureCache(paths, trainer.regional)
        prediction_rows = []
        fold_sources = {}
        started_clock = time.monotonic()
        torch.cuda.reset_peak_memory_stats(0)
        for fold in range(5):
            models, source_record = load_fold_models(fold, trainer, device, template)
            fold_sources[str(fold)] = source_record
            for case_id in sorted(paths):
                x, region_id, n_regions, centers, region_slide, local, coords, _ = trainer.regional.prepare_case_region(
                    cache, case_id, GRID_SIZE, device, resample=False
                )
                if x.shape[1] != FEATURE_DIM or x.shape[0] < 10 or not torch.isfinite(x).all():
                    raise ValueError(f"Invalid model input: {case_id}; shape={tuple(x.shape)}")
                with torch.inference_mode():
                    for method, (model, kind) in models.items():
                        if kind in {"tangle", "abmil"}:
                            logit = float(model(x).reshape(-1)[0].item())
                        else:
                            output = model.trunk(x, region_id, n_regions, centers, region_slide, local, want_heatmap=False)
                            logit = float(model.head(output["embedding"]).reshape(-1)[0].item())
                        probability = float(torch.sigmoid(torch.tensor(logit, dtype=torch.float64)).item())
                        if not np.isfinite(logit) or not 0 <= probability <= 1:
                            raise ValueError(f"Nonfinite probability for {case_id}/{method}/fold{fold}")
                        prediction_rows.append({"case_id": case_id, "fold": fold, "method": method,
                                                "n_patches": int(x.shape[0]), "n_regions": int(n_regions),
                                                "logit": logit, "probability": probability,
                                                "source_threshold": thresholds[method]})
                cache.drop(case_id)
                del x, region_id, centers, region_slide, local, coords
                torch.cuda.empty_cache()
            del models
            torch.cuda.empty_cache()
            partial = pd.DataFrame(prediction_rows)
            partial.to_csv(OUT_DIR / "predictions_partial.csv", index=False)
            write_json(OUT_DIR / "run_status.json", {"status": "running", "started_utc": started,
                       "updated_utc": now(), "completed_folds": fold + 1, "completed_cases": (fold + 1) * len(paths),
                       "target_labels_read": False, "gpu_peak_memory_bytes": int(torch.cuda.max_memory_allocated(0))})
            print(json.dumps({"fold_completed": fold, "cases": len(paths), "rows": len(prediction_rows)}), flush=True)

        predictions = pd.DataFrame(prediction_rows)
        expected_rows = len(paths) * 5 * len(GROUPS)
        if len(predictions) != expected_rows or predictions.duplicated(["case_id", "fold", "method"]).any():
            raise ValueError(f"Invalid prediction coverage: {len(predictions)} rows; expected {expected_rows}")
        if set(predictions["case_id"]) != set(paths):
            raise ValueError("PAIP prediction case coverage mismatch")
        predictions.to_csv(OUT_DIR / "fold_predictions.csv", index=False)
        ensemble = predictions.groupby(["case_id", "method"], as_index=False).agg(
            probability=("probability", "mean"), logit_mean=("logit", "mean"),
            source_threshold=("source_threshold", "first"), n_patches=("n_patches", "first"),
            n_regions=("n_regions", "first"),
        )
        ensemble.to_csv(OUT_DIR / "predictions.csv", index=False)
        (OUT_DIR / "predictions_partial.csv").unlink(missing_ok=True)
        protocol["locked_source_fold_models"] = fold_sources
        protocol["completed_utc"] = now()
        write_json(OUT_DIR / "protocol.json", protocol)
        result = {
            "status": "inference_complete_pending_blind_label_evaluation",
            "n_cases": int(ensemble["case_id"].nunique()), "n_methods": len(GROUPS),
            "n_fold_predictions": int(len(predictions)), "n_patient_predictions": int(len(ensemble)),
            "n_feature_patches": int(sum(row["n_patches"] for row in feature_manifest)),
            "gpu_runtime_seconds": float(time.monotonic() - started_clock),
            "gpu_peak_memory_bytes": int(torch.cuda.max_memory_allocated(0)),
            "target_labels_read": False, "target_metrics_computed": False,
            "claim_boundary": "Frozen source-model predictions only; no PAIP training, fitting, calibration, or threshold selection.",
        }
        pd.DataFrame([{"status": "awaiting independent label evaluation", "labels_loaded": False}]).to_csv(
            OUT_DIR / "metrics.csv", index=False
        )
        write_json(OUT_DIR / "summary.json", result)
        write_json(OUT_DIR / "run_status.json", {"status": "inference_complete_pending_label_evaluation",
                   "started_utc": started, "completed_utc": now(), "completed_folds": 5,
                   "n_cases": result["n_cases"], "n_rows": result["n_fold_predictions"],
                   "target_labels_read": False, "gpu_peak_memory_bytes": result["gpu_peak_memory_bytes"]})
        print(json.dumps(result, indent=2), flush=True)
    except Exception:
        write_json(OUT_DIR / "run_status.json", {"status": "failed", "updated_utc": now(),
                   "completed_folds": len(fold_sources) if "fold_sources" in locals() else 0,
                   "target_labels_read": False, "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    main()
