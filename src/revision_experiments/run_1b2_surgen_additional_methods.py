#!/usr/bin/env python3
"""Frozen five-fold SurGen inference for ABMIL and the w/o Pathway ablation."""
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

import numpy as np
import pandas as pd
import torch


CRC_ROOT = Path(os.environ.get("DATA_ROOT", ".")) / "CRC"
PROJECT = CRC_ROOT / "projects/02_tcga_multimodal_mol_guided"
EXPERIMENT = CRC_ROOT / "experiments/project2_public_encoder_fair_comparison_20261022"
RESULTS = CRC_ROOT / "results/jbhi_resubmission"
FOLD_FILE = CRC_ROOT / "data/tcga_crc_multimodal_step2_20260717_hallmark20_hvg_exclude_bad25/paired_5fold.csv"
EXPECTED_FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
EXPECTED_ENCODER_SHA256 = "6e077eda234bebc595868d918d3458d9dd32a050199b0ff04443b2f46a0a3b1e"
REGION_GRID_LEVEL0 = 8056.0
CASE_MANIFEST = EXPERIMENT / "audits/surgen_official_test_case_manifest_label_free_20261024.csv"
SLIDE_MANIFEST = EXPERIMENT / "audits/surgen_official_test_slides_inputs_20261024.csv"
FEATURE_DIR = EXPERIMENT / "preprocessing/surgen_official_test_uni2h_flat_20261026/features"
COORD_DIR = EXPERIMENT / "preprocessing/surgen_official_test_uni2h_flat_20261026/coords"
PHYSICAL_SCALE_AUDIT = EXPERIMENT / "audits/surgen_test_czi_physical_scale_20261024/summary.json"
OUT_DIR = CRC_ROOT / "results/jbhi_major_revision_20261214/wave1_zero_shot/1B_2_surgen_additional_methods"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def imports():
    sys.path[:0] = [str(PROJECT / "scripts"), str(PROJECT / "scripts/jbhi_resubmission"), str(PROJECT), str(EXPERIMENT)]
    import train_foldlocal_jbhi_models as trainer
    import run_surgen_official_test_uni2h_inference_20261024 as source_runner
    return trainer, source_runner


def feature_and_cohort_preflight(trainer, source_runner):
    if sha256(FOLD_FILE) != EXPECTED_FOLD_SHA256:
        raise ValueError("Locked TCGA outer-fold SHA-256 changed")
    if source_runner.EXPECTED_ENCODER_SHA256 != EXPECTED_ENCODER_SHA256:
        raise ValueError("SurGen feature runner uses a different UNI2-h checkpoint")
    cases, run_cases, manifest_rows, feature_hashes, coordinate_hashes, contracts, patch_counts = (
        source_runner.build_feature_manifest(CASE_MANIFEST, SLIDE_MANIFEST, FEATURE_DIR, COORD_DIR, 0)
    )
    cohort_counts = {cohort: sum(row["cohort"] == cohort for row in run_cases)
                     for cohort in sorted({row["cohort"] for row in run_cases})}
    if len(cases) != 165 or len(run_cases) != 165 or cohort_counts != {"SR1482": 81, "SR386": 84}:
        raise ValueError(f"Unexpected locked SurGen test cohort: cases={len(run_cases)}, cohorts={cohort_counts}")
    if len(manifest_rows) != 165 or sum(int(row["n_slides"]) for row in manifest_rows) != 202:
        raise ValueError("SurGen case/slide coverage does not match the locked 165/202 counts")
    physical = json.loads(PHYSICAL_SCALE_AUDIT.read_text(encoding="utf-8"))
    if physical.get("status") != "ALL_TEST_CZI_PHYSICAL_SCALE_AUDIT_PASS" or int(physical.get("n_pass", -1)) != 202 or int(physical.get("n_fail", -1)) != 0:
        raise ValueError("Locked physical-scale audit is absent or failed")
    return cases, run_cases, manifest_rows, feature_hashes, coordinate_hashes, contracts, patch_counts, physical, cohort_counts


def load_fold_models(fold: int, trainer, device: torch.device):
    model_assets = {}
    models = {}

    no_pathway_dir = RESULTS / "ablations/no_pathway"
    no_pathway_protocol_path = no_pathway_dir / f"protocol_fold{fold}.json"
    no_pathway_protocol = json.loads(no_pathway_protocol_path.read_text(encoding="utf-8"))
    no_pathway_checkpoint_path = no_pathway_dir / "fold_checkpoints" / f"msi_mantis_fold{fold}.pt"
    no_pathway_completion_path = no_pathway_dir / "fold_outputs" / f"msi_mantis_fold{fold}_completion.json"
    no_pathway_pretrain_path = no_pathway_dir / "pretraining" / f"fold{fold}.pt"
    no_pathway_pretrain_completion_path = no_pathway_dir / "pretraining" / f"fold{fold}_completion.json"
    no_pathway_completion = json.loads(no_pathway_completion_path.read_text(encoding="utf-8"))
    no_pathway_pretrain_completion = json.loads(no_pathway_pretrain_completion_path.read_text(encoding="utf-8"))
    if (
        no_pathway_protocol.get("method") != "no_pathway"
        or no_pathway_protocol.get("r2p_configuration", {}).get("method") != "region_align"
        or no_pathway_protocol.get("pathway_readout_trained") is not False
        or no_pathway_protocol.get("outer_fold_sha256") != EXPECTED_FOLD_SHA256
        or no_pathway_completion.get("status") != "completed"
        or no_pathway_pretrain_completion.get("status") != "completed"
    ):
        raise ValueError(f"w/o Pathway protocol/completion check failed for fold {fold}")
    no_pathway_task = torch.load(no_pathway_checkpoint_path, map_location="cpu", weights_only=False)
    no_pathway_pretrain = torch.load(no_pathway_pretrain_path, map_location="cpu", weights_only=False)
    no_pathway_sha = sha256(no_pathway_checkpoint_path)
    no_pathway_pretrain_sha = sha256(no_pathway_pretrain_path)
    if (
        no_pathway_sha != no_pathway_completion.get("sha256")
        or no_pathway_pretrain_sha != no_pathway_pretrain_completion.get("sha256")
        or int(no_pathway_task.get("fold", -1)) != fold
        or no_pathway_task.get("task") != "msi_mantis"
        or no_pathway_task.get("protocol_id") != no_pathway_protocol.get("protocol_id")
        or int(no_pathway_pretrain.get("fold", -1)) != fold
        or no_pathway_task.get("pretrain_sha256") != no_pathway_pretrain_sha
    ):
        raise ValueError(f"w/o Pathway checkpoint linkage/hash check failed for fold {fold}")
    no_pathway_model = trainer.R2PTaskModel(
        SimpleNamespace(r2p_variant="no_pathway", seed=20260715), no_pathway_pretrain, device
    ).to(device)
    no_pathway_model.load_state_dict(no_pathway_task["state_dict"], strict=True)
    no_pathway_model.eval()
    models["w/o Pathway"] = no_pathway_model
    model_assets.update({
        str(no_pathway_protocol_path): sha256(no_pathway_protocol_path),
        str(no_pathway_checkpoint_path): no_pathway_sha,
        str(no_pathway_completion_path): sha256(no_pathway_completion_path),
        str(no_pathway_pretrain_path): no_pathway_pretrain_sha,
        str(no_pathway_pretrain_completion_path): sha256(no_pathway_pretrain_completion_path),
    })

    abmil_dir = RESULTS / "abmil"
    abmil_protocol_path = abmil_dir / f"protocol_fold{fold}.json"
    abmil_protocol = json.loads(abmil_protocol_path.read_text(encoding="utf-8"))
    abmil_checkpoint_path = abmil_dir / "fold_checkpoints" / f"msi_mantis_fold{fold}.pt"
    abmil_completion_path = abmil_dir / "fold_outputs" / f"msi_mantis_fold{fold}_completion.json"
    abmil_completion = json.loads(abmil_completion_path.read_text(encoding="utf-8"))
    if (
        abmil_protocol.get("method") != "abmil"
        or abmil_protocol.get("outer_fold_sha256") != EXPECTED_FOLD_SHA256
        or abmil_completion.get("status") != "completed"
    ):
        raise ValueError(f"ABMIL protocol/completion check failed for fold {fold}")
    abmil_task = torch.load(abmil_checkpoint_path, map_location="cpu", weights_only=False)
    abmil_sha = sha256(abmil_checkpoint_path)
    if (
        abmil_sha != abmil_completion.get("sha256")
        or int(abmil_task.get("fold", -1)) != fold
        or abmil_task.get("task") != "msi_mantis"
        or abmil_task.get("protocol_id") != abmil_protocol.get("protocol_id")
    ):
        raise ValueError(f"ABMIL checkpoint/protocol/hash check failed for fold {fold}")
    abmil_cfg = SimpleNamespace(hidden_dim=512, embed_dim=256, dropout=0.25)
    abmil_model = trainer.baselines.make_model(abmil_cfg, "abmil", 1536, device).to(device)
    abmil_model.load_state_dict(abmil_task["state_dict"], strict=True)
    abmil_model.eval()
    models["ABMIL"] = abmil_model
    model_assets.update({
        str(abmil_protocol_path): sha256(abmil_protocol_path),
        str(abmil_checkpoint_path): abmil_sha,
        str(abmil_completion_path): sha256(abmil_completion_path),
    })
    del no_pathway_task, no_pathway_pretrain, abmil_task
    return models, model_assets


def verify_models_cpu(trainer) -> dict:
    all_hashes = {}
    for fold in range(5):
        models, hashes = load_fold_models(fold, trainer, torch.device("cpu"))
        all_hashes.update(hashes)
        del models
    return all_hashes


def verify_free_gpu(index: int, expected_uuid: str) -> dict:
    result = subprocess.run(
        ["nvidia-smi", f"--id={index}", "--query-gpu=index,uuid,memory.used,utilization.gpu", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True,
    )
    fields = [part.strip() for part in result.stdout.strip().split(",")]
    if len(fields) != 4:
        raise RuntimeError(f"Could not parse gated GPU snapshot: {result.stdout!r}")
    observed = {"index": int(fields[0]), "uuid": fields[1], "memory_used_mib": int(fields[2]), "utilization_percent": int(fields[3])}
    if observed["index"] != index or observed["uuid"] != expected_uuid:
        raise RuntimeError(f"GPU identity changed: {observed}")
    if observed["memory_used_mib"] >= 500 or observed["utilization_percent"] != 0:
        raise RuntimeError(f"Refusing to use a non-idle GPU: {observed}")
    process_result = subprocess.run(
        ["nvidia-smi", f"--id={index}", "--query-compute-apps=pid,process_name,used_memory", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True,
    )
    if process_result.stdout.strip():
        raise RuntimeError(f"Refusing to share a GPU with existing compute processes: {process_result.stdout.strip()}")
    return observed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--preflight-only", action="store_true", help="Read and validate locked inputs/checkpoints on CPU; do not create outputs")
    args = parser.parse_args()
    trainer, source_runner = imports()
    (cases, run_cases, manifest_rows, feature_hashes, coordinate_hashes, contracts,
     patch_counts, physical, cohort_counts) = feature_and_cohort_preflight(trainer, source_runner)
    model_hashes = verify_models_cpu(trainer)
    preflight = {
        "status": "PREFLIGHT_PASS",
        "case_count": len(run_cases), "cohort_counts": cohort_counts,
        "slide_count": sum(int(row["n_slides"]) for row in manifest_rows),
        "feature_files": len(feature_hashes), "coordinate_files": len(coordinate_hashes),
        "methods": ["w/o Pathway", "ABMIL"], "folds": 5,
        "locked_fold_sha256": EXPECTED_FOLD_SHA256,
        "physical_scale_audit_sha256": sha256(PHYSICAL_SCALE_AUDIT),
        "feature_file_count": len(contracts), "model_asset_count": len(model_hashes),
        "label_free_case_manifest_sha256": sha256(CASE_MANIFEST),
        "label_free_slide_manifest_sha256": sha256(SLIDE_MANIFEST),
        "target_labels_read": False,
    }
    if args.preflight_only:
        print(json.dumps(preflight, indent=2))
        return

    if OUT_DIR.exists():
        raise FileExistsError(f"Refusing to overwrite revision output directory: {OUT_DIR}")
    if os.environ.get("CUDA_EXPERIMENT_MODE") != "gated":
        raise RuntimeError("Set CUDA_EXPERIMENT_MODE=gated only after the read-only GPU/disk preflight")
    gpu_index = int(os.environ.get("CRC_EXPERIMENT_GPU_INDEX", "-1"))
    gpu_uuid = os.environ.get("CRC_EXPERIMENT_GPU_UUID", "")
    if gpu_index < 0 or not gpu_uuid or os.environ.get("CUDA_VISIBLE_DEVICES") != str(gpu_index):
        raise RuntimeError("Physical GPU index/UUID/CUDA_VISIBLE_DEVICES do not match the external gate")
    gpu_snapshot = verify_free_gpu(gpu_index, gpu_uuid)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing CPU fallback for full SurGen inference")
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    torch.cuda.reset_peak_memory_stats(0)

    OUT_DIR.mkdir(parents=True, exist_ok=False)
    feature_manifest = pd.DataFrame([{
        "case_id": row["case_id"], trainer.regional.FEATURE_KEYS["uni2h"]: row["uni2h_feature_h5s"],
    } for row in manifest_rows])
    feature_manifest_path = OUT_DIR / "case_feature_manifest.csv"
    pd.DataFrame(manifest_rows).to_csv(feature_manifest_path, index=False)
    cache = trainer.regional.RegionFeatureCache(feature_manifest, "uni2h", 0, 20261024, resample_each_epoch=False)
    protocol = {
        "status": "LOCKED_BEFORE_INFERENCE",
        "analysis": "zero-shot frozen-model inference for the two missing SurGen methods",
        "locked_at_utc": now(),
        "methods": ["w/o Pathway", "ABMIL"],
        "source_cohorts": cohort_counts,
        "case_ids": [row["case_id"] for row in run_cases],
        "case_selection": "all 165 locked official-test cases; no label-based sampling",
        "encoder": "public frozen UNI2-h",
        "encoder_checkpoint_sha256": EXPECTED_ENCODER_SHA256,
        "outer_fold_sha256": EXPECTED_FOLD_SHA256,
        "source_prediction_aggregation": "arithmetic mean of five locked TCGA outer-fold sigmoid probabilities",
        "test_time_input": "H&E UNI2-h patch features only; no RNA, labels, fitting, calibration, or threshold selection",
        "training_run": False, "fine_tuning": False, "target_labels_read": False,
        "target_fitting": False, "target_calibration": False, "target_threshold_selection": False,
        "historical_exposure": "SurGen appeared in prior CRC-DSP work; exploratory transfer, not an untouched confirmation",
        "region_grid_level0_px": int(REGION_GRID_LEVEL0),
        "feature_source": str(FEATURE_DIR),
        "coordinate_source": str(COORD_DIR),
        "label_free_case_manifest_sha256": sha256(CASE_MANIFEST),
        "label_free_slide_manifest_sha256": sha256(SLIDE_MANIFEST),
        "physical_scale_audit_sha256": sha256(PHYSICAL_SCALE_AUDIT),
        "preflight": preflight,
        "gpu_prelaunch_snapshot": gpu_snapshot,
        "gpu_index": gpu_index, "gpu_uuid": gpu_uuid,
        "feature_h5_sha256": feature_hashes,
        "coordinate_h5_sha256": coordinate_hashes,
        "feature_contracts": contracts,
        "model_asset_sha256": model_hashes,
        "case_feature_manifest_sha256": sha256(feature_manifest_path),
        "physical_scale_audit": physical,
    }
    write_json(OUT_DIR / "protocol.json", protocol)
    start = time.monotonic()
    started_utc = now()
    write_json(OUT_DIR / "run_status.json", {
        "status": "RUNNING_INFERENCE_NO_LABELS", "started_utc": started_utc,
        "gpu_index": gpu_index, "gpu_uuid": gpu_uuid,
        "n_cases": len(run_cases), "methods": ["w/o Pathway", "ABMIL"],
        "target_labels_read": False,
    })
    try:
        fold_rows = []
        for fold in range(5):
            models, fold_assets = load_fold_models(fold, trainer, device)
            for case in run_cases:
                case_id = case["case_id"]
                x, region_id, n_regions, centers, region_slide, local, coords, _ = trainer.regional.prepare_case_region(
                    cache, case_id, REGION_GRID_LEVEL0, device, resample=False,
                )
                if x.ndim != 2 or x.shape[1] != 1536 or coords.shape[0] != x.shape[0] or not torch.isfinite(x).all():
                    raise ValueError(f"Invalid input for {case_id}: features={tuple(x.shape)} coords={tuple(coords.shape)}")
                with torch.inference_mode():
                    no_pathway_output = models["w/o Pathway"].trunk(
                        x, region_id, n_regions, centers, region_slide, local, want_heatmap=False,
                    )
                    no_pathway_logit = float(models["w/o Pathway"].head(no_pathway_output["embedding"]).reshape(-1)[0].item())
                    abmil_logit = float(models["ABMIL"](x).reshape(-1)[0].item())
                n_slides = int(next(row["n_slides"] for row in manifest_rows if row["case_id"] == case_id))
                for method, logit in (("w/o Pathway", no_pathway_logit), ("ABMIL", abmil_logit)):
                    probability = float(torch.sigmoid(torch.tensor(logit, dtype=torch.float64)).item())
                    if not np.isfinite(logit) or not np.isfinite(probability):
                        raise ValueError(f"Nonfinite prediction: {method}/{case_id}/fold{fold}")
                    fold_rows.append({
                        "case_id": case_id, "cohort": case["cohort"], "fold": fold, "method": method,
                        "n_slides": n_slides, "n_patches": int(x.shape[0]), "n_regions": int(n_regions),
                        "logit": logit, "probability": probability,
                    })
                del x, region_id, centers, region_slide, local, coords, no_pathway_output
                torch.cuda.empty_cache()
                if len(fold_rows) % 100 == 0:
                    print(json.dumps({"fold": fold, "fold_predictions_completed": len(fold_rows)}), flush=True)
            del models
            torch.cuda.empty_cache()
            print(json.dumps({"fold_complete": fold, "cases": len(run_cases)}), flush=True)

        fold_predictions = pd.DataFrame(fold_rows)
        expected_fold_rows = len(run_cases) * 5 * 2
        if len(fold_predictions) != expected_fold_rows or fold_predictions.duplicated(["case_id", "fold", "method"]).any():
            raise ValueError(f"Invalid fold prediction table: {len(fold_predictions)} expected {expected_fold_rows}")
        if set(fold_predictions["case_id"]) != {row["case_id"] for row in run_cases}:
            raise ValueError("Inference case set differs from the locked 165-case cohort")
        fold_predictions.to_csv(OUT_DIR / "fold_predictions.csv", index=False, float_format="%.12g")
        predictions = fold_predictions.groupby(["case_id", "cohort", "method"], as_index=False).agg(
            probability=("probability", "mean"), n_slides=("n_slides", "first"),
            n_patches=("n_patches", "first"), n_regions=("n_regions", "first"),
        )
        if len(predictions) != len(run_cases) * 2 or predictions.duplicated(["case_id", "method"]).any():
            raise ValueError("Patient-level predictions are incomplete or duplicated")
        predictions.to_csv(OUT_DIR / "predictions.csv", index=False, float_format="%.12g")
        elapsed = time.monotonic() - start
        peak = int(torch.cuda.max_memory_allocated(0))
        summary = {
            "status": "SURGEN_TWO_METHOD_ZERO_SHOT_INFERENCE_COMPLETE_NO_LABELS",
            "finished_utc": now(), "n_cases": len(run_cases),
            "cohort_counts": cohort_counts, "n_slides": sum(int(row["n_slides"]) for row in manifest_rows),
            "n_fold_prediction_rows": len(fold_predictions), "n_patient_method_predictions": len(predictions),
            "methods": ["w/o Pathway", "ABMIL"], "labels_loaded": False,
            "clinical_metrics_computed": False, "target_fitting_or_calibration": False,
            "target_threshold_selection": False, "elapsed_seconds": elapsed,
            "gpu_peak_memory_bytes": peak, "gpu_uuid": gpu_uuid,
            "feature_hashes": {"fold_predictions.csv": sha256(OUT_DIR / "fold_predictions.csv"),
                               "predictions.csv": sha256(OUT_DIR / "predictions.csv"),
                               "protocol.json": sha256(OUT_DIR / "protocol.json")},
            "model_checkpoint_hashes": model_hashes,
            "claim_boundary": "Frozen source-model predictions only; cohort-specific labels are not evaluated until the separate six-method evaluation stage.",
        }
        write_json(OUT_DIR / "summary.json", summary)
        pd.DataFrame([{
            "scope": "external metrics", "status": "not_computed",
            "reason": "Target labels remained unopened during inference; see the separate locked six-method evaluation output.",
        }]).to_csv(OUT_DIR / "metrics.csv", index=False)
        write_json(OUT_DIR / "run_status.json", {
            "status": summary["status"], "started_utc": started_utc,
            "finished_utc": summary["finished_utc"], "n_cases": len(run_cases),
            "n_fold_prediction_rows": len(fold_predictions),
            "n_patient_method_predictions": len(predictions), "completed_folds": 5,
            "labels_loaded": False, "clinical_metrics_computed": False,
            "target_fitting_or_calibration": False, "target_threshold_selection": False,
            "elapsed_seconds": elapsed, "gpu_peak_memory_bytes": peak, "gpu_uuid": gpu_uuid,
        })
        print(json.dumps({"status": summary["status"], "n_cases": len(run_cases),
                          "fold_rows": len(fold_predictions), "patient_predictions": len(predictions),
                          "elapsed_seconds": elapsed, "gpu_peak_memory_bytes": peak}, indent=2), flush=True)
    except Exception:
        write_json(OUT_DIR / "run_status.json", {
            "status": "FAILED_INFERENCE_NO_LABELS", "failed_utc": now(),
            "labels_loaded": False, "traceback": traceback.format_exc(),
        })
        raise


if __name__ == "__main__":
    main()
