#!/usr/bin/env python3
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
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(os.environ.get("DATA_ROOT", ".")) / "CRC"
REVISION = ROOT / "results/jbhi_major_revision_20261214"
REVISION_SCRIPTS = REVISION / "scripts"
FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
TRANSMIL_SHA256 = "e9570344106fb6db3be3134ea944269a849bde21b5b19d3418d451f2eb62c950"
for path in (ROOT, REVISION_SCRIPTS):
    sys.path.insert(0, str(path))

from gpu4_resource_gate import assert_gpu4_admission
import run_w3_1_external_inference as w31
from run_w3_4_full_label import TransMILTaskModel

PINNED_TRANSFER_VERIFIED = False


def verify_pinned_transfer(values: np.ndarray, device: torch.device) -> dict:
    global PINNED_TRANSFER_VERIFIED
    host = torch.from_numpy(np.asarray(values, dtype=np.float32))
    reference = host.to(device=device, dtype=torch.float32)
    accelerated = host.pin_memory().to(device=device, dtype=torch.float32, non_blocking=True)
    torch.cuda.synchronize(device)
    exact = torch.equal(reference, accelerated)
    del reference, accelerated, host
    if not exact:
        raise RuntimeError("Pinned/non-blocking transfer changed feature tensor values")
    PINNED_TRANSFER_VERIFIED = True
    return {"status": "PASS", "exact_tensor_equality": True,
            "n_elements": int(values.size), "dtype": "float32"}


def feature_tensor_to_device(values: np.ndarray, device: torch.device) -> torch.Tensor:
    host = torch.from_numpy(np.asarray(values, dtype=np.float32))
    if device.type == "cuda":
        if not PINNED_TRANSFER_VERIFIED:
            raise RuntimeError("Pinned-transfer equivalence must pass before CUDA feature copies")
        return host.pin_memory().to(device=device, dtype=torch.float32, non_blocking=True)
    return host.to(device=device, dtype=torch.float32)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def build_inputs(seed: int) -> tuple[dict, dict]:
    result = {}
    for cohort in ("CPTAC-COAD", "PAIP-2020"):
        cases, cache, manifest, hashes, contracts = w31.build_external_cache(cohort, seed)
        expected = 106 if cohort == "CPTAC-COAD" else 47
        if len(cases) != expected or len(set(cases)) != expected:
            raise RuntimeError(f"Unexpected {cohort} case coverage: {len(cases)}")
        if cohort == "CPTAC-COAD" and int(manifest.n_slides.sum()) != 223:
            raise RuntimeError("Unexpected CPTAC slide count")
        result[cohort] = {"cases": cases, "cache": cache, "manifest": manifest,
                          "feature_hashes": hashes, "contracts": contracts}
    report = {
        "status": "PASS", "target_labels_read": False,
        "cohorts": {
            name: {"n_cases": len(obj["cases"]),
                   "n_slides": int(obj["manifest"].n_slides.sum()) if name == "CPTAC-COAD" else len(obj["cases"]),
                   "n_feature_files": len(obj["feature_hashes"]),
                   "feature_hashes_sha256": hashlib.sha256(json.dumps(obj["feature_hashes"], sort_keys=True).encode()).hexdigest(),
                   "manifest_columns": list(obj["manifest"].columns),
                   "contract_count": len(obj["contracts"])}
            for name, obj in result.items()
        },
        "label_access": "No target MSI/TMB labels or label tables are opened by this inference script.",
    }
    return result, report


def load_model(source_root: Path, task: str, fold: int, device: torch.device):
    checkpoint = source_root / "fold_checkpoints" / f"{task}_fold{fold}.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("method") != "TransMIL" or payload.get("task") != task or int(payload.get("fold", -1)) != fold:
        raise RuntimeError(f"Source checkpoint contract mismatch: {checkpoint}")
    if payload.get("outer_fold_sha256") != FOLD_SHA256 or payload.get("transmil_source_sha256") != TRANSMIL_SHA256:
        raise RuntimeError(f"Source checkpoint provenance mismatch: {checkpoint}")
    model = TransMILTaskModel().to(device)
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    return model, payload, sha256(checkpoint)


@torch.no_grad()
def infer_one(model, cache, case: str, device: torch.device) -> float:
    value = cache.get(case)[0]
    tensor = feature_tensor_to_device(value, device)
    return float(model.forward_bag(tensor).detach().cpu())


def run_inference(args, inputs: dict, report: dict, device: torch.device) -> None:
    out = Path(args.out_root)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty output: {out}")
    source_root = Path(args.source_root)
    status_path = source_root / "run_status.json"
    if not status_path.is_file():
        raise RuntimeError("TransMIL source training has no run_status.json")
    source_status = json.loads(status_path.read_text())
    if source_status.get("status") != "completed":
        raise RuntimeError("TransMIL TCGA source training is not marked completed")
    source_protocol_path = source_root / "protocol.json"
    source_protocol = json.loads(source_protocol_path.read_text())
    if source_protocol.get("outer_fold_sha256") != FOLD_SHA256 or source_protocol.get("transmil_source_sha256") != TRANSMIL_SHA256:
        raise RuntimeError("TransMIL source protocol mismatch")
    if source_status.get("protocol_id") != source_protocol.get("protocol_id"):
        raise RuntimeError("TransMIL source status/protocol linkage mismatch")
    independent_audit_path = source_root / "independent_audit.json"
    if not independent_audit_path.is_file() or json.loads(independent_audit_path.read_text()).get("status") != "PASS":
        raise RuntimeError("Require a passing independent TransMIL TCGA audit before external inference")

    out.mkdir(parents=True, exist_ok=True)
    protocol = {
        "experiment": "W3-5 TransMIL source-only external inference",
        "source_root": str(source_root), "source_protocol_sha256": sha256(source_protocol_path),
        "outer_fold_sha256": FOLD_SHA256, "transmil_source_sha256": TRANSMIL_SHA256,
        "cohorts": {"CPTAC-COAD": ["msi_mantis", "tmb_continuous"], "PAIP-2020": ["msi_mantis"]},
        "prediction_aggregation": "Arithmetic mean of the five frozen source-fold probabilities or log1p(TMB) predictions per case.",
        "target_fit": False, "target_finetuning": False, "target_calibration": False,
        "target_threshold_selection": False, "target_labels_read": False,
        "target_feature_manifest_contracts": report["cohorts"],
        "seed": args.seed,
    }
    protocol["protocol_id"] = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    write_json(out / "protocol.json", protocol)
    write_json(out / "run_status.json", {"status": "running", "protocol_id": protocol["protocol_id"],
                                         "target_labels_read": False, "started_at_unix": time.time()})
    fold_rows, mean_rows, feature_rows, completed = [], [], [], []
    model_hashes = {}
    try:
        for cohort, cohort_data in inputs.items():
            cases, cache, manifest = cohort_data["cases"], cohort_data["cache"], cohort_data["manifest"]
            feature_rows.append(manifest.assign(cohort=cohort))
            tasks = ("msi_mantis", "tmb_continuous") if cohort == "CPTAC-COAD" else ("msi_mantis",)
            for task in tasks:
                for fold in range(5):
                    model, checkpoint, checkpoint_hash = load_model(source_root, task, fold, device)
                    model_hashes[str(source_root / "fold_checkpoints" / f"{task}_fold{fold}.pt")] = checkpoint_hash
                    rows = []
                    for case in cases:
                        raw = infer_one(model, cache, str(case), device)
                        if task == "msi_mantis":
                            prediction = float(1.0 / (1.0 + np.exp(-np.clip(raw, -60, 60))))
                            scale = "probability"
                        else:
                            prediction = float(raw * float(checkpoint["target_scale"]) + float(checkpoint["target_center"]))
                            scale = "log1p(TMB)"
                        row = {"cohort": cohort, "task": task, "fold": fold,
                               "case_id": str(case), "prediction": prediction, "scale": scale,
                               "source_checkpoint_sha256": checkpoint_hash}
                        rows.append(row)
                    fold_rows.extend(rows)
                    del model
                    torch.cuda.empty_cache()
                fold_frame = pd.DataFrame([r for r in fold_rows if r["cohort"] == cohort and r["task"] == task])
                aggregate = fold_frame.groupby(["cohort", "task", "case_id", "scale"], as_index=False).agg(
                    prediction=("prediction", "mean"), n_source_folds=("fold", "nunique"))
                if len(aggregate) != len(cases) or not (aggregate.n_source_folds == 5).all():
                    raise RuntimeError(f"Incomplete source-fold aggregation: {cohort}/{task}")
                mean_rows.extend(aggregate.to_dict(orient="records"))
                completed.append(f"{cohort}/{task}")
                write_csv(out / "fold_predictions.csv", pd.DataFrame(fold_rows))
                write_csv(out / "predictions.csv", pd.DataFrame(mean_rows))
                write_csv(out / "feature_manifest.csv", pd.concat(feature_rows, ignore_index=True, sort=False))
                write_json(out / "run_status.json", {"status": "running", "protocol_id": protocol["protocol_id"],
                                                      "target_labels_read": False,
                                                      "completed": list(completed),
                                                      "updated_at_unix": time.time()})
        fold_frame = pd.DataFrame(fold_rows)
        mean_frame = pd.DataFrame(mean_rows)
        feature_frame = pd.concat(feature_rows, ignore_index=True, sort=False)
        write_csv(out / "fold_predictions.csv", fold_frame)
        write_csv(out / "predictions.csv", mean_frame)
        write_csv(out / "feature_manifest.csv", feature_frame)
        summary = {"status": "W3_5_TRANSMIL_EXTERNAL_LABEL_FREE_INFERENCE_COMPLETE",
                   "n_fold_predictions": len(fold_frame), "n_patient_predictions": len(mean_frame),
                   "n_feature_manifest_rows": len(feature_frame), "target_labels_read": False,
                   "source_checkpoint_sha256": model_hashes,
                   "output_sha256": {name: sha256(out / name) for name in
                                     ("protocol.json", "feature_manifest.csv", "fold_predictions.csv", "predictions.csv")}}
        write_json(out / "summary.json", summary)
        write_json(out / "run_status.json", {"status": summary["status"], "protocol_id": protocol["protocol_id"],
                                              "target_labels_read": False, "completed_at_unix": time.time(),
                                              "n_fold_predictions": len(fold_frame),
                                              "n_patient_predictions": len(mean_frame)})
        hashes = {str(p.relative_to(out)): sha256(p) for p in sorted(out.rglob("*"))
                  if p.is_file() and p.name not in {"integrity_audit.json"}}
        write_json(out / "integrity_audit.json", {"status": "CREATED", "n_files": len(hashes), "file_sha256": hashes})
        print(json.dumps(summary, indent=2), flush=True)
    except Exception as exc:
        write_json(out / "run_status.json", {"status": "failed", "protocol_id": protocol["protocol_id"],
                                              "target_labels_read": False, "failed_at_unix": time.time(),
                                              "error": repr(exc)})
        raise


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source-root", required=True)
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--seed", type=int, default=20260715)
    ap.add_argument("--preflight", action="store_true")
    args = ap.parse_args()
    inputs, report = build_inputs(args.seed)
    if args.preflight:
        print(json.dumps(report, indent=2), flush=True)
        return
    assert_gpu4_admission("GPU-d7b6159f-317b-3293-0ae7-f0b131e28f9a")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "4":
        raise RuntimeError("Refusing inference unless CUDA_VISIBLE_DEVICES=4")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.set_num_threads(4)
    device = torch.device("cuda:0")
    if "RTX A6000" not in torch.cuda.get_device_name(device):
        raise RuntimeError(f"Unexpected GPU visible at cuda:0: {torch.cuda.get_device_name(device)}")
    probe = inputs["CPTAC-COAD"]["cache"].get(inputs["CPTAC-COAD"]["cases"][0])[0]
    report["feature_transfer"] = {
        **verify_pinned_transfer(probe, device),
        "path": "pinned host memory with non_blocking H2D; exact-value check precedes inference",
    }
    del probe
    torch.cuda.empty_cache()
    run_inference(args, inputs, report, device)


if __name__ == "__main__":
    main()
