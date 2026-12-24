#!/usr/bin/env python3
"""Run one W4-1 seed/method over all locked folds with cached region coordinates."""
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
from pathlib import Path

ROOT = Path(os.environ.get("DATA_ROOT", ".")) / "CRC"
REVISION = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "projects/02_tcga_multimodal_mol_guided"
SCRIPTS = PROJECT / "scripts/jbhi_resubmission"
OFFICIAL = PROJECT / "external_baselines/TANGLE_official_266a756"
GPU_UUID = "GPU-d7b6159f-317b-3293-0ae7-f0b131e28f9a"
FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
TASKS = ("msi_mantis", "tmb_continuous")
METHODS = {
    "r2p_mil": ("foldlocal", "r2p", "full"),
    "w_o_pathway": ("foldlocal", "r2p", "no_pathway"),
    "tangle": ("foldlocal", "tangle_official", None),
    "abmil": ("foldlocal", "abmil", None),
    "wsi_only": ("wsi_only", "wsi_only", None),
}
PINNED_TRANSFER_VERIFIED = False
sys.path[:0] = [str(REVISION / "scripts"), str(ROOT), str(PROJECT / "scripts"),
                str(SCRIPTS), str(OFFICIAL)]
import torch  # noqa: E402
import pandas as pd  # noqa: E402
import train_region_molecular_guided as regional  # noqa: E402
import train_foldlocal_jbhi_models as foldlocal  # noqa: E402
import train_jbhi_wsi_only as wsi_only  # noqa: E402
from gpu4_resource_gate import assert_gpu4_admission  # noqa: E402


def verify_pinned_transfer(device) -> dict:
    global PINNED_TRANSFER_VERIFIED
    host = torch.arange(1024 * 1536, dtype=torch.float32).reshape(1024, 1536)
    reference = host.to(device=device, dtype=torch.float32)
    accelerated = host.pin_memory().to(device=device, dtype=torch.float32, non_blocking=True)
    torch.cuda.synchronize(device)
    exact = torch.equal(reference, accelerated)
    del reference, accelerated, host
    if not exact:
        raise RuntimeError("Pinned/non-blocking transfer changed feature tensor values")
    PINNED_TRANSFER_VERIFIED = True
    return {"status": "PASS", "exact_tensor_equality": True,
            "probe_shape": [1024, 1536], "dtype": "float32"}


def feature_tensor_to_device(values, device):
    host = torch.from_numpy(values)
    if device.type == "cuda":
        if not PINNED_TRANSFER_VERIFIED:
            raise RuntimeError("Pinned-transfer equivalence must pass before CUDA feature copies")
        return host.pin_memory().to(device=device, non_blocking=True)
    return host.to(device=device)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def prepare_case_region_cached(cache, case_id: str, grid_size: float, device,
                               resample: bool | None = None):
    if not hasattr(cache, "_local_grid_cache"):
        cache._local_grid_cache = {}
    x_np, coords_np, slide_np, pw_np = cache.get(case_id, resample=resample)
    region_id_np, n_regions, centers_np, region_slide_np = cache.get_regions(
        case_id, grid_size, resample=resample, coords=coords_np, slide_id=slide_np
    )
    if resample is None:
        resample = cache.resample_each_epoch
    key = (case_id, float(grid_size))
    if not resample and key in cache._local_grid_cache:
        local_np = cache._local_grid_cache[key]
    else:
        local_np = regional.local_grid_coords_by_slide(coords_np, slide_np, grid_size)
        if not resample:
            cache._local_grid_cache[key] = local_np
    return (feature_tensor_to_device(x_np, device), torch.from_numpy(region_id_np).to(device),
            n_regions, torch.from_numpy(centers_np).to(device),
            torch.from_numpy(region_slide_np).to(device), torch.from_numpy(local_np).to(device),
            coords_np, torch.from_numpy(pw_np).to(device) if pw_np is not None else None)


def execute_fold(method_name: str, fold: int, seed: int, fold_out: Path) -> dict:
    trainer_kind, trainer_method, variant = METHODS[method_name]
    trainer = wsi_only if trainer_kind == "wsi_only" else foldlocal
    args = ["--method", trainer_method, "--fold", str(fold), "--out_dir", str(fold_out),
            "--tasks", *TASKS, "--seed", str(seed)]
    if variant is not None:
        args += ["--r2p_variant", variant]
    old_argv = sys.argv
    sys.argv = [str(Path(trainer.__file__)), *args]
    try:
        trainer.main()
    finally:
        sys.argv = old_argv
    status_path = fold_out / f"status_fold{fold}.json"
    status = json.loads(status_path.read_text(encoding="utf-8"))
    if status.get("status") != "completed":
        raise RuntimeError(f"Fold runner did not complete: {method_name}/fold{fold}: {status}")
    return status


def collect_outputs(root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    predictions, metrics = [], []
    for fold in range(5):
        fold_out = root / f"fold{fold}"
        for task in TASKS:
            pred = pd.read_csv(fold_out / "fold_outputs" / f"{task}_fold{fold}_predictions.csv")
            metric = pd.read_csv(fold_out / "fold_outputs" / f"{task}_fold{fold}_metrics.csv")
            predictions.append(pred)
            metrics.append(metric)
    return pd.concat(predictions, ignore_index=True), pd.concat(metrics, ignore_index=True)


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=sorted(METHODS), required=True)
    parser.add_argument("--seed", type=int, choices=(20260716, 20260717), required=True)
    parser.add_argument("--out-root", type=Path, required=True)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "4":
        raise RuntimeError("W4-1 is restricted to CUDA_VISIBLE_DEVICES=4")
    assert_gpu4_admission(GPU_UUID)
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    if "RTX A6000" not in torch.cuda.get_device_name(0):
        raise RuntimeError("Visible device is not the approved RTX A6000")
    transfer_check = verify_pinned_transfer(torch.device("cuda:0"))
    torch.cuda.empty_cache()
    if args.out_root.exists() and any(args.out_root.iterdir()):
        raise FileExistsError(f"Refusing to overwrite W4-1 output: {args.out_root}")
    args.out_root.mkdir(parents=True, exist_ok=True)
    regional.prepare_case_region = prepare_case_region_cached
    foldlocal.regional.prepare_case_region = prepare_case_region_cached
    wsi_only.regional.prepare_case_region = prepare_case_region_cached
    implementation = {
        "foldlocal_trainer_sha256": sha256(Path(foldlocal.__file__)),
        "wsi_only_trainer_sha256": sha256(Path(wsi_only.__file__)),
        "region_model_sha256": sha256(Path(regional.__file__)),
        "coordinate_cache_adapter_sha256": sha256(Path(__file__)),
        "cached_value": "local_grid_coords_by_slide keyed by (case_id, grid_size); cache is disabled when patches resample",
        "math_or_randomness_changed": False,
    }
    protocol = {
        "experiment": "W4-1 independent seed stability on matched paired TCGA folds",
        "method": args.method, "seed": args.seed, "outer_fold_sha256": FOLD_SHA256,
        "tasks": list(TASKS), "folds": list(range(5)),
        "training_entrypoint": METHODS[args.method], "implementation": implementation,
        "compute_device": {"physical_gpu": 4, "name": torch.cuda.get_device_name(0)},
        "cpu_threads": torch.get_num_threads(),
        "coordinate_acceleration": "memoize deterministic local region-grid coordinates per patient and grid; no forward/loss/RNG changes",
        "feature_transfer": {**transfer_check,
                             "path": "pinned host memory with non_blocking H2D; exact-value check precedes training"},
    }
    write_json(args.out_root / "protocol.json", protocol)
    status = {"status": "running", "method": args.method, "seed": args.seed,
              "completed_folds": [], "started_at_unix": time.time()}
    write_json(args.out_root / "run_status.json", status)
    costs = []
    try:
        for fold in range(5):
            fold_out = args.out_root / f"fold{fold}"
            start = time.monotonic()
            torch.cuda.reset_peak_memory_stats(0)
            fold_status = execute_fold(args.method, fold, args.seed, fold_out)
            costs.append({"method": args.method, "seed": args.seed, "fold": fold,
                          "elapsed_seconds": time.monotonic() - start,
                          "peak_gpu_allocated_bytes": int(torch.cuda.max_memory_allocated(0)),
                          "fold_status": fold_status.get("status")})
            status["completed_folds"].append(fold)
            status["updated_at_unix"] = time.time()
            write_json(args.out_root / "run_status.json", status)
            pd.DataFrame(costs).to_csv(args.out_root / "compute_costs.csv", index=False)
        pred, metric = collect_outputs(args.out_root)
        pred.to_csv(args.out_root / "predictions.csv", index=False, float_format="%.12g")
        metric.to_csv(args.out_root / "metrics.csv", index=False, float_format="%.12g")
        summary = []
        for (task, metric_name), frame in metric.groupby(["task", "metric"], dropna=False):
            values = pd.to_numeric(frame["value"], errors="coerce").dropna().to_numpy(float)
            summary.append({"task": task, "metric": metric_name, "n_folds": len(values),
                            "fold_mean": float(values.mean()),
                            "fold_sd": float(values.std(ddof=1)) if len(values) > 1 else None})
        write_json(args.out_root / "summary.json", {"method": args.method, "seed": args.seed,
                                                       "n_prediction_rows": len(pred),
                                                       "n_metric_rows": len(metric),
                                                       "fold_averaged": summary})
        files = {str(p.relative_to(args.out_root)): sha256(p)
                 for p in sorted(args.out_root.rglob("*"))
                 if p.is_file() and p.name != "integrity_audit.json"}
        write_json(args.out_root / "integrity_audit.json", {"status": "CREATED",
                                                               "file_sha256": files,
                                                               "n_files": len(files)})
        status.update({"status": "completed", "completed_at_unix": time.time(),
                       "n_prediction_rows": len(pred), "n_metric_rows": len(metric)})
        write_json(args.out_root / "run_status.json", status)
    except Exception as exc:
        status.update({"status": "failed", "failed_at_unix": time.time(),
                       "error": repr(exc)})
        write_json(args.out_root / "run_status.json", status)
        raise


if __name__ == "__main__":
    main()
