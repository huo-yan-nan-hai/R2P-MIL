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
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score
from torch import nn

ROOT = Path(os.environ.get("DATA_ROOT", ".")) / "CRC"
PROJECT = ROOT / "projects/02_tcga_multimodal_mol_guided"
REVISION = ROOT / "results/jbhi_major_revision_20261214"
REVISION_SCRIPTS = REVISION / "scripts"
FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
TRANSMIL_SHA256 = "e9570344106fb6db3be3134ea944269a849bde21b5b19d3418d451f2eb62c950"
TASKS = ("msi_mantis", "tmb_continuous", "mutation_apc", "mutation_braf",
         "mutation_kras", "mutation_pik3ca", "mutation_smad4", "mutation_tp53")
PINNED_TRANSFER_VERIFIED = False

for path in (ROOT, PROJECT / "scripts", PROJECT / "scripts/jbhi_resubmission",
             REVISION_SCRIPTS, PROJECT / "external_baselines/TANGLE_official_266a756"):
    sys.path.insert(0, str(path))

from gpu4_resource_gate import assert_gpu4_admission
import eval_downstream_transfer_strict_kfold as strict_eval
import finetune_molecular_guided_tmb_continuous as continuous
import train_foldlocal_jbhi_models as base
import train_tcga_downstream_baselines as baselines
import run_w3_1_crossed_arch_schedule as w3
from run_w3_4_full_label import TransMILTaskModel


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


def task_label_series(master: pd.DataFrame, task: str) -> pd.Series:
    if task == "tmb_continuous":
        raw = pd.to_numeric(master[continuous.TARGET_COL], errors="coerce")
        if (raw.dropna() < 0).any():
            raise ValueError("Negative continuous TMB value")
        return np.log1p(raw)
    return pd.to_numeric(master[strict_eval.BINARY_TASKS[task]], errors="coerce")


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    folds, fold_manifest, _, _, wsi_manifest, master = w3.load_fold_inputs(0)
    source = PROJECT / "external_baselines/TANGLE_official_266a756/core/models/transmil.py"
    if sha256(source) != TRANSMIL_SHA256:
        raise RuntimeError("TransMIL source file hash mismatch")
    if len(wsi_manifest) != 344 or wsi_manifest.case_id.duplicated().any():
        raise RuntimeError("Unexpected locked UNI2-h feature manifest coverage")
    for row in wsi_manifest.itertuples(index=False):
        paths = [p for p in str(row.uni2h_feature_h5s).split(";") if p]
        if not paths or not all(Path(p).is_file() for p in paths):
            raise FileNotFoundError(f"Missing paired UNI2-h file: {row.case_id}")
    coverage = {}
    for task in TASKS:
        labels = task_label_series(master, task)
        per_fold = []
        for fold in range(5):
            test = folds.loc[folds.fold.astype(int) == fold, "case_id"].astype(str).tolist()
            test = [cid for cid in test if cid in labels.index and pd.notna(labels.loc[cid])]
            train = [cid for cid in folds.loc[folds.fold.astype(int) != fold, "case_id"].astype(str)
                     if cid in labels.index and pd.notna(labels.loc[cid])]
            rec = {"fold": fold, "n_train": len(train), "n_test": len(test),
                   "test_ids_sha256": hashlib.sha256("\n".join(sorted(test)).encode()).hexdigest()}
            if task != "tmb_continuous":
                y = labels.loc[test].astype(int)
                rec.update({"n_test_positive": int((y == 1).sum()), "n_test_negative": int((y == 0).sum()),
                            "test_has_both_classes": bool(y.nunique() == 2)})
            per_fold.append(rec)
        coverage[task] = per_fold
    report = {
        "status": "PASS", "fold_sha256": FOLD_SHA256,
        "transmil_source_sha256": TRANSMIL_SHA256,
        "n_locked_paired_cases": len(folds), "n_paired_feature_manifest_cases": len(wsi_manifest),
        "fold_local_rna_manifest_sha256": sha256(ROOT / "results/jbhi_resubmission/fold_local_rna/fold0/manifest.json"),
        "task_fold_coverage": coverage,
        "selection": "15% inner validation split; AUROC for binary tasks, Spearman on log1p(TMB) for continuous TMB.",
    }
    return folds, wsi_manifest, master, report


@torch.no_grad()
def predict(model, features, cases: list[str], device: torch.device) -> np.ndarray:
    model.eval()
    values = []
    for case in cases:
        x = feature_tensor_to_device(features.get(case), device)
        values.append(float(model.forward_bag(x).detach().cpu()))
    return np.asarray(values, dtype=float)


def fit_one(task: str, fold: int, folds: pd.DataFrame, manifest: pd.DataFrame,
            master: pd.DataFrame, args, device: torch.device, out: Path):
    regression = task == "tmb_continuous"
    labels = task_label_series(master, task)
    labels.index = labels.index.astype(str)
    test_all = folds.loc[folds.fold.astype(int) == fold, "case_id"].astype(str).tolist()
    heldout = [cid for cid in test_all if cid in labels.index and pd.notna(labels.loc[cid])]
    outer_train = [cid for cid in folds.loc[folds.fold.astype(int) != fold, "case_id"].astype(str)
                   if cid in labels.index and pd.notna(labels.loc[cid])]
    if regression:
        train, val = base.continuous.split_regression_val(outer_train, labels, 0.15, args.seed + 701 * fold)
    else:
        train, val = baselines.split_inner_train_val(outer_train, labels, 0.15, args.seed + 1009 * fold)
    if set(train) & set(val) or (set(train) | set(val)) & set(heldout):
        raise RuntimeError(f"Patient split overlap: {task}/fold{fold}")

    seed = args.seed + 100003 * fold + 7919 * TASKS.index(task)
    base.molecular.set_seed(seed)
    torch.cuda.reset_peak_memory_stats(device)
    training_started = time.monotonic()
    model = TransMILTaskModel().to(device)
    parameter_count = int(sum(p.numel() for p in model.parameters()))
    features = base.PatientFeatures(manifest)
    y_train = labels.loc[train].to_numpy(np.float32)
    y_val = labels.loc[val].to_numpy(float)
    y_test = labels.loc[heldout].to_numpy(float)
    center = float(y_train.mean()) if regression else 0.0
    scale = float(y_train.std()) if regression else 1.0
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    target_train = (y_train - center) / scale if regression else y_train
    if regression:
        loss_fn = nn.MSELoss()
    else:
        pos, neg = max(1, int(y_train.sum())), max(1, len(y_train) - int(y_train.sum()))
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg / pos, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    torch.cuda.reset_peak_memory_stats(device)
    training_started = time.monotonic()
    rng = np.random.default_rng(seed + 10007 * fold)
    order = np.arange(len(train))
    best_score, best_epoch, best_state, bad = -float("inf"), 0, None, 0
    history = []
    for epoch in range(1, args.epochs + 1):
        tick = time.monotonic()
        model.train()
        rng.shuffle(order)
        losses = []
        for start in range(0, len(order), args.batch_size):
            take = order[start:start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            for idx in take:
                case = train[int(idx)]
                x = feature_tensor_to_device(features.get(case), device)
                logit = model.forward_bag(x).reshape(1)
                target = torch.tensor([target_train[int(idx)]], dtype=torch.float32, device=device)
                loss = loss_fn(logit, target)
                (loss / len(take)).backward()
                losses.append(float(loss.detach().cpu()))
            optimizer.step()
        val_raw = predict(model, features, val, device)
        val_pred = val_raw * scale + center if regression else val_raw
        if regression:
            score = float(spearmanr(y_val, val_pred)[0])
        elif pd.Series(y_val).nunique() == 2:
            score = float(roc_auc_score(y_val, val_pred))
        else:
            raise RuntimeError(f"Inner-validation split lacks both classes: {task}/fold{fold}")
        if not np.isfinite(score):
            raise RuntimeError(f"Non-finite validation score: {task}/fold{fold}")
        if score > best_score + 1e-4:
            best_score, best_epoch, bad = score, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
        history.append({"task": task, "fold": fold, "epoch": epoch,
                        "train_loss": float(np.mean(losses)), "validation_score": score,
                        "best_validation_score": best_score, "best_epoch": best_epoch,
                        "elapsed_seconds": time.monotonic() - tick})
        print(f"W3-5 TransMIL {task} fold={fold} epoch={epoch}/{args.epochs} "
              f"val={score:.5f} best={best_score:.5f}@{best_epoch} bad={bad}/{args.patience}", flush=True)
        if bad >= args.patience:
            break
    if best_state is None:
        raise RuntimeError(f"No validation-selected TransMIL checkpoint: {task}/fold{fold}")
    model.load_state_dict(best_state, strict=True)
    pred_raw = predict(model, features, heldout, device)
    if regression:
        prediction = pred_raw * scale + center
        metric_values = {
            "pearson": float(pearsonr(y_test, prediction)[0]),
            "spearman": float(spearmanr(y_test, prediction)[0]),
            "rmse_log1p": float(np.sqrt(np.mean((y_test - prediction) ** 2))),
        }
        pred = pd.DataFrame({"method": "TransMIL", "task": task, "fold": fold,
                             "case_id": heldout, "truth": y_test, "prediction": prediction,
                             "truth_raw": np.expm1(y_test), "prediction_raw": np.expm1(prediction),
                             "scale": "log1p(TMB)"})
    else:
        probability = 1.0 / (1.0 + np.exp(-np.clip(pred_raw, -60, 60)))
        metric_values = {"auroc": float(roc_auc_score(y_test, probability)) if len(np.unique(y_test)) == 2 else None}
        pred = pd.DataFrame({"method": "TransMIL", "task": task, "fold": fold,
                             "case_id": heldout, "truth": y_test.astype(int),
                             "prediction": probability, "scale": "probability"})
    metric_rows = [{"method": "TransMIL", "task": task, "fold": fold, "metric": metric,
                    "value": value, "n_train": len(train), "n_validation": len(val),
                    "n_test": len(heldout), "n_test_positive": int(y_test.sum()) if not regression else None,
                    "best_epoch": best_epoch, "best_validation_score": best_score,
                    "elapsed_seconds": time.monotonic() - training_started,
                    "peak_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
                    "parameter_count": parameter_count}
                   for metric, value in metric_values.items()]
    checkpoint = out / "fold_checkpoints" / f"{task}_fold{fold}.pt"
    w3.save_checkpoint({"state_dict": best_state, "method": "TransMIL", "task": task,
                        "fold": fold, "seed": seed, "outer_fold_sha256": FOLD_SHA256,
                        "train_cases": train, "validation_cases": val, "test_cases": heldout,
                        "best_epoch": best_epoch, "best_validation_score": best_score,
                        "target_center": center, "target_scale": scale,
                        "transmil_source_sha256": TRANSMIL_SHA256}, checkpoint)
    write_csv(out / "fold_outputs" / f"{task}_fold{fold}_history.csv", pd.DataFrame(history))
    features.cache.clear()
    del model, features, optimizer
    torch.cuda.empty_cache()
    return metric_rows, pred


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=20260715)
    ap.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    folds, manifest, master, report = load_data()
    if args.preflight:
        print(json.dumps(report, indent=2), flush=True)
        return
    assert_gpu4_admission("GPU-d7b6159f-317b-3293-0ae7-f0b131e28f9a")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "4":
        raise RuntimeError("Refusing training unless CUDA_VISIBLE_DEVICES=4")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    torch.set_num_threads(4)
    device = torch.device("cuda:0")
    if "RTX A6000" not in torch.cuda.get_device_name(device):
        raise RuntimeError(f"Unexpected GPU visible at cuda:0: {torch.cuda.get_device_name(device)}")
    probe_case = str(folds.case_id.astype(str).iloc[0])
    probe_features = base.PatientFeatures(manifest).get(probe_case)
    transfer_check = verify_pinned_transfer(probe_features, device)
    del probe_features
    torch.cuda.empty_cache()
    if args.smoke:
        _, fold_manifest, _, _, manifest, _ = w3.load_fold_inputs(0)
        case = str(fold_manifest["train_cases"][0])
        model = TransMILTaskModel().to(device)
        features = base.PatientFeatures(manifest)
        x = feature_tensor_to_device(features.get(case), device)
        torch.cuda.reset_peak_memory_stats(device)
        output = model.forward_bag(x)
        output.square().backward()
        has_gradient = any(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in model.parameters())
        if output.numel() != 1 or not bool(torch.isfinite(output)) or not has_gradient:
            raise RuntimeError("TransMIL forward/backward smoke failed")
        print(json.dumps({"status": "PASS", "mode": "smoke_only_no_metrics",
                          "case_id": case, "finite_output": True, "finite_gradient": True,
                          "peak_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
                          "transmil_source_sha256": TRANSMIL_SHA256}, indent=2), flush=True)
        return

    out = Path(args.out_root)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty W3-5 output: {out}")
    out.mkdir(parents=True, exist_ok=True)
    protocol = {
        "experiment": "W3-5 TransMIL supervised comparator on locked paired TCGA folds",
        "method": "TransMIL", "outer_fold_sha256": FOLD_SHA256,
        "transmil_source_sha256": TRANSMIL_SHA256, "transmil_source_has_git_metadata": False,
        "tasks": args.tasks, "seed": args.seed,
        "architecture": {"input_dim": 1536, "hidden_dim": 512, "heads": 8,
                         "num_landmarks": 32, "dropout": 0.25},
        "optimization": {"max_epochs": args.epochs, "batch_size_patients": args.batch_size,
                          "optimizer": "AdamW", "lr": args.lr, "weight_decay": args.weight_decay,
                          "inner_validation_fraction": 0.15, "patience": args.patience,
                          "selection": "AUROC for binary tasks; Spearman for log1p(TMB)"},
        "source_only_external": True,
        "target_cohort_fit_calibration_or_selection": False,
        "feature_transfer": {**transfer_check,
                             "path": "pinned host memory with non_blocking H2D; exact-value check precedes training"},
        "data_contract": report,
    }
    protocol["protocol_id"] = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    write_json(out / "protocol.json", protocol)
    status = {"status": "running", "protocol_id": protocol["protocol_id"], "completed": [],
              "started_at_unix": time.time()}
    write_json(out / "run_status.json", status)
    metric_rows, prediction_frames = [], []
    try:
        for task in args.tasks:
            for fold in range(5):
                new_metrics, prediction = fit_one(task, fold, folds, manifest, master,
                                                  args, device, out)
                metric_rows.extend(new_metrics)
                prediction_frames.append(prediction)
                write_csv(out / "metrics.csv", pd.DataFrame(metric_rows))
                write_csv(out / "predictions.csv", pd.concat(prediction_frames, ignore_index=True))
                status["completed"].append({"task": task, "fold": fold})
                status["updated_at_unix"] = time.time()
                write_json(out / "run_status.json", status)
        metrics = pd.DataFrame(metric_rows)
        predictions = pd.concat(prediction_frames, ignore_index=True)
        summary = []
        for (task, metric), frame in metrics.groupby(["task", "metric"], dropna=False):
            values = pd.to_numeric(frame["value"], errors="coerce").dropna().to_numpy(float)
            summary.append({"task": task, "metric": metric, "n_valid_folds": len(values),
                            "fold_mean": float(values.mean()) if len(values) else None,
                            "fold_sd": float(values.std(ddof=1)) if len(values) > 1 else None})
        write_json(out / "summary.json", {"method": "TransMIL", "fold_averaged": summary,
                                          "n_prediction_rows": len(predictions),
                                          "n_metric_rows": len(metrics)})
        status.update({"status": "completed", "completed_at_unix": time.time(),
                       "n_prediction_rows": len(predictions), "n_metric_rows": len(metrics)})
        write_json(out / "run_status.json", status)
        hashes = {str(p.relative_to(out)): sha256(p) for p in sorted(out.rglob("*"))
                  if p.is_file() and p.name != "integrity_audit.json"}
        write_json(out / "integrity_audit.json", {"status": "CREATED", "file_sha256": hashes,
                                                   "n_files": len(hashes)})
        print(json.dumps({"status": "completed", "summary": summary}, indent=2), flush=True)
    except Exception as exc:
        status.update({"status": "failed", "failed_at_unix": time.time(), "error": repr(exc),
                       "traceback": traceback.format_exc()})
        write_json(out / "run_status.json", status)
        raise


if __name__ == "__main__":
    main()
