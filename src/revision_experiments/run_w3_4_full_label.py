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
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score
from torch import nn

ROOT = Path(os.environ.get("DATA_ROOT", ".")) / "CRC"
PROJECT = ROOT / "projects/02_tcga_multimodal_mol_guided"
STEP1 = ROOT / "data/tcga_crc_multimodal_step1_20260707"
STEP2 = ROOT / "data/tcga_crc_multimodal_step2_20260717_hallmark20_hvg_exclude_bad25"
REVISION = ROOT / "results/jbhi_major_revision_20261214"
REVISION_SCRIPTS = REVISION / "scripts"
FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
MISSING_SLIDES = ROOT / "lists/tcga_crc_missing25_slides_mpp02325_20260707.csv"
PRETRAIN_ROOT = ROOT / "results/jbhi_resubmission/r2p_foldlocal/pretraining"
TRANSMIL_SOURCE = PROJECT / "external_baselines/TANGLE_official_266a756/core/models/transmil.py"
TRANSMIL_SOURCE_SHA256 = "e9570344106fb6db3be3134ea944269a849bde21b5b19d3418d451f2eb62c950"
ARMS = ("wsi_only", "abmil", "transmil", "r2p_pretrained")

for path in (ROOT, PROJECT / "scripts", PROJECT / "scripts/jbhi_resubmission", REVISION_SCRIPTS,
             PROJECT / "external_baselines/TANGLE_official_266a756"):
    sys.path.insert(0, str(path))

from gpu4_resource_gate import assert_gpu4_admission
import eval_downstream_transfer_strict_kfold as strict_eval
import finetune_molecular_guided_tmb_continuous as continuous
import finetune_region_molecular_guided_downstream as downstream
import train_foldlocal_jbhi_models as base
import train_region_molecular_guided as regional
import train_tcga_downstream_baselines as baselines
import run_w3_1_crossed_arch_schedule as w3
try:
    from core.models.transmil import TransMIL
except ImportError:
    TransMIL = None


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


def cpu_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}


def make_full_cohort() -> tuple[dict, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if sha256(TRANSMIL_SOURCE) != TRANSMIL_SOURCE_SHA256:
        raise RuntimeError("TransMIL source snapshot SHA-256 mismatch")
    folds, _, _, _, _, master = w3.load_fold_inputs(0)
    if sha256(STEP2 / "paired_5fold.csv") != FOLD_SHA256:
        raise RuntimeError("Locked five-fold SHA-256 mismatch")
    missing = pd.read_csv(MISSING_SLIDES)
    bad_stems = {Path(str(x)).stem for x in missing["wsi"].dropna()}
    bad_case_ids = {stem[:12] for stem in bad_stems}
    master.index = master.index.astype(str)
    clean_ids = sorted(set(master.index) - bad_case_ids)
    clean = master.loc[clean_ids].copy()
    if len(master) != 616 or len(clean) != 591 or len(folds) != 344:
        raise RuntimeError(f"Unexpected cohort/fold sizes: master={len(master)}, clean={len(clean)}, folds={len(folds)}")
    if not set(folds.case_id.astype(str)).issubset(set(clean_ids)):
        raise RuntimeError("A locked test patient is absent from the clean feature cohort")

    feature_key = base.molecular.FEATURE_KEYS["uni2h"]
    manifest = clean.reset_index()[["case_id", feature_key]].copy()
    missing_feature_cases = []
    for row in manifest.itertuples(index=False):
        paths = [p for p in str(getattr(row, feature_key)).split(";") if p and p.lower() != "nan"]
        if not paths or not all(Path(p).is_file() for p in paths):
            missing_feature_cases.append(str(row.case_id))
        if any(Path(p).stem.removesuffix("_patches") in bad_stems for p in paths):
            raise RuntimeError(f"Excluded MPP slide remains in feature manifest: {row.case_id}")
    if missing_feature_cases:
        raise RuntimeError(f"Missing UNI2-h features for {len(missing_feature_cases)} clean patients")

    tasks = {
        "msi_mantis": strict_eval.BINARY_TASKS["msi_mantis"],
        "tmb_continuous": continuous.TARGET_COL,
    }
    coverage = {}
    for task, column in tasks.items():
        labels = pd.to_numeric(clean[column], errors="coerce")
        labeled = set(clean.index[labels.notna()].astype(str))
        per_fold = []
        for fold in range(5):
            test = folds.loc[folds.fold.astype(int) == fold, "case_id"].astype(str).tolist()
            test = [cid for cid in test if cid in labeled]
            train = sorted(labeled - set(test))
            if set(train) & set(test):
                raise AssertionError(f"train/test overlap: {task}/fold{fold}")
            per_fold.append({
                "fold": fold,
                "n_train_all_labeled": len(train),
                "n_test_locked": len(test),
                "n_train_added_unpaired": sum(cid not in set(folds.case_id.astype(str)) for cid in train),
                "test_ids_sha256": hashlib.sha256("\n".join(sorted(test)).encode()).hexdigest(),
            })
        if sum(x["n_test_locked"] for x in per_fold) != 328:
            raise RuntimeError(f"Unexpected locked OOF coverage for {task}: {per_fold}")
        coverage[task] = per_fold

    feature_manifest_hash = hashlib.sha256(
        "\n".join(f"{r.case_id}\t{r[feature_key]}" for _, r in manifest.sort_values("case_id").iterrows()).encode()
    ).hexdigest()
    report = {
        "status": "PASS",
        "fold_sha256": FOLD_SHA256,
        "master_sha256": sha256(STEP1 / "tcga_crc_case_master.csv"),
        "missing_slide_manifest_sha256": sha256(MISSING_SLIDES),
        "transmil_source_sha256": TRANSMIL_SOURCE_SHA256,
        "feature_manifest_sha256": feature_manifest_hash,
        "n_master": len(master),
        "n_clean": len(clean),
        "n_locked_paired": len(folds),
        "n_msi_labeled": int(pd.to_numeric(clean[strict_eval.BINARY_TASKS["msi_mantis"]], errors="coerce").notna().sum()),
        "n_tmb_labeled": int(pd.to_numeric(clean[continuous.TARGET_COL], errors="coerce").notna().sum()),
        "task_fold_coverage": coverage,
    }
    return report, folds, clean, manifest


class RandomR2PTaskModel(nn.Module):
    """Matched region-hierarchical WSI-only model with random initialization."""

    def __init__(self, seed: int, device: torch.device) -> None:
        super().__init__()
        cfg = base.r2p_config(SimpleNamespace(r2p_variant="full", seed=seed))
        self.trunk, _, _ = regional.build(cfg, 1536, 20, 1024, device)
        self.head = nn.Sequential(nn.LayerNorm(256), nn.Dropout(0.25), nn.Linear(256, 1))

    def forward_case(self, features, case: str, device: torch.device) -> torch.Tensor:
        x, ids, count, centers, slides, local, _, _ = regional.prepare_case_region(
            features.region_cache, case, 3584.0, device, resample=False
        )
        result = self.trunk(x, ids, count, centers, slides, local)
        return self.head(result["embedding"]).reshape(())


class TransMILTaskModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.encoder = TransMIL(input_dim=1536, hidden_dim=512, heads=8,
                                dim_head=64, num_landmarks=32, dropout=0.25)
        self.head = nn.Sequential(nn.LayerNorm(512), nn.Dropout(0.25), nn.Linear(512, 1))

    def forward_bag(self, x: torch.Tensor) -> torch.Tensor:
        embedding = self.encoder(x.unsqueeze(0))
        return self.head(embedding).reshape(())


def make_feature_cache(manifest: pd.DataFrame, seed: int):
    features = base.PatientFeatures(manifest)
    features.region_cache = regional.RegionFeatureCache(
        manifest, "uni2h", 0, seed, resample_each_epoch=False
    )
    features.region_cache._local_grid_cache = {}
    regional.prepare_case_region = prepare_case_region_cached
    return features


def prepare_case_region_cached(cache, case_id: str, grid_size: float,
                               device: torch.device, resample: bool | None = None):
    x_np, coords_np, slide_np, pw_np = cache.get(case_id, resample=resample)
    region_id_np, num_regions, centers_np, region_slide_np = cache.get_regions(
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
    x = torch.from_numpy(x_np).to(device)
    region_id = torch.from_numpy(region_id_np).to(device)
    centers = torch.from_numpy(centers_np).to(device)
    region_slide = torch.from_numpy(region_slide_np).to(device)
    local = torch.from_numpy(local_np).to(device)
    hest_pw = torch.from_numpy(pw_np).to(device) if pw_np is not None else None
    return x, region_id, num_regions, centers, region_slide, local, coords_np, hest_pw


def make_model(method: str, fold: int, seed: int, device: torch.device):
    base.molecular.set_seed(seed)
    pretrain_path = None
    pretrain_hash = None
    if method == "r2p_pretrained":
        pretrain_path = PRETRAIN_ROOT / f"fold{fold}.pt"
        if not pretrain_path.is_file():
            raise FileNotFoundError(pretrain_path)
        payload = torch.load(pretrain_path, map_location="cpu", weights_only=False)
        if payload.get("fold") is not None and int(payload["fold"]) != fold:
            raise RuntimeError(f"Pretraining checkpoint fold mismatch: {pretrain_path}")
        manifest = payload.get("rna_preprocessing_manifest")
        if isinstance(manifest, dict) and manifest.get("outer_fold_sha256") != FOLD_SHA256:
            raise RuntimeError(f"Pretraining checkpoint fold hash mismatch: {pretrain_path}")
        pretrain_hash = sha256(pretrain_path)
        model = base.R2PTaskModel(SimpleNamespace(r2p_variant="full", seed=seed), payload, device)
    elif method == "wsi_only":
        model = RandomR2PTaskModel(seed, device)
    elif method == "abmil":
        model = baselines.ABMILClassifier(1536, 512, 256, 0.25)
    elif method == "transmil":
        model = TransMILTaskModel()
    else:
        raise ValueError(method)
    return model.to(device), pretrain_path, pretrain_hash


def forward_one(method: str, model: nn.Module, features, case: str, device: torch.device) -> torch.Tensor:
    if method in {"wsi_only", "r2p_pretrained"}:
        return model.forward_case(features, case, device)
    x = torch.from_numpy(features.get(case)).to(device=device, dtype=torch.float32)
    if method == "abmil":
        return model(x)
    if method == "transmil":
        return model.forward_bag(x)
    raise ValueError(method)


@torch.no_grad()
def predict(method: str, model: nn.Module, features, cases: list[str], device: torch.device) -> np.ndarray:
    model.eval()
    return np.asarray([float(forward_one(method, model, features, case, device).detach().cpu()) for case in cases])


def clear_feature_cache(features) -> None:
    features.cache.clear()
    features.region_cache._cache.clear()
    features.region_cache._region_cache.clear()
    features.region_cache._local_grid_cache.clear()


def task_labels(clean: pd.DataFrame, task: str) -> pd.Series:
    if task == "msi_mantis":
        return pd.to_numeric(clean[strict_eval.BINARY_TASKS[task]], errors="coerce")
    if task == "tmb_continuous":
        raw = pd.to_numeric(clean[continuous.TARGET_COL], errors="coerce")
        if (raw.dropna() < 0).any():
            raise ValueError("Negative TMB value found")
        return np.log1p(raw)
    raise ValueError(task)


def fit_fold(method: str, task: str, fold: int, folds: pd.DataFrame, clean: pd.DataFrame,
             manifest: pd.DataFrame, args, device: torch.device, arm_out: Path) -> tuple[list[dict], pd.DataFrame]:
    regression = task == "tmb_continuous"
    labels = task_labels(clean, task)
    labels.index = labels.index.astype(str)
    test_all = folds.loc[folds.fold.astype(int) == fold, "case_id"].astype(str).tolist()
    heldout = [cid for cid in test_all if cid in labels.index and pd.notna(labels.loc[cid])]
    labeled_ids = [cid for cid in clean.index.astype(str) if cid in labels.index and pd.notna(labels.loc[cid])]
    outer_train = [cid for cid in labeled_ids if cid not in set(heldout)]
    if set(outer_train) & set(heldout):
        raise RuntimeError(f"outer train/test overlap: {method}/{task}/fold{fold}")
    if regression:
        inner_train, inner_val = base.continuous.split_regression_val(
            outer_train, labels, 0.15, args.seed + 701 * fold
        )
    else:
        inner_train, inner_val = base.downstream.split_label_val(
            outer_train, labels, 0.15, args.seed + 7001 * fold
        )
    if set(inner_train) & set(inner_val) or (set(inner_train) | set(inner_val)) & set(heldout):
        raise RuntimeError(f"inner/outer partition overlap: {method}/{task}/fold{fold}")

    task_index = 1 if regression else 0
    seed = args.seed + 100003 * fold + 7919 * task_index
    torch.cuda.reset_peak_memory_stats(device)
    training_started = time.monotonic()
    model, pretrain_path, pretrain_hash = make_model(method, fold, seed, device)
    parameter_count = int(sum(p.numel() for p in model.parameters()))
    features = make_feature_cache(manifest, seed)
    y_train = labels.loc[inner_train].to_numpy(np.float32)
    y_val = labels.loc[inner_val].to_numpy(float)
    y_test = labels.loc[heldout].to_numpy(float)
    center = float(y_train.mean()) if regression else 0.0
    scale = float(y_train.std()) if regression else 1.0
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    target_train = (y_train - center) / scale if regression else y_train
    if regression:
        loss_fn = nn.MSELoss()
    else:
        n_pos = max(1, int(y_train.sum()))
        n_neg = max(1, len(y_train) - int(y_train.sum()))
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(n_neg / n_pos, dtype=torch.float32, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-4)
    rng = np.random.default_rng(seed + 10007 * fold)
    order = np.arange(len(inner_train))
    best_score, best_epoch, best_state, bad_epochs = -float("inf"), 0, None, 0
    history = []

    for epoch in range(1, args.epochs + 1):
        tick = time.monotonic()
        model.train()
        rng.shuffle(order)
        losses = []
        for start in range(0, len(order), args.batch_size):
            take = order[start:start + args.batch_size]
            optimizer.zero_grad(set_to_none=True)
            for index in take:
                case = inner_train[int(index)]
                logit = forward_one(method, model, features, case, device).reshape(1)
                target = torch.tensor([target_train[int(index)]], dtype=torch.float32, device=device)
                loss = loss_fn(logit, target)
                (loss / len(take)).backward()
                losses.append(float(loss.detach().cpu()))
            optimizer.step()

        val_score_raw = predict(method, model, features, inner_val, device)
        val_pred = val_score_raw * scale + center if regression else val_score_raw
        score = float(spearmanr(y_val, val_pred)[0]) if regression else float(roc_auc_score(y_val, val_pred))
        if not np.isfinite(score):
            raise RuntimeError(f"Non-finite validation metric: {method}/{task}/fold{fold}")
        if score > best_score + 1e-4:
            best_score, best_epoch, bad_epochs = score, epoch, 0
            best_state = cpu_state(model)
        else:
            bad_epochs += 1
        history.append({"method": method, "task": task, "fold": fold, "epoch": epoch,
                        "train_loss": float(np.mean(losses)), "validation_score": score,
                        "best_validation_score": best_score, "best_epoch": best_epoch,
                        "elapsed_seconds": time.monotonic() - tick})
        print(f"W3-4 {method}/{task} fold={fold} epoch={epoch}/{args.epochs} "
              f"train={np.mean(losses):.5f} val={score:.5f} best={best_score:.5f}@{best_epoch} "
              f"bad={bad_epochs}/{args.patience}", flush=True)
        if bad_epochs >= args.patience:
            break
    if best_state is None:
        raise RuntimeError(f"No inner-validation checkpoint: {method}/{task}/fold{fold}")
    model.load_state_dict(best_state, strict=True)
    test_raw = predict(method, model, features, heldout, device)
    if regression:
        pred_log = test_raw * scale + center
        metrics = {
            "pearson": float(pearsonr(y_test, pred_log)[0]),
            "spearman": float(spearmanr(y_test, pred_log)[0]),
            "rmse_log1p": float(np.sqrt(np.mean((y_test - pred_log) ** 2))),
        }
        prediction_frame = pd.DataFrame({
            "method": method, "task": task, "fold": fold, "case_id": heldout,
            "truth": y_test, "prediction": pred_log,
            "truth_raw": np.expm1(y_test), "prediction_raw": np.expm1(pred_log),
            "scale": "log1p(TMB)", "best_epoch": best_epoch,
        })
    else:
        probability = 1.0 / (1.0 + np.exp(-np.clip(test_raw, -60, 60)))
        metrics = {"auroc": float(roc_auc_score(y_test, probability))}
        prediction_frame = pd.DataFrame({
            "method": method, "task": task, "fold": fold, "case_id": heldout,
            "truth": y_test.astype(int), "prediction": probability,
            "scale": "probability", "best_epoch": best_epoch,
        })
    metric_rows = [{"method": method, "task": task, "fold": fold, "metric": name,
                    "value": value, "n_train_outer": len(outer_train), "n_train_inner": len(inner_train),
                    "n_validation": len(inner_val), "n_test": len(heldout), "best_epoch": best_epoch,
                    "best_validation_score": best_score, "pretrain_sha256": pretrain_hash,
                    "parameter_count": parameter_count,
                    "elapsed_seconds": time.monotonic() - training_started,
                    "peak_memory_bytes": int(torch.cuda.max_memory_allocated(device))}
                   for name, value in metrics.items()]
    checkpoint = arm_out / "fold_checkpoints" / f"{task}_fold{fold}.pt"
    w3.save_checkpoint({
        "state_dict": best_state, "method": method, "task": task, "fold": fold,
        "seed": seed, "outer_fold_sha256": FOLD_SHA256,
        "train_cases": inner_train, "validation_cases": inner_val, "test_cases": heldout,
        "best_epoch": best_epoch, "best_validation_score": best_score,
        "target_center": center, "target_scale": scale,
        "pretraining_checkpoint": str(pretrain_path) if pretrain_path else None,
        "pretrain_sha256": pretrain_hash,
    }, checkpoint)
    write_csv(arm_out / "fold_outputs" / f"{task}_fold{fold}_history.csv", pd.DataFrame(history))
    clear_feature_cache(features)
    del model, optimizer, features
    torch.cuda.empty_cache()
    return metric_rows, prediction_frame


def summarize(metrics: pd.DataFrame) -> list[dict]:
    records = []
    for (task, metric), frame in metrics.groupby(["task", "metric"], sort=True):
        values = frame["value"].to_numpy(float)
        records.append({"task": task, "metric": metric, "fold_mean": float(values.mean()),
                        "fold_sd": float(values.std(ddof=1)), "n_folds": int(len(values))})
    return records


def audit_arm(arm_out: Path, method: str, preds: pd.DataFrame, metrics: pd.DataFrame,
              folds: pd.DataFrame, clean: pd.DataFrame) -> dict:
    if preds.duplicated(["task", "case_id"]).any():
        raise RuntimeError(f"Duplicate patient predictions: {method}")
    checks = []
    for task in ("msi_mantis", "tmb_continuous"):
        labels = task_labels(clean, task)
        expected = set()
        for fold in range(5):
            fold_test = set(folds.loc[folds.fold.astype(int) == fold, "case_id"].astype(str))
            expected.update(cid for cid in fold_test if cid in labels.index and pd.notna(labels.loc[cid]))
        observed = set(preds.loc[preds.task == task, "case_id"].astype(str))
        if observed != expected:
            raise RuntimeError(f"OOF patient coverage mismatch {method}/{task}: {len(observed)} vs {len(expected)}")
        for fold in range(5):
            frame = preds[(preds.task == task) & (preds.fold.astype(int) == fold)]
            if task == "msi_mantis":
                recomputed = {"auroc": float(roc_auc_score(frame.truth.astype(int), frame.prediction.astype(float)))}
            else:
                y = frame.truth.astype(float).to_numpy()
                pred = frame.prediction.astype(float).to_numpy()
                recomputed = {
                    "pearson": float(pearsonr(y, pred)[0]),
                    "spearman": float(spearmanr(y, pred)[0]),
                    "rmse_log1p": float(np.sqrt(np.mean((y - pred) ** 2))),
                }
            for metric, value in recomputed.items():
                saved = metrics[(metrics.task == task) & (metrics.fold.astype(int) == fold) & (metrics.metric == metric)]
                if len(saved) != 1 or abs(float(saved.value.iloc[0]) - value) > 1e-8:
                    raise RuntimeError(f"Metric recomputation mismatch {method}/{task}/fold{fold}/{metric}")
        checks.append({"task": task, "n_oof": len(observed), "coverage_exact": True})
    hashes = {}
    for path in sorted(p for p in arm_out.rglob("*") if p.is_file() and p.name != "integrity_audit.json"):
        hashes[str(path.relative_to(arm_out))] = sha256(path)
    return {"status": "PASS", "method": method, "checks": checks,
            "verified_file_count": len(hashes), "files_sha256": hashes}


def run_arm(method: str, args, data_report: dict, folds: pd.DataFrame,
            clean: pd.DataFrame, manifest: pd.DataFrame, device: torch.device) -> None:
    arm_out = Path(args.out_root) / method
    if arm_out.exists() and any(arm_out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty output: {arm_out}")
    arm_out.mkdir(parents=True, exist_ok=True)
    protocol = {
        "experiment": "W3-4 full-label TCGA training with locked paired test folds",
        "method": method, "seed": args.seed, "tasks": ["msi_mantis", "tmb_continuous"],
        "outer_fold_sha256": FOLD_SHA256,
        "master_sha256": data_report["master_sha256"],
        "missing_slide_manifest_sha256": data_report["missing_slide_manifest_sha256"],
        "feature_manifest_sha256": data_report["feature_manifest_sha256"],
        "cohort": {"n_clean": data_report["n_clean"], "n_msi": data_report["n_msi_labeled"],
                   "n_tmb": data_report["n_tmb_labeled"]},
        "training": {"max_epochs": args.epochs, "batch_size_patients": args.batch_size,
                     "optimizer": "AdamW", "lr": 5e-5, "weight_decay": 1e-4,
                     "inner_validation_fraction": 0.15, "patience": args.patience,
                     "selection": {"msi": "inner-validation AUROC", "tmb": "inner-validation Spearman on log1p(TMB)"}},
        "method_definition": {
            "wsi_only": "R2P region-hierarchical architecture randomly initialized; no molecular pretraining.",
            "abmil": "Gated ABMIL baseline trained from random initialization.",
            "transmil": f"TransMIL Nystrom-attention encoder from the available source snapshot (core/models/transmil.py SHA-256 {TRANSMIL_SOURCE_SHA256}; no Git metadata was available), trained from random initialization.",
            "r2p_pretrained": "Fold-matched R2P molecular pretraining checkpoint, then fine-tuned on all labeled non-test patients.",
        }[method],
        "test_partitions": data_report["task_fold_coverage"],
        "device": str(device),
    }
    protocol["protocol_id"] = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    write_json(arm_out / "protocol.json", protocol)
    status = {"status": "running", "method": method, "protocol_id": protocol["protocol_id"],
              "completed": [], "started_at_unix": time.time()}
    write_json(arm_out / "run_status.json", status)
    all_metrics, all_predictions = [], []
    try:
        for fold in range(5):
            for task in ("msi_mantis", "tmb_continuous"):
                metric_rows, prediction_frame = fit_fold(
                    method, task, fold, folds, clean, manifest, args, device, arm_out
                )
                all_metrics.extend(metric_rows)
                all_predictions.append(prediction_frame)
                write_csv(arm_out / "metrics.csv", pd.DataFrame(all_metrics))
                write_csv(arm_out / "predictions.csv", pd.concat(all_predictions, ignore_index=True))
                status["completed"].append({"fold": fold, "task": task})
                status["updated_at_unix"] = time.time()
                write_json(arm_out / "run_status.json", status)
        metrics = pd.DataFrame(all_metrics)
        predictions = pd.concat(all_predictions, ignore_index=True)
        summary = {"method": method, "fold_averaged": summarize(metrics),
                   "n_prediction_rows": len(predictions), "n_metric_rows": len(metrics)}
        write_json(arm_out / "summary.json", summary)
        status.update({"status": "completed", "completed_at_unix": time.time(),
                       "n_prediction_rows": len(predictions), "n_metric_rows": len(metrics)})
        write_json(arm_out / "run_status.json", status)
        audit = audit_arm(arm_out, method, predictions, metrics, folds, clean)
        write_json(arm_out / "integrity_audit.json", audit)
        print(json.dumps(summary, indent=2), flush=True)
    except Exception as exc:
        status.update({"status": "failed", "failed_at_unix": time.time(),
                       "error": repr(exc), "traceback": traceback.format_exc()})
        write_json(arm_out / "run_status.json", status)
        raise


def run_smoke(data_report: dict, manifest: pd.DataFrame, args, device: torch.device) -> dict:
    _, fold_manifest, _, _, _, _ = w3.load_fold_inputs(0)
    case = str(fold_manifest["train_cases"][0])
    results = []
    for method in args.arms:
        seed = args.seed + 7919
        model, pretrain_path, pretrain_hash = make_model(method, 0, seed, device)
        features = make_feature_cache(manifest, seed)
        model.train()
        torch.cuda.reset_peak_memory_stats(device)
        output = forward_one(method, model, features, case, device)
        loss = output.square()
        loss.backward()
        has_gradient = any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        if output.numel() != 1 or not torch.isfinite(output) or not has_gradient:
            raise RuntimeError(f"W3-4 smoke failed for {method}")
        results.append({
            "method": method, "case_id": case, "finite_output": True,
            "finite_gradient": True, "output": float(output.detach().cpu()),
            "peak_memory_bytes": int(torch.cuda.max_memory_allocated(device)),
            "pretrain_path": str(pretrain_path) if pretrain_path else None,
            "pretrain_sha256": pretrain_hash,
        })
        clear_feature_cache(features)
        del model, features, output, loss
        torch.cuda.empty_cache()
    report = {"status": "PASS", "mode": "forward_backward_smoke_only_no_metrics",
              "fold_sha256": FOLD_SHA256, "feature_manifest_sha256": data_report["feature_manifest_sha256"],
              "gpu": torch.cuda.get_device_name(device), "results": results}
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", required=True)
    ap.add_argument("--arms", nargs="+", choices=ARMS, default=list(ARMS))
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20260715)
    ap.add_argument("--preflight", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    data_report, folds, clean, manifest = make_full_cohort()
    if args.preflight:
        print(json.dumps(data_report, indent=2), flush=True)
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
    if args.smoke:
        run_smoke(data_report, manifest, args, device)
        return
    for method in args.arms:
        run_arm(method, args, data_report, folds, clean, manifest, device)


if __name__ == "__main__":
    main()
