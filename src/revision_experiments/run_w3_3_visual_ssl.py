#!/usr/bin/env python3
"""Same-architecture, RNA-free two-view visual pretraining control for W3-3."""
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
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(os.environ.get("DATA_ROOT", ".")) / "CRC"
PROJECT = ROOT / "projects/02_tcga_multimodal_mol_guided"
STEP2 = ROOT / "data/tcga_crc_multimodal_step2_20260717_hallmark20_hvg_exclude_bad25"
REVISION = ROOT / "results/jbhi_major_revision_20261214"
FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
GPU_INDEX = 4
GPU_UUID = "GPU-d7b6159f-317b-3293-0ae7-f0b131e28f9a"
GRID_SIZE = 3584.0
VIEW_FRACTION = 0.60
FEATURE_DROPOUT = 0.05
BATCH_SIZE = 4
sys.path.insert(0, str(REVISION / "scripts"))
from gpu4_resource_gate import assert_gpu4_admission
import run_w3_2_batch_sensitivity as w32

base = w32.base
w3 = w32.w3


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


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, index=False, float_format="%.12g")
    temp.replace(path)


def stable_seed(seed: int, fold: int, epoch: int, view: int, case_id: str) -> int:
    token = f"{seed}|{fold}|{epoch}|{view}|{case_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(token).digest()[:4], "little")


def load_image_only_fold_inputs(fold: int):
    """Load locked IDs and visual feature paths only; never open RNA or outcome labels."""
    fold_file = STEP2 / "paired_5fold.csv"
    if sha256(fold_file) != FOLD_SHA256:
        raise RuntimeError("Locked five-fold file hash mismatch")
    folds = pd.read_csv(fold_file)
    if len(folds) != 344 or folds.case_id.duplicated().any():
        raise RuntimeError("Unexpected locked-fold case coverage")

    fold_dir = ROOT / f"results/jbhi_resubmission/fold_local_rna/fold{fold}"
    fold_manifest = json.loads((fold_dir / "manifest.json").read_text())
    if fold_manifest.get("fold") != fold or fold_manifest.get("outer_fold_sha256") != FOLD_SHA256:
        raise RuntimeError(f"Fold manifest mismatch for fold {fold}")
    outer_train = set(folds.loc[folds.fold.ne(fold), "case_id"].astype(str))
    train = set(map(str, fold_manifest["train_cases"]))
    val = set(map(str, fold_manifest["validation_cases"]))
    if train & val or train | val != outer_train:
        raise RuntimeError(f"Inner split does not exactly partition outer training fold {fold}")

    feature_key = base.regional.FEATURE_KEYS["uni2h"]
    manifest = pd.read_csv(STEP2 / "paired_wsi_rna_case_manifest.csv",
                           usecols=["case_id", feature_key])
    if manifest.case_id.duplicated().any() or set(manifest.case_id.astype(str)) != set(folds.case_id.astype(str)):
        raise RuntimeError("UNI2-h feature manifest does not match the locked 344 cases")

    return folds, fold_manifest, manifest


def load_downstream_labels(folds: pd.DataFrame) -> pd.DataFrame:
    """Load only the two endpoint columns, after the self-supervised checkpoint is saved."""
    msi_col = base.strict_eval.BINARY_TASKS["msi_mantis"]
    tmb_col = base.continuous.TARGET_COL
    master_file = ROOT / "data/tcga_crc_multimodal_step1_20260707/tcga_crc_case_master.csv"
    master = pd.read_csv(master_file, usecols=["case_id", msi_col, tmb_col]).set_index("case_id")
    if master.index.duplicated().any() or not set(folds.case_id.astype(str)).issubset(set(master.index.astype(str))):
        raise RuntimeError("Downstream labels do not cover the locked cases")
    return master


def two_view_projection(model, cache, case_id: str, device, seed: int) -> torch.Tensor:
    features, coords, slide_ids, _ = cache.get(case_id, resample=False)
    n_patches = len(features)
    if n_patches < 2:
        raise RuntimeError(f"Case {case_id} has fewer than two patches")
    n_view = min(n_patches, max(2, int(np.ceil(VIEW_FRACTION * n_patches))))
    rng = np.random.default_rng(seed)
    selected = np.sort(rng.choice(n_patches, size=n_view, replace=False))
    x_np = np.ascontiguousarray(features[selected], dtype=np.float32)
    c_np = np.ascontiguousarray(coords[selected])
    sid_np = np.ascontiguousarray(slide_ids[selected])
    region_id_np, n_regions, centers_np, region_slide_np = cache.get_regions(
        case_id, GRID_SIZE, resample=True, coords=c_np, slide_id=sid_np
    )
    local_np = base.regional.local_grid_coords_by_slide(c_np, sid_np, GRID_SIZE)

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    x = torch.from_numpy(x_np).to(device)
    x = F.dropout(x, p=FEATURE_DROPOUT, training=True)
    output = model(
        x,
        torch.from_numpy(region_id_np).to(device),
        n_regions,
        torch.from_numpy(centers_np).to(device),
        torch.from_numpy(region_slide_np).to(device),
        torch.from_numpy(local_np).to(device),
    )
    return output["proj"]


def view_loss(model, cache, cases: list[str], device, seed: int, fold: int,
              epoch: int) -> torch.Tensor:
    first, second = [], []
    for case_id in cases:
        first.append(two_view_projection(
            model, cache, case_id, device, stable_seed(seed, fold, epoch, 0, case_id)
        ))
        second.append(two_view_projection(
            model, cache, case_id, device, stable_seed(seed, fold, epoch, 1, case_id)
        ))
    z1, z2 = torch.stack(first), torch.stack(second)
    temperature = float(base.r2p_config(SimpleNamespace(seed=seed, r2p_variant="full")).temperature)
    return base.molecular.info_nce(z1, z2, temperature)


def pretrain_visual_ssl(fold: int, fold_manifest: dict, manifest: pd.DataFrame,
                        device, out: Path, seed: int, protocol_id: str):
    ckpt = out / "pretraining" / f"fold{fold}.pt"
    base.molecular.set_seed(seed + 100003 * fold)
    cfg = base.r2p_config(SimpleNamespace(seed=seed, r2p_variant="full"))
    cfg.batch_size = BATCH_SIZE
    cfg.epochs = 40
    cfg.patience = 15
    cfg.min_delta = 1e-4
    model, gene_encoder, optimizer = base.regional.build(cfg, 1536, 20, 1024, device)
    cache = base.regional.RegionFeatureCache(
        manifest, "uni2h", 0, seed + 31337 * fold, resample_each_epoch=False
    )
    train = list(map(str, fold_manifest["train_cases"]))
    val = list(map(str, fold_manifest["validation_cases"]))
    rng = np.random.default_rng(seed + 20011 * fold)
    order = np.arange(len(train))
    best_loss, best_epoch, bad_epochs = float("inf"), 0, 0
    best_model, best_gene, history = None, None, []

    for epoch in range(1, cfg.epochs + 1):
        tick = time.monotonic()
        rng.shuffle(order)
        model.train()
        losses = []
        for batch_indices in w32.make_batches(order, BATCH_SIZE):
            cases = [train[int(i)] for i in batch_indices]
            optimizer.zero_grad(set_to_none=True)
            loss = view_loss(model, cache, cases, device, seed, fold, epoch)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite visual InfoNCE loss, fold={fold}, epoch={epoch}")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().item()))

        model.eval()
        weighted_val, n_val = 0.0, 0
        with torch.no_grad():
            val_order = np.arange(len(val))
            for batch_indices in w32.make_batches(val_order, BATCH_SIZE):
                cases = [val[int(i)] for i in batch_indices]
                loss = view_loss(model, cache, cases, device, seed, fold, 0)
                weighted_val += float(loss.item()) * len(cases)
                n_val += len(cases)
        val_loss = weighted_val / max(n_val, 1)
        if val_loss < best_loss - cfg.min_delta:
            best_loss, best_epoch, bad_epochs = val_loss, epoch, 0
            best_model, best_gene = base.cpu_state(model), base.cpu_state(gene_encoder)
        else:
            bad_epochs += 1
        history.append({"fold": fold, "epoch": epoch, "train_loss": float(np.mean(losses)),
                        "validation_two_view_infonce": val_loss, "best_validation_loss": best_loss,
                        "best_epoch": best_epoch, "bad_epochs": bad_epochs,
                        "elapsed_seconds": time.monotonic() - tick,
                        "view_fraction": VIEW_FRACTION, "feature_dropout": FEATURE_DROPOUT})
        write_csv(pd.DataFrame(history), out / "pretraining" / f"fold{fold}_history.csv")
        print(f"W3-3 fold={fold} epoch={epoch}/{cfg.epochs} train={history[-1]['train_loss']:.5f} "
              f"val={val_loss:.5f} best={best_loss:.5f}@{best_epoch} "
              f"bad={bad_epochs}/{cfg.patience} sec={history[-1]['elapsed_seconds']:.1f}", flush=True)
        if bad_epochs >= cfg.patience:
            break

    if best_model is None or best_gene is None:
        raise RuntimeError(f"No inner-validation-selected visual checkpoint for fold {fold}")
    model.load_state_dict(best_model, strict=True)
    gene_encoder.load_state_dict(best_gene, strict=True)
    payload = {"state_dict": best_model, "gene_state_dict": best_gene, "fold": fold,
               "config": vars(cfg), "best_epoch": best_epoch, "best_validation_loss": best_loss,
               "train_cases": train, "validation_cases": val, "protocol_id": protocol_id,
               "selection": "minimum deterministic inner-validation two-view InfoNCE",
               "gene_encoder_status": "initialized but unused; no RNA inputs or pathway targets loaded"}
    w32.save_checkpoint(payload, ckpt)
    write_json(out / "pretraining" / f"fold{fold}_completion.json",
               {"status": "completed", "fold": fold, "checkpoint_sha256": sha256(ckpt),
                "best_epoch": best_epoch, "best_validation_loss": best_loss,
                "no_rna_inputs_loaded": True})
    return payload, ckpt, cache


def finetune_task(fold: int, task: str, task_index: int, folds: pd.DataFrame,
                  master: pd.DataFrame, features, device, out: Path, pretrained: dict,
                  pretrain_path: Path, seed: int, protocol_id: str):
    regression = task == "tmb_continuous"
    labels = (np.log1p(pd.to_numeric(master[base.continuous.TARGET_COL], errors="coerce")) if regression
              else pd.to_numeric(master[base.strict_eval.BINARY_TASKS[task]], errors="coerce"))
    labels = pd.Series(labels.to_numpy(), index=master.index)
    outer_train = folds.loc[folds.fold.ne(fold), "case_id"].astype(str).tolist()
    heldout = [c for c in folds.loc[folds.fold.eq(fold), "case_id"].astype(str) if pd.notna(labels.loc[c])]
    if regression:
        train, val = base.continuous.split_regression_val(outer_train, labels, 0.15, seed + 701 * fold)
    else:
        train, val = base.downstream.split_label_val(outer_train, labels, 0.15, seed + 7001 * fold)
    if set(train) & set(val) or (set(train) | set(val)) & set(heldout):
        raise RuntimeError("Downstream patient partitions overlap")

    base.molecular.set_seed(seed + 100003 * fold + 7919 * task_index)
    model = base.R2PTaskModel(SimpleNamespace(r2p_variant="full", seed=seed), pretrained, device).to(device)
    y_train = labels.loc[train].to_numpy(np.float32)
    y_test = labels.loc[heldout].to_numpy(float)
    center = float(y_train.mean()) if regression else 0.0
    scale = float(y_train.std() or 1.0) if regression else 1.0
    targets = (y_train - center) / scale if regression else y_train
    if regression:
        loss_fn = torch.nn.MSELoss()
    else:
        pos, neg = max(1, int(y_train.sum())), max(1, len(y_train) - int(y_train.sum()))
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg / pos, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-4)
    rng = np.random.default_rng(seed + 10007 * fold)
    order = np.arange(len(train))
    best_score, best_epoch, best_state, bad = -float("inf"), 0, None, 0
    history = []
    for epoch in range(1, 31):
        tick = time.monotonic()
        model.train()
        rng.shuffle(order)
        losses = []
        for start in range(0, len(order), 4):
            take = order[start:start + 4]
            optimizer.zero_grad(set_to_none=True)
            for index in take:
                case = train[int(index)]
                value = model.forward_case(features, case, device)
                target = torch.tensor(float(targets[int(index)]), dtype=torch.float32, device=device)
                loss = loss_fn(value, target)
                (loss / len(take)).backward()
                losses.append(float(loss.item()))
            optimizer.step()
        val_pred = w3.predict(model, features, val, device, regression, center, scale, r2p=True)
        val_true = labels.loc[val].to_numpy(float)
        score = float(spearmanr(val_true, val_pred)[0]) if regression else float(roc_auc_score(val_true, val_pred))
        if not np.isfinite(score):
            raise RuntimeError(f"Invalid validation metric {task}/fold{fold}")
        if score > best_score + 1e-4:
            best_score, best_epoch, bad, best_state = score, epoch, 0, base.cpu_state(model)
        else:
            bad += 1
        history.append({"fold": fold, "task": task, "epoch": epoch,
                        "train_loss": float(np.mean(losses)), "validation_score": score,
                        "best_score": best_score, "best_epoch": best_epoch,
                        "elapsed_seconds": time.monotonic() - tick})
        print(f"W3-3 {task} fold={fold} epoch={epoch} val={score:.5f} "
              f"best={best_score:.5f}@{best_epoch} bad={bad}/8", flush=True)
        if bad >= 8:
            break
    if best_state is None:
        raise RuntimeError(f"No selected downstream checkpoint: {task}/fold{fold}")
    model.load_state_dict(best_state, strict=True)
    test_pred = w3.predict(model, features, heldout, device, regression, center, scale, r2p=True)
    if regression:
        metric_values = {"pearson": float(pearsonr(y_test, test_pred)[0]),
                         "spearman": float(spearmanr(y_test, test_pred)[0]),
                         "rmse": float(np.sqrt(np.mean((y_test - test_pred) ** 2)))}
    else:
        metric_values = {"auroc": float(roc_auc_score(y_test, test_pred))}
    rows = [{"arm": "r2p_visual_ssl", "task": task, "fold": fold, "metric": name,
             "value": value, "n_test": len(heldout), "best_epoch": best_epoch,
             "n_positive": int(y_test.sum()) if not regression else None}
            for name, value in metric_values.items()]
    predictions = pd.DataFrame({"arm": "r2p_visual_ssl", "task": task, "fold": fold,
                                "case_id": heldout, "truth": y_test, "prediction": test_pred,
                                "best_epoch": best_epoch})
    checkpoint = out / "fold_checkpoints" / f"{task}_fold{fold}.pt"
    w32.save_checkpoint({"state_dict": best_state, "arm": "r2p_visual_ssl", "task": task,
                         "fold": fold, "protocol_id": protocol_id, "best_epoch": best_epoch,
                         "best_validation_score": best_score, "train_cases": train,
                         "validation_cases": val, "test_cases": heldout,
                         "pretrain_checkpoint": str(pretrain_path),
                         "pretrain_sha256": sha256(pretrain_path), "target_center": center,
                         "target_scale": scale}, checkpoint)
    write_csv(pd.DataFrame(history), out / "fold_outputs" / f"{task}_fold{fold}_history.csv")
    return rows, predictions


def hash_tree(root: Path) -> dict[str, str]:
    return {str(path.relative_to(root)): sha256(path)
            for path in sorted(p for p in root.rglob("*") if p.is_file() and p.name != "integrity_audit.json")}


def run(out: Path, seed: int, device) -> None:
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty W3-3 output root: {out}")
    out.mkdir(parents=True, exist_ok=True)
    protocol = {
        "experiment": "W3-3 same-architecture RNA-free visual self-supervised pretraining",
        "reviewer_item": "R2-M4", "outer_fold_sha256": FOLD_SHA256, "seed": seed,
        "encoder": "frozen UNI2-h features, 1536 dimensions",
        "architecture": "full R2P RegionHierPathwayMIL image branch and projection head",
        "objective": "symmetric two-view InfoNCE between two independently sampled views of the same patient",
        "views": {"patch_fraction_each_view": VIEW_FRACTION,
                  "feature_dropout": FEATURE_DROPOUT, "temperature": 0.1,
                  "view_sampling": "independent uniform without-replacement patch subsets per patient and epoch"},
        "schedule": {"effective_batch_size": BATCH_SIZE, "max_epochs": 40,
                     "optimizer": "same full-R2P AdamW configuration", "early_stopping": "minimum deterministic inner-validation two-view InfoNCE; patience 15; min_delta 1e-4"},
        "downstream": "same locked five-fold MSI and continuous-TMB fine-tuning protocol as W3-2",
        "rna_inputs_loaded": False, "pathway_targets_loaded": False,
        "read_inputs": ["locked paired_5fold.csv for cohort/fold IDs only",
                        "fold manifest train/validation case IDs only",
                        "case_master MSI/TMB label columns for downstream only",
                        "UNI2-h feature paths and HDF5 visual features/coordinates"],
        "target_cohort_fit": False,
        "source_script_sha256": sha256(Path(__file__)),
        "w3_2_helper_sha256": sha256(Path(w32.__file__)),
        "trainer_sha256": sha256(Path(base.regional.__file__)),
    }
    protocol["protocol_id"] = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    write_json(out / "protocol.json", protocol)
    status = {"status": "running", "completed_folds": [], "started_at_unix": time.time(),
              "protocol_id": protocol["protocol_id"], "rna_inputs_loaded": False}
    write_json(out / "run_status.json", status)
    all_metrics, all_predictions = [], []
    try:
        for fold in range(5):
            folds, fold_manifest, manifest = load_image_only_fold_inputs(fold)
            pretrained, pre_path, cache = pretrain_visual_ssl(
                fold, fold_manifest, manifest, device, out, seed, protocol["protocol_id"]
            )
            master = load_downstream_labels(folds)
            features = base.PatientFeatures(manifest)
            features.region_cache = cache
            for task_index, task in enumerate(("msi_mantis", "tmb_continuous")):
                metric_rows, pred = finetune_task(
                    fold, task, task_index, folds, master, features, device, out,
                    pretrained, pre_path, seed, protocol["protocol_id"]
                )
                all_metrics.extend(metric_rows)
                all_predictions.append(pred)
            status["completed_folds"].append(fold)
            write_csv(pd.DataFrame(all_metrics), out / "metrics.csv")
            write_csv(pd.concat(all_predictions, ignore_index=True), out / "predictions.csv")
            write_json(out / "run_status.json", status)
            del pretrained, cache, features
            torch.cuda.empty_cache()
            print(f"W3-3: completed fold {fold}/4", flush=True)
        metric_frame = pd.DataFrame(all_metrics)
        summary = w32.summarize(metric_frame)
        write_csv(summary, out / "summary.csv")
        status.update({"status": "completed", "completed_at_unix": time.time(),
                       "n_prediction_rows": int(sum(len(x) for x in all_predictions)),
                       "n_metric_rows": int(len(metric_frame))})
        write_json(out / "run_status.json", status)
        write_json(out / "summary.json", {"status": "completed", "summary": json.loads(summary.to_json(orient="records")),
                                           "protocol_id": protocol["protocol_id"],
                                           "n_prediction_rows": status["n_prediction_rows"]})
        hashes = hash_tree(out)
        write_json(out / "integrity_audit.json", {"status": "W3_3_OUTPUT_HASHED",
                    "protocol_id": protocol["protocol_id"], "n_artifacts": len(hashes),
                    "artifact_sha256": hashes})
    except Exception as exc:
        status.update({"status": "failed", "failed_at_unix": time.time(),
                       "error": repr(exc), "traceback": traceback.format_exc()})
        write_json(out / "run_status.json", status)
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--seed", type=int, default=20260715)
    parser.add_argument("--preflight", action="store_true",
                        help="verify locked IDs, labels, and UNI2-h paths without loading RNA or using CUDA")
    args = parser.parse_args()
    if args.preflight:
        folds, fold_manifest, wsi = load_image_only_fold_inputs(0)
        master = load_downstream_labels(folds)
        print(json.dumps({"status": "PASS", "fold_rows": len(folds), "train_cases": len(fold_manifest["train_cases"]),
                          "validation_cases": len(fold_manifest["validation_cases"]),
                          "wsi_manifest_rows": len(wsi), "downstream_label_rows": len(master),
                          "rna_inputs_loaded": False, "pathway_targets_loaded": False,
                          "labels_loaded_during_pretraining": False}, indent=2))
        return
    assert_gpu4_admission(GPU_UUID)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != str(GPU_INDEX):
        raise RuntimeError("Set CUDA_VISIBLE_DEVICES=4 to restrict the run to the approved GPU")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; refusing CPU fallback")
    torch.set_num_threads(4)
    torch.cuda.set_device(0)
    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    actual_uuid = str(getattr(props, "uuid", "")).removeprefix("GPU-").lower()
    if actual_uuid and actual_uuid != GPU_UUID.removeprefix("GPU-").lower():
        raise RuntimeError(f"Visible GPU UUID mismatch: {props.uuid}")
    run(Path(args.out_root), args.seed, device)


if __name__ == "__main__":
    main()
