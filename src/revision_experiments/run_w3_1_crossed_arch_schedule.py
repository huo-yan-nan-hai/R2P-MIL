#!/usr/bin/env python3
"""Run the two missing architecture-by-pretraining-schedule cells for W3-1."""
from __future__ import annotations

import pathlib as _pathlib, sys as _sys
_REPO_ROOT = _pathlib.Path(__file__).resolve().parents[2]
for _p in (_REPO_ROOT, _REPO_ROOT / 'src' / 'core', _REPO_ROOT / 'src' / 'revision_experiments'):
    if str(_p) not in _sys.path:
        _sys.path.insert(0, str(_p))
import argparse
import hashlib
import json
import math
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

REVISION = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("DATA_ROOT", ".")) / "CRC"
PROJECT = ROOT / "projects/02_tcga_multimodal_mol_guided"
STEP2 = ROOT / "data/tcga_crc_multimodal_step2_20260717_hallmark20_hvg_exclude_bad25"
FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
for p in (ROOT, PROJECT / "scripts", PROJECT / "scripts/jbhi_resubmission",
          PROJECT / "external_baselines/TANGLE_official_266a756"):
    sys.path.insert(0, str(p))

import train_foldlocal_jbhi_models as base


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(data, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False))
    temp.replace(path)


def write_csv(data: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    data.to_csv(temp, index=False)
    temp.replace(path)


def save_checkpoint(payload, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".pt.tmp")
    torch.save(payload, temp)
    temp.replace(path)


class FlatR2PTaskModel(nn.Module):
    def __init__(self, state=None):
        super().__init__()
        cfg = argparse.Namespace(hidden_dim=512, embed_dim=256, n_pathways=20, proj_dim=128, dropout=0.25)
        self.trunk = base.molecular.GatedAttentionMIL(1536, cfg.hidden_dim, cfg.embed_dim,
                                                     cfg.n_pathways, cfg.proj_dim, cfg.dropout)
        self.head = nn.Sequential(nn.LayerNorm(256), nn.Dropout(0.25), nn.Linear(256, 1))
        if state is not None:
            self.trunk.load_state_dict(state, strict=True)

    def forward_case(self, x: np.ndarray, device: torch.device) -> torch.Tensor:
        out = self.trunk(torch.from_numpy(x).to(device))
        return self.head(out["embedding"]).reshape(())


def load_fold_inputs(fold: int):
    fold_file = STEP2 / "paired_5fold.csv"
    if sha256(fold_file) != FOLD_SHA256:
        raise RuntimeError("Locked five-fold file hash mismatch")
    folds = pd.read_csv(fold_file)
    if len(folds) != 344 or folds.case_id.duplicated().any():
        raise RuntimeError("Unexpected locked-fold case coverage")
    fold_dir = ROOT / f"results/jbhi_resubmission/fold_local_rna/fold{fold}"
    fold_manifest = json.loads((fold_dir / "manifest.json").read_text())
    if fold_manifest.get("fold") != fold or fold_manifest.get("outer_fold_sha256") != FOLD_SHA256:
        raise RuntimeError(f"Fold-local RNA manifest mismatch for fold {fold}")
    genes = pd.read_csv(fold_dir / "rna_input.tsv.gz", sep="\t", index_col=0)
    targets = pd.read_csv(fold_dir / "pathway_targets.csv", index_col=0)
    cases = folds.case_id.tolist()
    if genes.shape != (344, 1024) or set(genes.index) != set(cases):
        raise RuntimeError(f"Unexpected fold-local RNA shape/coverage: {genes.shape}")
    if set(targets.index) != set(cases) or targets.shape[1] != 20:
        raise RuntimeError("Unexpected fold-local pathway target coverage")
    manifest = pd.read_csv(STEP2 / "paired_wsi_rna_case_manifest.csv")
    master = pd.read_csv(ROOT / "data/tcga_crc_multimodal_step1_20260707/tcga_crc_case_master.csv")
    master = master.set_index("case_id")
    return folds, fold_manifest, genes.loc[cases], targets.loc[cases], manifest, master


def flat_pretrain(fold, fold_manifest, genes, targets, manifest, device, out, seed, protocol_id):
    ckpt = out / "pretraining" / f"fold{fold}.pt"
    model_cfg = argparse.Namespace(
        method="align", encoder="uni2h", hidden_dim=512, embed_dim=256, n_pathways=20,
        proj_dim=128, dropout=0.25, epochs=40, batch_size=4, lr=1e-4, weight_decay=1e-4,
        temperature=0.1, align_weight=1.0, pathway_weight=0.1, ortho_weight=0.01,
        align_mode="infonce", align_queue_size=0, pathway_aware_infonce=False,
        early_stopping=True, patience=15, min_delta=1e-4, progress=False, max_patches=0,
        seed=seed,
    )
    base.molecular.set_seed(seed + 100003 * fold)
    model, gene_encoder, optimizer = base.molecular.build_models(model_cfg, 1536, 20, 1024, device)
    feature_cache = base.molecular.CaseFeatureCache(manifest, "uni2h", 0, seed, resample_each_epoch=False)
    train, val = fold_manifest["train_cases"], fold_manifest["validation_cases"]
    gene_tensor = torch.from_numpy(genes.to_numpy(np.float32)).to(device)

    def validation_loss():
        model.eval()
        gene_encoder.eval()
        weighted, total = 0.0, 0
        with torch.no_grad():
            for start in range(0, len(val), 4):
                batch = val[start:start + 4]
                image = torch.stack([
                    model(torch.from_numpy(feature_cache.get(case, resample=False)).to(device))["proj"]
                    for case in batch
                ])
                g = gene_tensor[[genes.index.get_loc(case) for case in batch]]
                loss = base.molecular.info_nce(image, gene_encoder(g), model_cfg.temperature)
                weighted += float(loss.item()) * len(batch)
                total += len(batch)
        return weighted / max(total, 1)

    order = np.arange(len(train))
    rng = np.random.default_rng(seed + fold)
    best_loss, best_epoch, bad = float("inf"), 0, 0
    best_model, best_gene = None, None
    history = []
    for epoch in range(1, model_cfg.epochs + 1):
        tick = time.monotonic()
        model.train()
        gene_encoder.train()
        rng.shuffle(order)
        losses = []
        for start in range(0, len(order), model_cfg.batch_size):
            indices = order[start:start + model_cfg.batch_size]
            batch = [train[int(i)] for i in indices]
            optimizer.zero_grad(set_to_none=True)
            image = torch.stack([
                model(torch.from_numpy(feature_cache.get(case, resample=False)).to(device))["proj"]
                for case in batch
            ])
            g = gene_tensor[[genes.index.get_loc(case) for case in batch]]
            loss = base.molecular.info_nce(image, gene_encoder(g), model_cfg.temperature)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite flat ABMIL alignment loss at fold {fold}, epoch {epoch}")
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().item()))
        val_loss = validation_loss()
        if val_loss < best_loss - model_cfg.min_delta:
            best_loss, best_epoch, bad = val_loss, epoch, 0
            best_model, best_gene = base.cpu_state(model), base.cpu_state(gene_encoder)
        else:
            bad += 1
        history.append({"fold": fold, "epoch": epoch, "train_loss": float(np.mean(losses)),
                        "validation_loss": val_loss, "best_validation_loss": best_loss,
                        "best_epoch": best_epoch, "elapsed_seconds": time.monotonic() - tick})
        write_csv(pd.DataFrame(history), out / "pretraining" / f"fold{fold}_history.csv")
        print(f"flat-ABMIL/R2P-global fold={fold} epoch={epoch}/{model_cfg.epochs} "
              f"loss={np.mean(losses):.5f} val={val_loss:.5f} best={best_loss:.5f}@{best_epoch} "
              f"bad={bad}/{model_cfg.patience}", flush=True)
        if bad >= model_cfg.patience:
            break
    if best_model is None:
        raise RuntimeError(f"No inner-validation-selected flat checkpoint for fold {fold}")
    model.load_state_dict(best_model)
    gene_encoder.load_state_dict(best_gene)
    info = {"best_epoch": best_epoch, "best_val_loss": best_loss, "stopped_epoch": epoch,
            "early_stopping": True, "selection": "minimum inner-validation symmetric InfoNCE"}
    payload = {
        "state_dict": base.cpu_state(model), "gene_state_dict": base.cpu_state(gene_encoder),
        "fold": fold, "protocol_id": protocol_id, "config": vars(model_cfg), "pretrain_info": info,
        "train_cases": train, "validation_cases": val,
    }
    save_checkpoint(payload, ckpt)
    write_json({"status": "completed", "fold": fold, "checkpoint_sha256": sha256(ckpt), **info},
               out / "pretraining" / f"fold{fold}_completion.json")
    return payload, ckpt


def regional_forward(model, cache, case, device):
    x, ids, count, centers, slides, local, _, _ = base.regional.prepare_case_region(
        cache, case, 3584.0, device, resample=False
    )
    return model(x, ids, count, centers, slides, local)


def rank_embeddings(model, cache, cases, device):
    model.eval()
    rows = []
    with torch.no_grad():
        for case in cases:
            rows.append(regional_forward(model, cache, case, device)["embedding"].detach().cpu())
    return torch.stack(rows, dim=0)


def r2p_tangle_pretrain(fold, fold_manifest, genes, manifest, device, out, seed, protocol_id):
    ckpt = out / "pretraining" / f"fold{fold}.pt"
    args = argparse.Namespace(seed=seed, r2p_variant="full")
    base.molecular.set_seed(seed + 100003 * fold)
    cfg = base.r2p_config(args)
    cfg.temperature = 0.01
    cfg.weight_decay = 0.01
    cfg.lr = 1e-4
    cfg.epochs = 100
    cfg.batch_size = 64
    cfg.patience = 0
    model, gene_encoder, _ = base.regional.build(cfg, 1536, 20, 1024, device)
    optimizer = torch.optim.AdamW(list(model.parameters()) + list(gene_encoder.parameters()),
                                  lr=cfg.lr, weight_decay=cfg.weight_decay)
    cache = base.regional.RegionFeatureCache(manifest, "uni2h", 0, seed, resample_each_epoch=False)
    train = list(fold_manifest["train_cases"])
    gene_train = genes.loc[train].to_numpy(np.float64)
    mean, std = base.molecular.zscore_fit(gene_train)
    gene_all = (genes.to_numpy(np.float64) - mean) / std
    gene_frame = pd.DataFrame(gene_all, index=genes.index, columns=genes.columns)
    rng = np.random.default_rng(seed + 20011 * fold)
    n_batches = math.ceil(len(train) / 64)
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=1e-5, total_iters=5 * n_batches)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=95 * n_batches, eta_min=1e-8
    )
    loss_fn = base.InfoNCE(temperature=0.01)
    best_rank, best_epoch = -float("inf"), 0
    history = []
    model_path = out / "pretraining" / f"fold{fold}_history.csv"
    for epoch in range(100):
        tick = time.monotonic()
        order = np.array(train, dtype=object)
        rng.shuffle(order)
        model.train()
        gene_encoder.train()
        losses = []
        for start in range(0, len(order), 64):
            batch = order[start:start + 64].tolist()
            if len(batch) < 2:
                raise RuntimeError("TANGLE effective batch has fewer than two cases")
            optimizer.zero_grad(set_to_none=True)
            cpu_rng, cuda_rng, image_proj = [], [], []
            for case in batch:
                cpu_rng.append(torch.get_rng_state())
                cuda_rng.append(torch.cuda.get_rng_state(device))
                with torch.no_grad():
                    image_proj.append(regional_forward(model, cache, case, device)["proj"].detach())
            end_cpu_rng = torch.get_rng_state()
            end_cuda_rng = torch.cuda.get_rng_state(device)
            image_leaf = torch.stack(image_proj).detach().requires_grad_(True)
            g = torch.from_numpy(gene_frame.loc[batch].to_numpy(np.float32)).to(device)
            gene_proj = gene_encoder(g)
            loss = loss_fn(query=image_leaf, positive_key=gene_proj, symmetric=True)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite TANGLE InfoNCE at fold={fold}, epoch={epoch + 1}")
            loss.backward()
            grad = image_leaf.grad.detach()
            for index, case in enumerate(batch):
                torch.set_rng_state(cpu_rng[index])
                torch.cuda.set_rng_state(cuda_rng[index], device)
                out_case = regional_forward(model, cache, case, device)
                torch.autograd.backward(out_case["proj"], grad[index])
            torch.set_rng_state(end_cpu_rng)
            torch.cuda.set_rng_state(end_cuda_rng, device)
            optimizer.step()
            (warmup if epoch <= 5 else cosine).step()
            losses.append(float(loss.detach().item()))
        representations = rank_embeddings(model, cache, train, device)
        rank = float(base.smooth_rank_measure(representations))
        if not np.isfinite(rank):
            raise RuntimeError(f"Non-finite smooth-rank at fold={fold}, epoch={epoch + 1}")
        if rank > best_rank:
            best_rank, best_epoch = rank, epoch + 1
            save_checkpoint({
                "state_dict": base.cpu_state(model), "gene_state_dict": base.cpu_state(gene_encoder),
                "fold": fold, "best_epoch": best_epoch, "best_train_smooth_rank": best_rank,
                "config": vars(cfg), "gene_mean": mean, "gene_std": std,
                "train_cases": train, "validation_cases_unused": fold_manifest["validation_cases"],
                "protocol_id": protocol_id,
            }, ckpt)
        record = {"fold": fold, "epoch": epoch + 1, "loss": float(np.mean(losses)),
                  "train_smooth_rank": rank, "best_smooth_rank": best_rank,
                  "best_epoch": best_epoch, "elapsed_seconds": time.monotonic() - tick}
        history.append(record)
        write_csv(pd.DataFrame(history), model_path)
        print(f"R2P-hier/TANGLE fold={fold} epoch={epoch + 1}/100 loss={np.mean(losses):.5f} "
              f"smooth_rank={rank:.3f} best={best_rank:.3f}@{best_epoch} "
              f"sec={record['elapsed_seconds']:.1f}", flush=True)
    if not ckpt.is_file():
        raise RuntimeError("No selected pretraining checkpoint")
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    if payload["protocol_id"] != protocol_id:
        raise RuntimeError("Selected checkpoint protocol ID mismatch")
    write_json({"status": "completed", "fold": fold, "checkpoint_sha256": sha256(ckpt),
                "selected_epoch": payload["best_epoch"], "selection": "maximum training smooth rank"},
               out / "pretraining" / f"fold{fold}_completion.json")
    return payload, ckpt


def predict(model, features, cases, device, regression, center, scale, r2p):
    model.eval()
    pred = []
    with torch.no_grad():
        for case in cases:
            if r2p:
                value = model.forward_case(features, case, device)
            else:
                value = model.forward_case(features.get(case), device)
            value = float(value.item())
            pred.append(value * scale + center if regression else float(torch.sigmoid(torch.tensor(value))))
    return np.asarray(pred, dtype=float)


def finetune_task(args, fold, task, task_index, folds, master, features, device, out, pretrained, pretrain_path):
    regression = task == "tmb_continuous"
    labels = (np.log1p(pd.to_numeric(master[base.continuous.TARGET_COL], errors="coerce")) if regression
              else pd.to_numeric(master[base.strict_eval.BINARY_TASKS[task]], errors="coerce"))
    labels = pd.Series(labels.to_numpy(), index=master.index)
    outer_train = folds.loc[folds.fold != fold, "case_id"].tolist()
    heldout = [c for c in folds.loc[folds.fold == fold, "case_id"] if pd.notna(labels.loc[c])]
    if regression:
        train, val = base.continuous.split_regression_val(outer_train, labels, 0.15, args.seed + 701 * fold)
    else:
        train, val = base.downstream.split_label_val(outer_train, labels, 0.15, args.seed + 7001 * fold)
    if set(train) & set(val) or (set(train) | set(val)) & set(heldout):
        raise RuntimeError("Downstream patient partition overlap")
    base.molecular.set_seed(args.seed + 100003 * fold + 7919 * task_index)
    is_r2p = args.arm == "r2p_hier_tangle_schedule"
    if is_r2p:
        model = base.R2PTaskModel(argparse.Namespace(seed=args.seed, r2p_variant="full"), pretrained, device).to(device)
    else:
        model = FlatR2PTaskModel(pretrained["state_dict"]).to(device)
    y_train = labels.loc[train].to_numpy(np.float32)
    y_test = labels.loc[heldout].to_numpy(float)
    center = float(y_train.mean()) if regression else 0.0
    scale = float(y_train.std() or 1.0) if regression else 1.0
    targets = (y_train - center) / scale if regression else y_train
    if regression:
        loss_fn = nn.MSELoss()
    else:
        pos, neg = max(1, int(y_train.sum())), max(1, len(y_train) - int(y_train.sum()))
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg / pos, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-4)
    rng = np.random.default_rng(args.seed + 10007 * fold)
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
                value = model.forward_case(features, case, device) if is_r2p else model.forward_case(features.get(case), device)
                target = torch.tensor(float(targets[int(index)]), dtype=torch.float32, device=device)
                loss = loss_fn(value, target)
                (loss / len(take)).backward()
                losses.append(float(loss.item()))
            optimizer.step()
        val_pred = predict(model, features, val, device, regression, center, scale, is_r2p)
        val_true = labels.loc[val].to_numpy(float)
        score = float(spearmanr(val_true, val_pred)[0]) if regression else float(roc_auc_score(val_true, val_pred))
        if not np.isfinite(score):
            raise RuntimeError(f"Invalid validation metric {task}/fold{fold}")
        if score > best_score + 1e-4:
            best_score, best_epoch, bad = score, epoch, 0
            best_state = base.cpu_state(model)
        else:
            bad += 1
        history.append({"fold": fold, "task": task, "epoch": epoch, "train_loss": float(np.mean(losses)),
                        "validation_score": score, "best_score": best_score, "best_epoch": best_epoch,
                        "elapsed_seconds": time.monotonic() - tick})
        print(f"{args.arm}/{task}/fold={fold} epoch={epoch} loss={np.mean(losses):.5f} "
              f"val={score:.5f} best={best_score:.5f}@{best_epoch} bad={bad}/8", flush=True)
        if bad >= 8:
            break
    if best_state is None:
        raise RuntimeError(f"No selected downstream checkpoint: {task}/fold{fold}")
    model.load_state_dict(best_state)
    test_pred = predict(model, features, heldout, device, regression, center, scale, is_r2p)
    if regression:
        metrics = {"pearson": float(pearsonr(y_test, test_pred)[0]),
                   "spearman": float(spearmanr(y_test, test_pred)[0]),
                   "rmse": float(np.sqrt(np.mean((y_test - test_pred) ** 2)))}
        pred_frame = pd.DataFrame({"y_true_log1p": y_test, "pred_log1p": test_pred})
    else:
        metrics = {"auc": float(roc_auc_score(y_test, test_pred))}
        pred_frame = pd.DataFrame({"y_true": y_test.astype(int), "score": test_pred})
    metric_rows = [{"arm": args.arm, "task": task, "fold": fold, "metric": k, "value": v,
                    "n_test": len(heldout), "best_epoch": best_epoch,
                    "n_positive_test": int(y_test.sum()) if not regression else None} for k, v in metrics.items()]
    prediction_frame = pd.DataFrame({"arm": args.arm, "task": task, "fold": fold, "case_id": heldout})
    prediction_frame = pd.concat([prediction_frame, pred_frame], axis=1)
    checkpoint = out / "fold_checkpoints" / f"{task}_fold{fold}.pt"
    save_checkpoint({"state_dict": best_state, "arm": args.arm, "task": task, "fold": fold,
                     "protocol_id": args.protocol_id, "seed": args.seed + 100003 * fold + 7919 * task_index,
                     "best_epoch": best_epoch, "best_validation_score": best_score,
                     "train_cases": train, "validation_cases": val, "test_cases": heldout,
                     "pretrain_checkpoint": str(pretrain_path), "pretrain_sha256": sha256(pretrain_path),
                     "target_center": center, "target_scale": scale}, checkpoint)
    write_csv(pd.DataFrame(history), out / "fold_outputs" / f"{task}_fold{fold}_history.csv")
    return metric_rows, prediction_frame


def smoke_training_paths(device):
    folds, fold_manifest, genes, _, wsi_manifest, _ = load_fold_inputs(0)
    cases = fold_manifest["train_cases"][:2]
    if len(cases) != 2:
        raise RuntimeError("Smoke test needs two inner-training patients")

    base.molecular.set_seed(173)
    flat = base.molecular.GatedAttentionMIL(1536, 512, 256, 20, 128, 0.25).to(device)
    flat_gene = base.molecular.GeneEncoder(1024, 512, 128, 0.25).to(device)
    flat_cache = base.molecular.CaseFeatureCache(wsi_manifest, "uni2h", 0, 173, resample_each_epoch=False)
    flat_out = [flat(torch.from_numpy(flat_cache.get(case, resample=False)).to(device)) for case in cases]
    flat_gene_out = flat_gene(torch.from_numpy(genes.loc[cases].to_numpy(np.float32)).to(device))
    flat_loss = base.molecular.info_nce(torch.stack([x["proj"] for x in flat_out]), flat_gene_out, 0.1)
    flat_loss.backward()
    if not torch.isfinite(flat_loss) or not any(p.grad is not None for p in flat.parameters()):
        raise RuntimeError("Flat ABMIL/global InfoNCE smoke failed")
    print(f"SMOKE flat ABMIL/R2P-global passed; loss={flat_loss.item():.5f}", flush=True)
    del flat, flat_gene, flat_out, flat_gene_out, flat_cache
    torch.cuda.empty_cache()

    base.molecular.set_seed(271)
    cfg = base.r2p_config(argparse.Namespace(seed=271, r2p_variant="full"))
    region_model, region_gene, _ = base.regional.build(cfg, 1536, 20, 1024, device)
    region_cache = base.regional.RegionFeatureCache(wsi_manifest, "uni2h", 0, 271, resample_each_epoch=False)
    cpu_rng, cuda_rng, projections = [], [], []
    region_model.train()
    region_gene.train()
    for case in cases:
        cpu_rng.append(torch.get_rng_state())
        cuda_rng.append(torch.cuda.get_rng_state(device))
        with torch.no_grad():
            projections.append(regional_forward(region_model, region_cache, case, device)["proj"].detach())
    end_cpu, end_cuda = torch.get_rng_state(), torch.cuda.get_rng_state(device)
    leaf = torch.stack(projections).detach().requires_grad_(True)
    gene = region_gene(torch.from_numpy(genes.loc[cases].to_numpy(np.float32)).to(device))
    loss = base.InfoNCE(temperature=0.01)(query=leaf, positive_key=gene, symmetric=True)
    loss.backward()
    grad = leaf.grad.detach()
    for i, case in enumerate(cases):
        torch.set_rng_state(cpu_rng[i])
        torch.cuda.set_rng_state(cuda_rng[i], device)
        output = regional_forward(region_model, region_cache, case, device)
        torch.autograd.backward(output["proj"], grad[i])
    torch.set_rng_state(end_cpu)
    torch.cuda.set_rng_state(end_cuda, device)
    if not torch.isfinite(loss) or not any(p.grad is not None for p in region_model.parameters()):
        raise RuntimeError("Hierarchical R2P/TANGLE gradient-cache smoke failed")
    print(f"SMOKE R2P hierarchy/TANGLE gradient-cache passed; loss={loss.item():.5f}; "
          f"peak_cuda={torch.cuda.max_memory_allocated(device)}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=["flat_abmil_r2p_global", "r2p_hier_tangle_schedule"], required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--seed", type=int, default=20260715)
    parser.add_argument("--tasks", nargs="+", default=["msi_mantis", "tmb_continuous"],
                        choices=["msi_mantis", "tmb_continuous"])
    parser.add_argument("--smoke", action="store_true", help="run two-patient architecture/gradient smoke only")
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("W3-1 training requires the approved idle GPU")
    if args.smoke:
        smoke_training_paths(device)
        return
    out = Path(args.out_dir)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty output directory: {out}")
    out.mkdir(parents=True, exist_ok=True)
    protocol = {
        "experiment": "W3-1 architecture-by-pretraining-schedule crossed comparison",
        "arm": args.arm, "encoder": "frozen UNI2-h features, 1536 dimensions",
        "outer_fold_sha256": FOLD_SHA256, "seed": args.seed, "tasks": args.tasks,
        "downstream": {"epochs": 30, "batch_size": 4, "lr": 5e-5, "weight_decay": 1e-4,
                       "patience": 8, "inner_validation_fraction": 0.15,
                       "selection": "MSI AUROC or continuous TMB Spearman on inner validation"},
        "flat_abmil_r2p_global": {
            "architecture": "gated ABMIL, 512 hidden / 256 embedding / 128 projection",
            "objective": "symmetric slide-RNA InfoNCE only; no region/pathway loss",
            "schedule": "R2P global alignment schedule: 40 epochs, effective batch 4, temperature 0.1, AdamW lr 1e-4 wd 1e-4, minimum inner-validation molecular loss",
        },
        "r2p_hier_tangle_schedule": {
            "architecture": "full R2P hierarchical region MIL; same fold-local 20-pathway prototypes",
            "objective": "official symmetric TANGLE InfoNCE at temperature 0.01",
            "schedule": "100 epochs, effective batch 64 via exact gradient cache, AdamW lr 1e-4 wd 0.01, maximum training smooth-rank checkpoint selection",
            "gradient_cache": "detached image projections form the full 64x64 contrastive loss; cached gradients are replayed through independent patient forwards with saved/restored RNG states before one optimizer step",
        },
        "external_cohorts": "not evaluated in this training run",
        "no_target_cohort_fit": True,
        "source_script_sha256": sha256(Path(__file__)),
        "trainer_script_sha256": sha256(Path(base.__file__)),
    }
    args.protocol_id = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    protocol["protocol_id"] = args.protocol_id
    write_json(protocol, out / "protocol.json")
    status = {"status": "running", "arm": args.arm, "device": str(device), "folds_completed": [],
              "started_at_unix": time.time(), "protocol_id": args.protocol_id}
    write_json(status, out / "run_status.json")
    all_metrics, all_predictions = [], []
    try:
        for fold in range(5):
            folds, fold_manifest, genes, targets, wsi_manifest, master = load_fold_inputs(fold)
            features = base.PatientFeatures(wsi_manifest)
            if args.arm == "r2p_hier_tangle_schedule":
                features.region_cache = base.regional.RegionFeatureCache(wsi_manifest, "uni2h", 0, args.seed,
                                                                         resample_each_epoch=False)
            if args.arm == "flat_abmil_r2p_global":
                pretrained, pretrain_path = flat_pretrain(fold, fold_manifest, genes, targets,
                                                          wsi_manifest, device, out, args.seed,
                                                          args.protocol_id)
            else:
                pretrained, pretrain_path = r2p_tangle_pretrain(fold, fold_manifest, genes, wsi_manifest,
                                                                device, out, args.seed, args.protocol_id)
            for index, task in enumerate(args.tasks):
                mrows, preds = finetune_task(args, fold, task, index, folds, master, features, device,
                                             out, pretrained, pretrain_path)
                all_metrics.extend(mrows)
                all_predictions.append(preds)
            status["folds_completed"].append(fold)
            status["completed_tasks"] = [f"{task}_fold{fold}" for task in args.tasks]
            write_csv(pd.DataFrame(all_metrics), out / "metrics.csv")
            write_csv(pd.concat(all_predictions, ignore_index=True), out / "predictions.csv")
            write_json(status, out / "run_status.json")
            print(f"W3-1 {args.arm}: completed fold {fold}/4", flush=True)
        metric_frame = pd.DataFrame(all_metrics)
        summaries = []
        for (task, metric), frame in metric_frame.groupby(["task", "metric"]):
            values = frame.value.to_numpy(float)
            summaries.append({"arm": args.arm, "task": task, "metric": metric,
                              "fold_mean": float(values.mean()),
                              "fold_sd": float(values.std(ddof=1)), "n_folds": int(len(values))})
        write_csv(pd.DataFrame(summaries), out / "summary.csv")
        status.update({"status": "completed", "completed_at_unix": time.time(), "n_prediction_rows": int(sum(len(x) for x in all_predictions)),
                       "n_metric_rows": len(all_metrics)})
        write_json(status, out / "run_status.json")
        write_json({"status": "completed", "summary": summaries, "protocol_id": args.protocol_id},
                   out / "summary.json")
    except Exception as exc:
        status.update({"status": "failed", "failed_at_unix": time.time(), "error": repr(exc),
                       "traceback": traceback.format_exc()})
        write_json(status, out / "run_status.json")
        raise


if __name__ == "__main__":
    main()
