#!/usr/bin/env python3
"""R2P effective-batch sensitivity with exact projection-gradient caching."""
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
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

ROOT = Path(os.environ.get("DATA_ROOT", ".")) / "CRC"
PROJECT = ROOT / "projects/02_tcga_multimodal_mol_guided"
REVISION = ROOT / "results/jbhi_major_revision_20261214"
FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
GPU_INDEX = 4
GPU_UUID = "GPU-d7b6159f-317b-3293-0ae7-f0b131e28f9a"
GRID_SIZE = 3584.0
BATCH_SIZES = (4, 16, 32, 64)
sys.path[:0] = [str(REVISION / "scripts"), str(PROJECT / "scripts"),
                str(PROJECT / "scripts/jbhi_resubmission"), str(PROJECT), str(ROOT)]

import train_foldlocal_jbhi_models as base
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


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, index=False, float_format="%.12g")
    temp.replace(path)


def save_checkpoint(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".pt.tmp")
    torch.save(payload, temp)
    temp.replace(path)


def make_batches(order: np.ndarray, batch_size: int) -> list[np.ndarray]:
    batches = [order[i:i + batch_size] for i in range(0, len(order), batch_size)]
    if batches and len(batches[-1]) == 1:
        if len(batches) < 2 or len(batches[-2]) <= 2:
            raise RuntimeError("Cannot form a contrastive batch of at least two cases")
        batches[-1] = np.concatenate([batches[-2][-1:], batches[-1]])
        batches[-2] = batches[-2][:-1]
    if any(len(batch) < 2 or len(batch) > batch_size for batch in batches):
        raise RuntimeError(f"Invalid effective-batch partition for B={batch_size}")
    return batches


def cached_batch_backward(cfg, model, gene_encoder, cache, cases, pathway_targets,
                          gene_targets, device) -> dict:
    """Accumulate exact gradients for full-batch InfoNCE plus separable R2P losses."""
    cpu_rng, cuda_rng, projections = [], [], []
    for case in cases:
        cpu_rng.append(torch.get_rng_state())
        cuda_rng.append(torch.cuda.get_rng_state(device))
        with torch.no_grad():
            output = w3.regional_forward(model, cache, case, device)
            projections.append(output["proj"].detach())
    image_leaf = torch.stack(projections).detach().requires_grad_(True)
    gene_projection = gene_encoder(gene_targets)
    end_cpu_rng = torch.get_rng_state()
    end_cuda_rng = torch.cuda.get_rng_state(device)
    align_loss = base.molecular.info_nce(image_leaf, gene_projection, cfg.temperature)
    if not torch.isfinite(align_loss):
        raise RuntimeError("Non-finite cached InfoNCE loss")
    align_loss.backward()
    cached_grad = image_leaf.grad.detach()

    pathway_loss_sum = 0.0
    for i, case in enumerate(cases):
        torch.set_rng_state(cpu_rng[i])
        torch.cuda.set_rng_state(cuda_rng[i], device)
        x, region_id, n_regions, centers, region_slide, local, _, _ = base.regional.prepare_case_region(
            cache, case, cfg.grid_size, device, resample=None
        )
        output = model(x, region_id, n_regions, centers, region_slide, local)
        pathway_loss = F.mse_loss(output["pathway"], pathway_targets[i])
        pathway_loss_sum += float(pathway_loss.detach().item())
        objective = (output["proj"] * cached_grad[i]).sum()
        objective = objective + cfg.pathway_weight * pathway_loss / len(cases)
        objective.backward()

    torch.set_rng_state(end_cpu_rng)
    torch.cuda.set_rng_state(end_cuda_rng, device)
    orth_loss = base.regional.orthogonality_penalty(model.pathway_proto)
    if cfg.ortho_weight > 0:
        (cfg.ortho_weight * orth_loss).backward()
    pathway_loss_mean = pathway_loss_sum / len(cases)
    total = align_loss.detach() + cfg.pathway_weight * pathway_loss_mean + cfg.ortho_weight * orth_loss.detach()
    return {"loss": float(total.item()), "align_loss": float(align_loss.detach().item()),
            "pathway_loss": float(pathway_loss_mean), "ortho": float(orth_loss.detach().item())}


def gradient_equivalence_smoke(device) -> dict:
    folds, fold_manifest, genes, targets, wsi_manifest, _ = w3.load_fold_inputs(0)
    cases = fold_manifest["train_cases"][:2]
    cfg = base.r2p_config(SimpleNamespace(seed=771, r2p_variant="full"))
    cfg.batch_size = 2
    cache = base.regional.RegionFeatureCache(wsi_manifest, "uni2h", 0, 771, resample_each_epoch=False)
    pathways = torch.from_numpy(targets.loc[cases].to_numpy(np.float32)).to(device)
    gene_values = torch.from_numpy(genes.loc[cases].to_numpy(np.float32)).to(device)
    model_a, gene_a, _ = base.regional.build(cfg, 1536, 20, 1024, device)
    model_b, gene_b, _ = base.regional.build(cfg, 1536, 20, 1024, device)
    model_b.load_state_dict(base.cpu_state(model_a), strict=True)
    gene_b.load_state_dict(base.cpu_state(gene_a), strict=True)

    torch.manual_seed(99231)
    torch.cuda.manual_seed_all(99231)
    loss_a, *_ = base.regional.compute_batch_loss(
        cfg, model_a, gene_a, cache, cases, pathways, gene_values, device, resample=False
    )
    loss_a.backward()
    grad_a = {f"model.{n}": p.grad.detach().clone() for n, p in model_a.named_parameters() if p.grad is not None}
    grad_a.update({f"gene.{n}": p.grad.detach().clone() for n, p in gene_a.named_parameters() if p.grad is not None})

    model_b.zero_grad(set_to_none=True)
    gene_b.zero_grad(set_to_none=True)
    torch.manual_seed(99231)
    torch.cuda.manual_seed_all(99231)
    cached = cached_batch_backward(cfg, model_b, gene_b, cache, cases, pathways, gene_values, device)
    grad_b = {f"model.{n}": p.grad.detach().clone() for n, p in model_b.named_parameters() if p.grad is not None}
    grad_b.update({f"gene.{n}": p.grad.detach().clone() for n, p in gene_b.named_parameters() if p.grad is not None})
    if set(grad_a) != set(grad_b):
        raise RuntimeError("Eager/cached gradient parameter coverage differs")
    differences = [float((grad_a[name] - grad_b[name]).abs().max().item()) for name in grad_a]
    max_abs = max(differences, default=0.0)
    loss_diff = abs(float(loss_a.detach().item()) - cached["loss"])
    if max_abs > 2e-5 or loss_diff > 2e-6:
        raise RuntimeError(f"Gradient-cache equivalence failed: max_abs={max_abs}, loss_diff={loss_diff}")
    del model_a, model_b, gene_a, gene_b, cache
    torch.cuda.empty_cache()
    return {"status": "PASS", "batch_size": 2, "cases": len(cases),
            "eager_loss": float(loss_a.detach().item()), "cached_loss": cached["loss"],
            "loss_abs_difference": loss_diff, "max_parameter_gradient_abs_difference": max_abs,
            "n_parameters_checked": len(grad_a)}


def pretrain_batch_size(batch_size: int, fold: int, fold_manifest: dict, genes: pd.DataFrame,
                        targets: pd.DataFrame, wsi_manifest: pd.DataFrame, device,
                        out: Path, seed: int, protocol_id: str):
    ckpt = out / "pretraining" / f"fold{fold}.pt"
    base.molecular.set_seed(seed + 100003 * fold)
    cfg = base.r2p_config(SimpleNamespace(seed=seed, r2p_variant="full"))
    cfg.batch_size = int(batch_size)
    cfg.epochs = 40
    cfg.patience = 15
    cfg.min_delta = 1e-4
    model, gene_encoder, optimizer = base.regional.build(cfg, 1536, 20, 1024, device)
    cache = base.regional.RegionFeatureCache(wsi_manifest, "uni2h", 0, seed,
                                             resample_each_epoch=False)
    train = list(fold_manifest["train_cases"])
    val = list(fold_manifest["validation_cases"])
    p_train = torch.from_numpy(targets.loc[train].to_numpy(np.float32)).to(device)
    p_val = torch.from_numpy(targets.loc[val].to_numpy(np.float32)).to(device)
    g_train = torch.from_numpy(genes.loc[train].to_numpy(np.float32)).to(device)
    g_val = torch.from_numpy(genes.loc[val].to_numpy(np.float32)).to(device)
    rng = np.random.default_rng(seed + 20011 * fold)
    best_loss, best_epoch, bad_epochs = float("inf"), 0, 0
    best_model, best_gene = None, None
    history = []
    for epoch in range(1, cfg.epochs + 1):
        tick = time.monotonic()
        cache.set_epoch(epoch)
        order = np.arange(len(train))
        rng.shuffle(order)
        model.train()
        gene_encoder.train()
        epoch_batches = make_batches(order, batch_size)
        losses = []
        for batch_indices in epoch_batches:
            cases = [train[int(i)] for i in batch_indices]
            pathway_targets = p_train[batch_indices]
            gene_targets = g_train[batch_indices]
            optimizer.zero_grad(set_to_none=True)
            record = cached_batch_backward(cfg, model, gene_encoder, cache, cases,
                                           pathway_targets, gene_targets, device)
            optimizer.step()
            losses.append(record)
        val_record = base.regional.evaluate_region_loss(
            cfg, model, gene_encoder, cache, val, p_val, g_val, device
        )
        current = float(val_record["val_loss"])
        if current < best_loss - cfg.min_delta:
            best_loss, best_epoch, bad_epochs = current, epoch, 0
            best_model, best_gene = base.cpu_state(model), base.cpu_state(gene_encoder)
        else:
            bad_epochs += 1
        history.append({"fold": fold, "batch_size": batch_size, "epoch": epoch,
                        "train_loss": float(np.mean([x["loss"] for x in losses])),
                        "train_align_loss": float(np.mean([x["align_loss"] for x in losses])),
                        "train_pathway_loss": float(np.mean([x["pathway_loss"] for x in losses])),
                        "train_ortho": float(np.mean([x["ortho"] for x in losses])),
                        **val_record, "best_val_loss": best_loss, "best_epoch": best_epoch,
                        "bad_epochs": bad_epochs, "elapsed_seconds": time.monotonic() - tick})
        write_csv(pd.DataFrame(history), out / "pretraining" / f"fold{fold}_history.csv")
        print(f"W3-2 B={batch_size} fold={fold} epoch={epoch}/{cfg.epochs} "
              f"train={history[-1]['train_loss']:.5f} val={current:.5f} "
              f"best={best_loss:.5f}@{best_epoch} bad={bad_epochs}/{cfg.patience} "
              f"sec={history[-1]['elapsed_seconds']:.1f}", flush=True)
        if bad_epochs >= cfg.patience:
            break
    if best_model is None or best_gene is None:
        raise RuntimeError(f"No inner-validation-selected checkpoint for B={batch_size}, fold={fold}")
    model.load_state_dict(best_model, strict=True)
    gene_encoder.load_state_dict(best_gene, strict=True)
    payload = {"state_dict": best_model, "gene_state_dict": best_gene, "fold": fold,
               "batch_size": batch_size, "config": vars(cfg), "best_epoch": best_epoch,
               "best_validation_loss": best_loss, "train_cases": train,
               "validation_cases": val, "protocol_id": protocol_id,
               "selection": "minimum inner-validation joint R2P loss"}
    save_checkpoint(payload, ckpt)
    write_json(out / "pretraining" / f"fold{fold}_completion.json",
               {"status": "completed", "fold": fold, "batch_size": batch_size,
                "checkpoint_sha256": sha256(ckpt), "best_epoch": best_epoch,
                "best_validation_loss": best_loss})
    return payload, ckpt, cache, model, gene_encoder


@torch.no_grad()
def retrieval_metrics(model, gene_encoder, cache, genes, heldout, fold, batch_size, device):
    model.eval()
    gene_encoder.eval()
    images = []
    for case in heldout:
        images.append(w3.regional_forward(model, cache, case, device)["proj"].detach())
    image = F.normalize(torch.stack(images), dim=1)
    gene_input = torch.from_numpy(genes.loc[heldout].to_numpy(np.float32)).to(device)
    gene = F.normalize(gene_encoder(gene_input), dim=1)
    sim = image @ gene.t()
    ranked = torch.argsort(sim, dim=1, descending=True, stable=True)
    correct = torch.arange(len(heldout), device=device)
    ranks = (ranked == correct[:, None]).nonzero(as_tuple=False)[:, 1] + 1
    rows = []
    for i, case in enumerate(heldout):
        rows.append({"batch_size": batch_size, "fold": fold, "case_id": case,
                     "correct_rank": int(ranks[i].item()),
                     "positive_similarity": float(sim[i, i].item())})
    metric_rows = [{"batch_size": batch_size, "fold": fold,
                    "task": "slide_to_rna_retrieval", "metric": f"recall@{k}",
                    "value": float((ranks <= k).float().mean().item()),
                    "n_test": len(heldout)} for k in (1, 5, 10)]
    return rows, metric_rows


def finetune_task(batch_size, fold, task, task_index, folds, master, features,
                  device, out, pretrained, pretrain_path, seed, protocol_id):
    regression = task == "tmb_continuous"
    labels = (np.log1p(pd.to_numeric(master[base.continuous.TARGET_COL], errors="coerce")) if regression
              else pd.to_numeric(master[base.strict_eval.BINARY_TASKS[task]], errors="coerce"))
    labels = pd.Series(labels.to_numpy(), index=master.index)
    outer_train = folds.loc[folds.fold != fold, "case_id"].tolist()
    heldout = [c for c in folds.loc[folds.fold == fold, "case_id"] if pd.notna(labels.loc[c])]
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
        print(f"W3-2 B={batch_size} {task} fold={fold} epoch={epoch} val={score:.5f} "
              f"best={best_score:.5f}@{best_epoch} bad={bad}/8", flush=True)
        if bad >= 8:
            break
    if best_state is None:
        raise RuntimeError(f"No selected downstream checkpoint: B={batch_size}/{task}/fold{fold}")
    model.load_state_dict(best_state, strict=True)
    test_pred = w3.predict(model, features, heldout, device, regression, center, scale, r2p=True)
    if regression:
        metric_values = {"pearson": float(pearsonr(y_test, test_pred)[0]),
                         "spearman": float(spearmanr(y_test, test_pred)[0]),
                         "rmse": float(np.sqrt(np.mean((y_test - test_pred) ** 2)))}
    else:
        metric_values = {"auroc": float(roc_auc_score(y_test, test_pred))}
    rows = [{"arm": f"r2p_batch{batch_size}", "batch_size": batch_size,
             "task": task, "fold": fold, "metric": name, "value": value,
             "n_test": len(heldout), "best_epoch": best_epoch,
             "n_positive": int(y_test.sum()) if not regression else None}
            for name, value in metric_values.items()]
    pred = pd.DataFrame({"arm": f"r2p_batch{batch_size}", "batch_size": batch_size,
                         "task": task, "fold": fold, "case_id": heldout,
                         "truth": y_test, "prediction": test_pred,
                         "best_epoch": best_epoch})
    checkpoint = out / "fold_checkpoints" / f"{task}_fold{fold}.pt"
    save_checkpoint({"state_dict": best_state, "arm": f"r2p_batch{batch_size}",
                     "task": task, "fold": fold, "batch_size": batch_size,
                     "protocol_id": protocol_id, "best_epoch": best_epoch,
                     "best_validation_score": best_score, "train_cases": train,
                     "validation_cases": val, "test_cases": heldout,
                     "pretrain_checkpoint": str(pretrain_path),
                     "pretrain_sha256": sha256(pretrain_path),
                     "target_center": center, "target_scale": scale}, checkpoint)
    write_csv(pd.DataFrame(history), out / "fold_outputs" / f"{task}_fold{fold}_history.csv")
    return rows, pred


def summarize(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (task, metric), frame in metrics.groupby(["task", "metric"], sort=True):
        values = frame.value.to_numpy(float)
        rows.append({"task": task, "metric": metric, "fold_mean": float(values.mean()),
                     "fold_sd": float(values.std(ddof=1)), "n_folds": int(len(values))})
    return pd.DataFrame(rows)


def hash_tree(root: Path) -> dict[str, str]:
    hashes = {}
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.name != "integrity_audit.json"):
        hashes[str(path.relative_to(root))] = sha256(path)
    return hashes


def run_batch(batch_size: int, args, device, root_protocol: dict) -> dict:
    out = Path(args.out_root) / f"batch_{batch_size}"
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty batch output: {out}")
    out.mkdir(parents=True, exist_ok=True)
    protocol = {**root_protocol, "effective_batch_size": batch_size,
                "batching": "Full batches of the requested size; a final singleton is moved to the preceding batch so every InfoNCE batch has at least two cases.",
                "selection": "Minimum inner-validation joint R2P loss, patience 15, min_delta 1e-4.",
                "gradient_cache": "Full-batch symmetric InfoNCE is differentiated on detached slide projections; per-case forwards replay saved CPU/CUDA RNG states to backpropagate exact slide-projection gradients plus separable pathway loss; orthogonality gradient is applied once per batch."}
    protocol["protocol_id"] = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    write_json(out / "protocol.json", protocol)
    status = {"status": "running", "batch_size": batch_size,
              "protocol_id": protocol["protocol_id"], "completed_folds": [],
              "started_at_unix": time.time()}
    write_json(out / "run_status.json", status)
    all_metrics, all_predictions, all_retrieval = [], [], []
    try:
        for fold in range(5):
            folds, fold_manifest, genes, targets, wsi_manifest, master = w3.load_fold_inputs(fold)
            pretrained, pre_path, cache, model, gene_encoder = pretrain_batch_size(
                batch_size, fold, fold_manifest, genes, targets, wsi_manifest,
                device, out, args.seed, protocol["protocol_id"]
            )
            heldout = folds.loc[folds.fold.eq(fold), "case_id"].astype(str).tolist()
            retrieval_rows, retrieval_metric_rows = retrieval_metrics(
                model, gene_encoder, cache, genes, heldout, fold, batch_size, device
            )
            all_retrieval.extend(retrieval_rows)
            all_metrics.extend(retrieval_metric_rows)
            features = base.PatientFeatures(wsi_manifest)
            features.region_cache = cache
            for task_index, task in enumerate(("msi_mantis", "tmb_continuous")):
                metric_rows, prediction_frame = finetune_task(
                    batch_size, fold, task, task_index, folds, master, features,
                    device, out, pretrained, pre_path, args.seed, protocol["protocol_id"]
                )
                all_metrics.extend(metric_rows)
                all_predictions.append(prediction_frame)
            status["completed_folds"].append(fold)
            status["completed_tasks"] = ["msi_mantis", "tmb_continuous"]
            write_csv(pd.DataFrame(all_metrics), out / "metrics.csv")
            write_csv(pd.concat(all_predictions, ignore_index=True), out / "predictions.csv")
            write_csv(pd.DataFrame(all_retrieval), out / "retrieval_predictions.csv")
            write_json(out / "run_status.json", status)
            del model, gene_encoder, cache, features, pretrained
            torch.cuda.empty_cache()
            print(f"W3-2 B={batch_size}: completed fold {fold}/4", flush=True)
        metric_frame = pd.DataFrame(all_metrics)
        summary = summarize(metric_frame)
        write_csv(summary, out / "summary.csv")
        status.update({"status": "completed", "completed_at_unix": time.time(),
                       "n_prediction_rows": int(sum(len(x) for x in all_predictions)),
                       "n_retrieval_rows": len(all_retrieval),
                       "n_metric_rows": len(metric_frame)})
        write_json(out / "run_status.json", status)
        write_json(out / "summary.json", {"status": "completed", "batch_size": batch_size,
                    "summary": json.loads(summary.to_json(orient="records")),
                    "protocol_id": protocol["protocol_id"],
                    "n_prediction_rows": status["n_prediction_rows"],
                    "n_retrieval_rows": status["n_retrieval_rows"]})
        hashes = hash_tree(out)
        write_json(out / "integrity_audit.json", {"status": "W3_2_BATCH_OUTPUT_HASHED",
                    "batch_size": batch_size, "protocol_id": protocol["protocol_id"],
                    "n_artifacts": len(hashes), "artifact_sha256": hashes})
        return {"batch_size": batch_size, "status": "completed", "summary": summary}
    except Exception as exc:
        status.update({"status": "failed", "failed_at_unix": time.time(),
                       "error": repr(exc), "traceback": traceback.format_exc()})
        write_json(out / "run_status.json", status)
        raise


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-root", required=True)
    parser.add_argument("--seed", type=int, default=20260715)
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=list(BATCH_SIZES), choices=BATCH_SIZES)
    parser.add_argument("--smoke", action="store_true", help="compare eager and cached full-R2P gradients on two patients")
    args = parser.parse_args()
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
    if args.smoke:
        print(json.dumps(gradient_equivalence_smoke(device), indent=2), flush=True)
        return

    root = Path(args.out_root)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty W3-2 output root: {root}")
    if sha256(ROOT / "data/tcga_crc_multimodal_step2_20260717_hallmark20_hvg_exclude_bad25/paired_5fold.csv") != FOLD_SHA256:
        raise RuntimeError("Locked five-fold hash mismatch")
    root.mkdir(parents=True, exist_ok=True)
    root_protocol = {
        "experiment": "W3-2 R2P effective InfoNCE batch-size sensitivity",
        "reviewer_item": "R2-M3",
        "encoder": "frozen UNI2-h features, 1536 dimensions",
        "outer_fold_sha256": FOLD_SHA256, "seed": args.seed,
        "batch_sizes": args.batch_sizes, "epochs": 40,
        "architecture": "full R2P RegionHierPathwayMIL; no architecture or loss-weight changes",
        "loss": "joint symmetric slide-RNA InfoNCE (temperature 0.1), 20-pathway MSE (weight 0.1), and prototype orthogonality penalty (weight 0.01)",
        "optimizer": "AdamW, lr=1e-4, weight_decay=1e-4",
        "inner_validation": "minimum joint R2P loss, 15-epoch patience, min_delta=1e-4",
        "downstream": "same five-fold inner-validation MSI and continuous-TMB fine-tuning protocol as W3-1",
        "retrieval": "within each held-out outer fold, rank paired held-out RNA embeddings for each slide projection; cosine similarity after L2 normalization; report Recall@1/5/10",
        "target_cohort_fit": False,
        "source_script_sha256": sha256(Path(__file__)),
        "trainer_script_sha256": sha256(Path(base.__file__)),
    }
    write_json(root / "protocol.json", root_protocol)
    write_json(root / "run_status.json", {"status": "running", "batch_sizes": args.batch_sizes,
                                             "completed_batch_sizes": [], "started_at_unix": time.time()})
    top_rows = []
    try:
        for batch_size in args.batch_sizes:
            result = run_batch(batch_size, args, device, root_protocol)
            top_rows.append(result["summary"].assign(batch_size=batch_size))
            write_csv(pd.concat(top_rows, ignore_index=True), root / "summary.csv")
            status = json.loads((root / "run_status.json").read_text())
            status["completed_batch_sizes"].append(batch_size)
            write_json(root / "run_status.json", status)
        status = json.loads((root / "run_status.json").read_text())
        status.update({"status": "completed", "completed_at_unix": time.time()})
        write_json(root / "run_status.json", status)
        write_json(root / "summary.json", {"status": "completed", "batch_sizes": args.batch_sizes,
                    "summary": json.loads(pd.concat(top_rows, ignore_index=True).to_json(orient="records"))})
    except Exception as exc:
        status = json.loads((root / "run_status.json").read_text())
        status.update({"status": "failed", "failed_at_unix": time.time(), "error": repr(exc),
                       "traceback": traceback.format_exc()})
        write_json(root / "run_status.json", status)
        raise


if __name__ == "__main__":
    main()
