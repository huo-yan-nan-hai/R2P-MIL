#!/usr/bin/env python3
"""Same-adapter WSI-only control with no molecular pretraining."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
import traceback
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score
from torch import nn

ROOT = Path(os.environ.get("DATA_ROOT", ".")) / "CRC"
PROJECT = ROOT / "projects/02_tcga_multimodal_mol_guided"
STEP2 = ROOT / "data/tcga_crc_multimodal_step2_20260717_hallmark20_hvg_exclude_bad25"
OFFICIAL = PROJECT / "external_baselines/TANGLE_official_266a756"
OFFICIAL_COMMIT = "266a756a2574e18baab0b56a6809b5b274d48f14"
FOLD_SHA256 = "7c734175cf249ca00a502e7d47dc0e5f3866b5e5d8bebd01c23266736eb42589"
os.environ.setdefault("TCGA_CRC_STEP2_DIR", str(STEP2))
for path in (ROOT, PROJECT / "scripts", OFFICIAL):
    sys.path.insert(0, str(path))

import eval_downstream_transfer_strict_kfold as strict_eval
import finetune_molecular_guided_tmb_continuous as continuous
import finetune_region_molecular_guided_downstream as downstream
import train_molecular_guided_repr as molecular
import train_region_molecular_guided as regional
import train_tcga_downstream_baselines as baselines
try:
    from core.loss.tangle_loss import InfoNCE
except ImportError:
    InfoNCE = None
try:
    from core.models.mmssl import MMSSL
except ImportError:
    MMSSL = None
try:
    from core.utils.learning import smooth_rank_measure
except ImportError:
    smooth_rank_measure = None


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(payload, indent=2, allow_nan=False))
    temp.replace(path)


def write_csv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, index=False)
    temp.replace(path)


def save_checkpoint(payload, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".pt.tmp")
    torch.save(payload, temp)
    temp.replace(path)


class PatientFeatures:
    def __init__(self, manifest):
        self.paths = {
            row.case_id: [p for p in str(getattr(row, molecular.FEATURE_KEYS["uni2h"])).split(";") if p]
            for row in manifest.itertuples(index=False)
        }
        self.cache = {}

    def get(self, case):
        if case not in self.cache:
            pieces = []
            for path in self.paths[case]:
                with h5py.File(path, "r") as handle:
                    pieces.append(np.asarray(handle["features"], dtype=np.float32))
            array = np.concatenate(pieces)
            if array.ndim != 2 or array.shape[1] != 1536 or not len(array):
                raise ValueError(f"Invalid UNI2-h features: {case}, {array.shape}")
            if not np.isfinite(array).all():
                raise ValueError(f"Nonfinite features: {case}")
            self.cache[case] = array
        return self.cache[case]

    def sample(self, case, size, rng):
        array = self.get(case)
        indices = rng.choice(len(array), size, replace=len(array) < size)
        return array[indices]


def official_config(args):
    return {
        "study": "crc", "method": "tangle", "embedding_dim": 1536,
        "hidden_dim": 768, "n_heads": 1, "n_tokens": args.n_tokens,
        "wsi_encoder": "abmil", "rna_encoder": "mlp", "activation": "softmax",
        "intra_modality_wsi": False, "rna_reconstruction": False,
        "intra_modality_mode_wsi": "contrast_token_views", "symmetric_cl": True,
    }


def cpu_state(model):
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


class OfficialTaskModel(nn.Module):
    def __init__(self, config, state=None):
        super().__init__()
        model = MMSSL(config, n_tokens_rna=1024)
        if state is not None:
            model.load_state_dict(state, strict=True)
        self.image_encoder = model.wsi_embedder
        self.head = nn.Sequential(nn.LayerNorm(1536), nn.Dropout(0.25), nn.Linear(1536, 1))

    def forward(self, features):
        return self.head(self.image_encoder(features.unsqueeze(0))).reshape(())


def r2p_config(args):
    method = {"full": "region_both", "no_pathway": "region_align", "no_global": "region_pathway"}[args.r2p_variant]
    return argparse.Namespace(
        method=method, encoder="uni2h", grid_size=3584.0, hidden_dim=512, embed_dim=256,
        attn_dim=256, proj_dim=128, dropout=0.25, region_attention_heads=4,
        no_region_relpos=False, detach_pathway_head=False, no_patch_position_encoding=False,
        position_num_frequencies=4, patch_position_gate_init=0.0, no_patch_position_gate=True,
        no_patch_position_norm=False, epochs=40, batch_size=4, lr=1e-4, weight_decay=1e-4,
        pathway_weight=0.1, align_weight=1.0, ortho_weight=0.01, temperature=0.1,
        patience=15, min_delta=1e-4, progress=False, seed=args.seed,
    )


class R2PTaskModel(nn.Module):
    def __init__(self, args, pretrained, device):
        super().__init__()
        self.trunk, _, _ = regional.build(r2p_config(args), 1536, 20, 1024, device)
        if pretrained is not None:
            self.trunk.load_state_dict(pretrained["state_dict"], strict=True)
        self.head = nn.Sequential(nn.LayerNorm(256), nn.Dropout(0.25), nn.Linear(256, 1))

    def forward_case(self, features, case, device):
        x, ids, count, centers, slides, local, _, _ = regional.prepare_case_region(
            features.region_cache, case, 3584.0, device, resample=False
        )
        result = self.trunk(x, ids, count, centers, slides, local)
        return self.head(result["embedding"]).reshape(())


def forward_patient(model, features, case, device):
    if isinstance(model, R2PTaskModel):
        return model.forward_case(features, case, device)
    return model(torch.from_numpy(features.get(case)).to(device))


def pretrain_r2p(args, folds, features, genes, device, out):
    directory = Path(args.fold_local_dir) / f"fold{args.fold}"
    manifest = json.loads((directory / "manifest.json").read_text())
    train, val, heldout = manifest["train_cases"], manifest["validation_cases"], manifest["heldout_cases"]
    targets = pd.read_csv(directory / "pathway_targets.csv", index_col=0)
    cfg = r2p_config(args)
    ckpt = out / "pretraining" / f"fold{args.fold}.pt"
    if ckpt.is_file():
        payload = torch.load(ckpt, map_location="cpu", weights_only=False)
        if payload["protocol_id"] != args.protocol_id:
            raise ValueError("Existing R2P checkpoint has a different protocol")
        return payload, ckpt
    molecular.set_seed(args.seed + 100003 * args.fold)
    model, gene_encoder, optimizer = regional.build(cfg, 1536, 20, 1024, device)
    train_pathways = torch.from_numpy(targets.loc[train].to_numpy(np.float32)).to(device)
    val_pathways = torch.from_numpy(targets.loc[val].to_numpy(np.float32)).to(device)
    train_genes = torch.from_numpy(genes.loc[train].to_numpy(np.float32)).to(device)
    val_genes = torch.from_numpy(genes.loc[val].to_numpy(np.float32)).to(device)
    information = regional.train_one(cfg, model, gene_encoder, optimizer, features.region_cache, train,
                                    train_pathways, train_genes, device, args.seed + args.fold,
                                    val_cases=val, p_val=val_pathways, g_val=val_genes,
                                    label=f"R2P-{args.r2p_variant}-foldlocal/fold{args.fold}")
    payload = {
        "state_dict": cpu_state(model), "gene_state_dict": cpu_state(gene_encoder),
        "fold": args.fold, "config": vars(cfg), "pretrain_info": information,
        "train_cases": train, "validation_cases": val, "protocol_id": args.protocol_id,
        "rna_preprocessing_manifest": manifest,
    }
    save_checkpoint(payload, ckpt)
    # Only the pretraining-selected checkpoint is used for the held-out pathway readouts.
    _, pathway_predictions = regional.embed(model, features.region_cache, heldout, 3584.0, device)
    truth = targets.loc[heldout].to_numpy(float)
    rows = []
    for index, pathway in enumerate(targets.columns):
        correlation = float(pearsonr(truth[:, index], pathway_predictions[:, index])[0])
        rows.append({"fold": args.fold, "pathway": pathway, "pearson": correlation, "n_test": len(heldout)})
    write_csv(pd.DataFrame(rows), out / "pathway_oof" / f"fold{args.fold}_metrics.csv")
    write_csv(pd.DataFrame([{"fold": args.fold, "case_id": case, "pathway": pathway,
                             "y_true": float(truth[i, j]), "prediction": float(pathway_predictions[i, j])}
                            for i, case in enumerate(heldout) for j, pathway in enumerate(targets.columns)]),
              out / "pathway_oof" / f"fold{args.fold}_predictions.csv")
    write_json({"status": "completed", "fold": args.fold, "checkpoint": str(ckpt), "sha256": sha256(ckpt),
                "selection": "minimum inner-validation molecular loss", **information},
               out / "pretraining" / f"fold{args.fold}_completion.json")
    del model, gene_encoder, optimizer
    torch.cuda.empty_cache()
    return payload, ckpt


def pretrain(args, folds, features, genes, device, out):
    fold = args.fold
    ckpt = out / "pretraining" / f"fold{fold}.pt"
    fold_cases = folds.loc[folds.fold != fold, "case_id"].tolist()
    train, val = regional.split_inner_train_val(fold_cases, 0.15, args.seed + 1009 * fold)
    config = official_config(args)
    if ckpt.is_file():
        payload = torch.load(ckpt, map_location="cpu", weights_only=False)
        if payload["protocol_id"] != args.protocol_id or payload["train_cases"] != train:
            raise ValueError(f"Incompatible existing pretraining checkpoint: {ckpt}")
        return payload, ckpt
    molecular.set_seed(args.seed + 100003 * fold)
    model = MMSSL(config, n_tokens_rna=1024).to(device)
    mean, std = molecular.zscore_fit(genes.loc[train].to_numpy(np.float64))
    z = pd.DataFrame((genes.to_numpy(np.float64) - mean) / std, index=genes.index)
    n_batches = math.ceil(len(train) / args.pretrain_batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.00001, total_iters=5 * n_batches)
    cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=(args.pretrain_epochs - 5) * n_batches, eta_min=1e-8
    )
    loss_fn = InfoNCE(temperature=0.01)
    best_rank = 0.0
    history = []
    for epoch in range(args.pretrain_epochs):
        start_time = time.monotonic()
        rng = np.random.default_rng(args.seed + 20011 * fold + epoch)
        cases = np.array(train, dtype=object)
        rng.shuffle(cases)
        losses, representations = [], []
        for start in range(0, len(cases), args.pretrain_batch_size):
            batch = cases[start:start + args.pretrain_batch_size].tolist()
            if len(batch) < 2:
                raise ValueError("Singleton contrastive batch; change batching, not the loss")
            tokens = torch.from_numpy(np.stack([features.sample(c, args.n_tokens, rng) for c in batch])).to(device)
            rna = torch.from_numpy(z.loc[batch].to_numpy(np.float32)).to(device)
            model.train()
            image, expression, _ = model(tokens, rna)
            loss = loss_fn(query=image, positive_key=expression, symmetric=True)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite official TANGLE pretraining loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            # Match the pinned upstream loop, including its zero-based warmup boundary.
            (warmup if epoch <= 5 else cosine).step()
            losses.append(float(loss.item()))
            model.eval()
            with torch.no_grad():
                representations.append(model.get_features(tokens).detach().cpu())
        rank = float(smooth_rank_measure(torch.cat(representations)))
        if not np.isfinite(rank):
            raise ValueError("Nonfinite training smooth rank")
        if rank > best_rank:
            best_rank = rank
            payload = {
                "state_dict": cpu_state(model), "fold": fold, "best_epoch": epoch + 1,
                "best_train_smooth_rank": rank, "config": config, "gene_mean": mean, "gene_std": std,
                "gene_columns": genes.columns.tolist(), "train_cases": train, "validation_cases_unused": val,
                "protocol_id": args.protocol_id, "official_commit": OFFICIAL_COMMIT,
            }
            save_checkpoint(payload, ckpt)
        elapsed = time.monotonic() - start_time
        history.append({"fold": fold, "epoch": epoch + 1, "loss": float(np.mean(losses)),
                        "train_smooth_rank": rank, "best_rank": best_rank, "elapsed_seconds": elapsed})
        write_csv(pd.DataFrame(history), out / "pretraining" / f"fold{fold}_history.csv")
        print(f"TANGLE-official fold={fold} epoch={epoch + 1}/{args.pretrain_epochs} "
              f"loss={np.mean(losses):.5f} rank={rank:.2f} best_rank={best_rank:.2f} sec={elapsed:.1f}", flush=True)
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    write_json({"status": "completed", "fold": fold, "checkpoint": str(ckpt), "sha256": sha256(ckpt),
                "selected_epoch": payload["best_epoch"], "selection": "maximum training smooth rank"},
               out / "pretraining" / f"fold{fold}_completion.json")
    del model
    torch.cuda.empty_cache()
    return payload, ckpt


@torch.no_grad()
def predict(model, features, cases, device, regression=False, center=0.0, scale=1.0):
    model.eval()
    values = []
    for case in cases:
        value = forward_patient(model, features, case, device)
        values.append(float(value.item() * scale + center) if regression else float(torch.sigmoid(value).item()))
    return np.asarray(values, dtype=float)


def train_task(args, task, task_index, folds, meta, features, device, out, pretrained, pretrain_path):
    fold = args.fold
    checkpoint = out / "fold_checkpoints" / f"{task}_fold{fold}.pt"
    metrics_path = out / "fold_outputs" / f"{task}_fold{fold}_metrics.csv"
    pred_path = out / "fold_outputs" / f"{task}_fold{fold}_predictions.csv"
    if metrics_path.is_file() and pred_path.is_file() and checkpoint.is_file():
        old = torch.load(checkpoint, map_location="cpu", weights_only=False)
        if old["protocol_id"] != args.protocol_id:
            raise ValueError(f"Cannot reuse a different protocol: {checkpoint}")
        print(f"Verified completed {args.method}/{task}/fold{fold}; skipping", flush=True)
        return
    regression = task == "tmb_continuous"
    labels = (np.log1p(pd.to_numeric(meta[continuous.TARGET_COL], errors="coerce")) if regression
              else pd.to_numeric(meta[strict_eval.BINARY_TASKS[task]], errors="coerce"))
    outer_train = folds.loc[folds.fold != fold, "case_id"].tolist()
    heldout = [c for c in folds.loc[folds.fold == fold, "case_id"] if pd.notna(labels.loc[c])]
    if regression:
        train, val = continuous.split_regression_val(outer_train, labels, 0.15, args.seed + 701 * fold)
    else:
        train, val = downstream.split_label_val(outer_train, labels, 0.15, args.seed + 7001 * fold)
    if set(train) & set(val) or (set(train) | set(val)) & set(heldout):
        raise ValueError("Patient partition overlap")
    seed = args.seed + 100003 * fold + 7919 * task_index
    molecular.set_seed(seed)
    if args.method in {"r2p", "wsi_only"}:
        model = R2PTaskModel(args, pretrained, device).to(device)
    elif args.method == "tangle_official":
        model = OfficialTaskModel(official_config(args), pretrained["state_dict"]).to(device)
    else:
        cfg = argparse.Namespace(hidden_dim=512, embed_dim=256, dropout=0.25)
        model = baselines.make_model(cfg, "abmil", 1536, device)
    y_train = labels.loc[train].to_numpy(np.float32)
    y_test = labels.loc[heldout].to_numpy(float)
    center = float(y_train.mean()) if regression else 0.0
    scale = float(y_train.std() or 1.0) if regression else 1.0
    if regression:
        loss_fn = nn.MSELoss()
        targets = (y_train - center) / scale
    else:
        targets = y_train
        pos = max(1, int(y_train.sum()))
        neg = max(1, len(y_train) - int(y_train.sum()))
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(neg / pos, device=device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=5e-5, weight_decay=1e-4)
    rng = np.random.default_rng(args.seed + 10007 * fold)
    order = np.arange(len(train))
    best_score, best_epoch, best_state, bad = -float("inf"), 0, None, 0
    history = []
    for epoch in range(1, args.downstream_epochs + 1):
        tick = time.monotonic()
        model.train()
        rng.shuffle(order)
        losses = []
        for start in range(0, len(order), 4):
            take = order[start:start + 4]
            optimizer.zero_grad(set_to_none=True)
            # Accumulate independent patient losses: equivalent batch mean, bounded bag memory.
            for index in take:
                prediction = forward_patient(model, features, train[int(index)], device)
                target = torch.tensor(float(targets[int(index)]), dtype=torch.float32, device=device)
                loss = loss_fn(prediction, target)
                if not torch.isfinite(loss):
                    raise ValueError(f"Nonfinite downstream loss: {task}, fold {fold}")
                (loss / len(take)).backward()
                losses.append(float(loss.item()))
            optimizer.step()
        val_pred = predict(model, features, val, device, regression, center, scale)
        val_true = labels.loc[val].to_numpy(float)
        score = float(spearmanr(val_true, val_pred)[0]) if regression else float(roc_auc_score(val_true, val_pred))
        if not np.isfinite(score):
            raise ValueError(f"Invalid inner validation score: {task}, fold {fold}")
        if score > best_score + 1e-4:
            best_score, best_epoch, bad = score, epoch, 0
            best_state = cpu_state(model)
        else:
            bad += 1
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "validation_score": score,
                        "best_score": best_score, "best_epoch": best_epoch, "elapsed_seconds": time.monotonic() - tick})
        write_csv(pd.DataFrame(history), out / "fold_outputs" / f"{task}_fold{fold}_history.csv")
        print(f"{args.method}/{task}/fold={fold} epoch={epoch} loss={np.mean(losses):.5f} "
              f"val={score:.5f} best={best_score:.5f}@{best_epoch} bad={bad}/8", flush=True)
        if bad >= 8:
            break
    if best_state is None:
        raise RuntimeError("No downstream checkpoint selected")
    model.load_state_dict(best_state)
    payload = {
        "state_dict": best_state, "method": args.method, "fold": fold, "task": task,
        "protocol_id": args.protocol_id, "seed": seed, "best_epoch": best_epoch,
        "best_val_score": best_score, "train_cases": train, "validation_cases": val, "test_cases": heldout,
        "target_center": center, "target_scale": scale,
        "config": vars(r2p_config(args)) if args.method in {"r2p", "wsi_only"} else official_config(args),
        "pretrain_checkpoint": str(pretrain_path) if pretrain_path else None,
        "pretrain_sha256": sha256(pretrain_path) if pretrain_path else None,
    }
    save_checkpoint(payload, checkpoint)
    # Outer-test metrics are computed only after selecting the checkpoint on inner validation.
    scores = predict(model, features, heldout, device, regression, center, scale)
    if regression:
        values = {"pearson": float(pearsonr(y_test, scores)[0]), "spearman": float(spearmanr(y_test, scores)[0]),
                  "rmse": float(np.sqrt(np.mean((y_test - scores) ** 2)))}
        prediction_columns = {"y_true_log1p": y_test, "pred_log1p": scores}
    else:
        values = {"auc": float(roc_auc_score(y_test, scores))}
        prediction_columns = {"y_true": y_test.astype(int), "score": scores}
    write_csv(pd.DataFrame({"method": args.method, "task": task, "fold": fold, "case_id": heldout,
                           **prediction_columns}), pred_path)
    write_csv(pd.DataFrame([{"method": args.method, "task": task, "fold": fold, "metric": metric,
                             "value": value, "n_test": len(heldout), "best_epoch": best_epoch,
                             "n_positive_test": int(y_test.sum()) if not regression else None}
                            for metric, value in values.items()]), metrics_path)
    write_json({"status": "completed", "checkpoint": str(checkpoint), "sha256": sha256(checkpoint),
                "prediction_sha256": sha256(pred_path), "metrics": values, "n_test": len(heldout)},
               out / "fold_outputs" / f"{task}_fold{fold}_completion.json")
    print(f"COMPLETE {args.method}/{task}/fold{fold}: {values}", flush=True)
    del model
    torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", choices=["wsi_only"], default="wsi_only")
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    parser.add_argument("--out_dir", required=True)
    parser.add_argument("--tasks", nargs="+", default=["msi_mantis", "tmb_tertile", "tmb_continuous"])
    parser.add_argument("--seed", type=int, default=20260715)
    parser.add_argument("--pretrain_epochs", type=int, default=100)
    parser.add_argument("--pretrain_batch_size", type=int, default=64)
    parser.add_argument("--n_tokens", type=int, default=2048)
    parser.add_argument("--downstream_epochs", type=int, default=30)
    parser.add_argument("--fold_local_dir", default=str(ROOT / "results/jbhi_resubmission/fold_local_rna"))
    parser.add_argument("--r2p_variant", choices=["full", "no_pathway", "no_global"], default="full")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--smoke_batch_size", type=int, default=4)
    parser.add_argument("--smoke_tokens", type=int, default=64)
    args = parser.parse_args()
    torch.set_num_threads(4)
    fold_file = STEP2 / "paired_5fold.csv"
    if sha256(fold_file) != FOLD_SHA256:
        raise ValueError("Locked fold SHA256 changed")
    folds = pd.read_csv(fold_file)
    if len(folds) != 344 or folds.case_id.duplicated().any():
        raise ValueError("Expected 344 unique locked patients")
    manifest = pd.read_csv(STEP2 / "paired_wsi_rna_case_manifest.csv")
    master = pd.read_csv(ROOT / "data/tcga_crc_multimodal_step1_20260707/tcga_crc_case_master.csv").set_index("case_id")
    fold_rna_dir = Path(args.fold_local_dir) / f"fold{args.fold}"
    rna_manifest = json.loads((fold_rna_dir / "manifest.json").read_text())
    if rna_manifest["outer_fold_sha256"] != FOLD_SHA256 or rna_manifest["fold"] != args.fold:
        raise ValueError("Invalid fold-local RNA manifest")
    if sha256(fold_rna_dir / "rna_input.tsv.gz") != rna_manifest["rna_input_sha256"]:
        raise ValueError("RNA file SHA256 mismatch")
    if sha256(fold_rna_dir / "pathway_targets.csv") != rna_manifest["pathway_targets_sha256"]:
        raise ValueError("Pathway file SHA256 mismatch")
    genes = pd.read_csv(fold_rna_dir / "rna_input.tsv.gz", sep="\t", index_col=0).loc[folds.case_id]
    if genes.shape != (344, 1024):
        raise ValueError(f"Unexpected RNA shape: {genes.shape}")
    features = PatientFeatures(manifest)
    features.region_cache = regional.RegionFeatureCache(manifest, "uni2h", 0, args.seed, resample_each_epoch=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    core_files = ["core/models/mmssl.py", "core/models/abmil.py", "core/loss/tangle_loss.py", "core/utils/learning.py"]
    hashes = {name: sha256(OFFICIAL / name) for name in core_files}
    protocol = {
        "method": args.method, "label": {"wsi_only": "WSI-only", "tangle_official": "TANGLE (official-code CRC adaptation)",
                                           "r2p": "R2P-MIL", "abmil": "ABMIL"}[args.method],
        "encoder": "public frozen UNI2-h", "feature_dimension": 1536, "outer_fold_sha256": FOLD_SHA256,
        "official_repository": "https://github.com/mahmoodlab/TANGLE", "official_commit": OFFICIAL_COMMIT,
        "official_core_sha256": hashes, "adapter_sha256": sha256(__file__),
        "fold_local_rna_manifest_sha256": sha256(fold_rna_dir / "manifest.json"),
        "rna_gene_selection": "training patients only; 1024 genes selected independently per fold",
        "hallmark_gene_scaler": "fit on pretraining inner-training patients only",
        "r2p_variant": args.r2p_variant,
        "tasks": args.tasks, "seed": args.seed, "n_tokens_pretraining": args.n_tokens,
        "pretrain_epochs": args.pretrain_epochs, "pretrain_batch_size": args.pretrain_batch_size,
        "pretrain_temperature": 0.01, "pretrain_lr": 1e-4, "pretrain_effective_weight_decay": 0.01,
        "pretrain_selection": "training smooth rank, no held-out downstream labels",
        "rna_scaler": "fit on fold-local pretraining inner-training patients only",
        "downstream_epochs": args.downstream_epochs, "downstream_lr": 5e-5,
        "downstream_weight_decay": 1e-4, "downstream_patience": 8, "downstream_batch_size": 4,
        "downstream_validation_fraction": 0.15,
        "patient_bag": "concatenation of all slides; all patches in downstream training and inference",
        "source_to_target": "no target-cohort training, calibration, or checkpoint selection",
        "adaptations": ["CRC cohort with locked patient folds", "UNI2-h 1536-dimensional features",
                        "shared 1024-gene RNA inputs", "common downstream task protocol"],
    }
    if args.method in {"r2p", "wsi_only"}:
        cfg = r2p_config(args)
        protocol.update({
            "pretrain_epochs": cfg.epochs, "pretrain_batch_size": cfg.batch_size,
            "n_tokens_pretraining": 0, "pretrain_temperature": cfg.temperature,
            "pretrain_effective_weight_decay": cfg.weight_decay,
            "pretrain_selection": "minimum inner-validation molecular loss",
            "r2p_configuration": vars(cfg),
        })
    if args.method == "wsi_only":
        protocol.update({
            "molecular_pretraining": False,
            "pretrain_epochs": 0, "pretrain_batch_size": 0,
            "pretrain_selection": None, "pretrain_temperature": None,
            "rna_input_used_by_model": False,
            "initialization": "random hierarchy after the same fold/task seed reset",
            "r2p_adapter_reference_sha256": sha256(Path(__file__).with_name("train_foldlocal_jbhi_models.py")),
        })
    args.protocol_id = hashlib.sha256(json.dumps(protocol, sort_keys=True).encode()).hexdigest()
    protocol["protocol_id"] = args.protocol_id
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.smoke:
        molecular.set_seed(args.seed)
        if args.method in {"r2p", "wsi_only"}:
            sample_cases = rna_manifest["train_cases"][:4]
            pathway_targets = pd.read_csv(fold_rna_dir / "pathway_targets.csv", index_col=0)
            cfg = r2p_config(args)
            model, gene_encoder, optimizer = regional.build(cfg, 1536, 20, 1024, device)
            if args.method == "wsi_only":
                task_model = R2PTaskModel(args, None, device).to(device)
                prediction = forward_patient(task_model, features, sample_cases[0], device)
                loss = nn.BCEWithLogitsLoss()(prediction, prediction.new_tensor(1.0))
            else:
                loss, _, _, _ = regional.compute_batch_loss(
                    cfg, model, gene_encoder, features.region_cache, sample_cases,
                    torch.from_numpy(pathway_targets.loc[sample_cases].to_numpy(np.float32)).to(device),
                    torch.from_numpy(genes.loc[sample_cases].to_numpy(np.float32)).to(device), device, False
                )
            loss.backward()
            write_json({"status": "smoke_passed", "loss": float(loss.item()), "protocol": protocol},
                       out / "smoke_test.json")
            print(f"{args.method} SMOKE PASSED loss={loss.item():.5f}", flush=True)
            return
        sample_cases = folds.case_id.tolist()[:args.smoke_batch_size]
        tokens = torch.from_numpy(np.stack([features.sample(c, args.smoke_tokens, np.random.default_rng(args.seed)) for c in sample_cases])).to(device)
        model = MMSSL(official_config(args), 1024).to(device)
        image, expression, _ = model(tokens, torch.from_numpy(genes.loc[sample_cases].to_numpy(np.float32)).to(device))
        loss = InfoNCE(temperature=0.01)(query=image, positive_key=expression, symmetric=True)
        loss.backward()
        task_model = OfficialTaskModel(official_config(args), cpu_state(model)).to(device)
        logit = task_model(tokens[0])
        logit.backward()
        abmil = baselines.make_model(argparse.Namespace(hidden_dim=512, embed_dim=256, dropout=0.25), "abmil", 1536, device)
        abmil(tokens[0]).sum().backward()
        write_json({"status": "smoke_passed", "device": str(device), "nce": float(loss.item()),
                    "logit": float(logit.item()), "protocol": protocol}, out / "smoke_test.json")
        print(f"SMOKE PASSED device={device}, official_nce={loss.item():.5f}, "
              f"batch={len(sample_cases)}, tokens={args.smoke_tokens}, "
              f"peak_gpu_gib={torch.cuda.max_memory_allocated() / 2**30:.2f}", flush=True)
        return
    write_json(protocol, out / f"protocol_fold{args.fold}.json")
    state_file = out / f"status_fold{args.fold}.json"
    write_json({"status": "running", "fold": args.fold, "pid": os.getpid(), "protocol_id": args.protocol_id}, state_file)
    try:
        if args.method == "r2p":
            pretrained, path = pretrain_r2p(args, folds, features, genes, device, out)
        elif args.method == "tangle_official":
            pretrained, path = pretrain(args, folds, features, genes, device, out)
        else:
            pretrained, path = None, None
        for index, task in enumerate(args.tasks):
            train_task(args, task, index, folds, master, features, device, out, pretrained, path)
        write_json({"status": "completed", "fold": args.fold, "tasks": args.tasks, "protocol_id": args.protocol_id}, state_file)
    except Exception:
        write_json({"status": "failed", "fold": args.fold, "error": traceback.format_exc(), "protocol_id": args.protocol_id}, state_file)
        raise


if __name__ == "__main__":
    main()
