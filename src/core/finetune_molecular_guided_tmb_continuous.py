#!/usr/bin/env python3
"""Strict outer-fold TMB regression from saved molecular-pretraining checkpoints.

The checkpoints are shared with the binary downstream tasks: they are fit only
on the outer-train paired TCGA cases, then this script trains a fresh regression
head with a fold-local inner validation split. Targets are log1p(TMB) because
the raw nonsynonymous mutation burden has a long hypermutated tail.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr, spearmanr
from torch import nn

CRC_ROOT = Path(os.environ.get("DATA_ROOT", ".")) / "CRC"
SCRIPT_DIR = CRC_ROOT / "projects" / "02_tcga_multimodal_mol_guided" / "scripts"
for path in (CRC_ROOT, SCRIPT_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None

import train_molecular_guided_repr as mol
import train_region_molecular_guided as rg
try:
    import train_multiscale_region_molecular_guided as ms
except ImportError:
    ms = None

STEP1 = CRC_ROOT / "data" / "tcga_crc_multimodal_step1_20260707"
STEP2 = Path(os.environ.get("TCGA_CRC_STEP2_DIR", CRC_ROOT / "data" / "tcga_crc_multimodal_step2_20260708"))
FOLD_FILE = STEP2 / "paired_5fold.csv"
TARGET_COL = "tmb_continuous_tmb_nonsynonymous"


def infer_dim(manifest: pd.DataFrame, encoder: str) -> int:
    path = [p for p in str(manifest.iloc[0][mol.FEATURE_KEYS[encoder]]).split(";") if p][0]
    with h5py.File(path, "r") as f:
        return int(f["features"].shape[1])


def split_regression_val(cases: list[str], y: pd.Series, fraction: float, seed: int) -> tuple[list[str], list[str]]:
    cases = [c for c in cases if pd.notna(y.loc[c])]
    if fraction <= 0 or len(cases) < 8:
        return sorted(cases), []
    values = y.loc[cases]
    n_val = max(1, int(round(len(cases) * fraction)))
    try:
        bins = pd.qcut(values.rank(method="first"), q=min(5, len(cases) // 4), labels=False, duplicates="drop")
    except ValueError:
        bins = pd.Series(0, index=values.index)
    rng = np.random.default_rng(seed)
    val = []
    for _, sub in pd.Series(cases, index=cases).groupby(bins, observed=True):
        group = sub.to_list()
        rng.shuffle(group)
        take = max(1, int(round(n_val * len(group) / len(cases)))) if len(group) > 1 else 0
        val.extend(group[:take])
    val = sorted(set(val))
    if len(val) > n_val:
        rng.shuffle(val)
        val = sorted(val[:n_val])
    train = sorted(c for c in cases if c not in set(val))
    return train, val


class RegressionHead(nn.Module):
    def __init__(self, trunk: nn.Module, embed_dim: int, dropout: float, arch: str) -> None:
        super().__init__()
        self.trunk = trunk
        self.arch = arch
        self.head = nn.Sequential(nn.LayerNorm(embed_dim), nn.Dropout(dropout), nn.Linear(embed_dim, 1))

    def forward(self, *args):
        out = self.trunk(*args)
        return self.head(out["embedding"]).squeeze(-1)


def forward_cases(model, cache, cases: list[str], args, device: torch.device, train: bool) -> torch.Tensor:
    out = []
    for cid in cases:
        if args.arch == "single":
            # RegionFeatureCache optionally carries HEST pathway priors. TMB finetuning
            # only consumes image features, so ignore both coordinate and HEST extras.
            x, region_id, n_regions, centers, region_slide, local, _, _ = rg.prepare_case_region(
                cache, cid, args.grid_size, device, resample=train
            )
            out.append(model(x, region_id, n_regions, centers, region_slide, local))
        else:
            x, c_np, slide_np, _ = cache.get(cid, resample=train)
            x = torch.from_numpy(x).to(device)
            regions = []
            for grid_size in args.grid_sizes:
                region_id_np, n_regions, centers_np, region_slide_np = cache.get_regions(
                    cid,
                    float(grid_size),
                    resample=train,
                    coords=c_np,
                    slide_id=slide_np,
                )
                regions.append(
                    {
                        "region_id": torch.from_numpy(region_id_np).to(device),
                        "num_regions": int(n_regions),
                        "centers": torch.from_numpy(centers_np).to(device=device, dtype=torch.float32),
                        "region_slide": torch.from_numpy(region_slide_np).to(device),
                        "local_coords": torch.from_numpy(
                            rg.local_grid_coords_by_slide(c_np, slide_np, float(grid_size))
                        ).to(device=device, dtype=torch.float32),
                    }
                )
            out.append(model(x, regions))
    return torch.stack(out, dim=0)


@torch.no_grad()
def predict(model, cache, cases, args, device):
    model.eval()
    values = []
    for start in range(0, len(cases), args.batch_size):
        values.append(forward_cases(model, cache, cases[start:start + args.batch_size], args, device, train=False).cpu().numpy())
    return np.concatenate(values) if values else np.asarray([], dtype=np.float32)


def corr(a, b, fn):
    return float(fn(a, b)[0]) if len(a) > 2 and np.std(a) > 0 and np.std(b) > 0 else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", choices=["crc_dsp", "uni2h"], required=True)
    ap.add_argument("--arch", choices=["single", "multiscale"], required=True)
    ap.add_argument("--pretrain_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--grid_size", type=float, default=3584.0)
    ap.add_argument("--grid_sizes", type=float, nargs="+", default=[1792.0, 3584.0, 7168.0])
    ap.add_argument("--scale_fusion", choices=["attention", "mean", "concat"], default="attention")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--max_patches", type=int, default=0)
    ap.add_argument("--hidden_dim", type=int, default=512)
    ap.add_argument("--embed_dim", type=int, default=256)
    ap.add_argument("--attn_dim", type=int, default=256)
    ap.add_argument("--proj_dim", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.25)
    ap.add_argument("--region_attention_heads", type=int, default=4)
    ap.add_argument("--position_num_frequencies", type=int, default=4)
    ap.add_argument("--patch_position_gate_init", type=float, default=0.0)
    ap.add_argument("--patch_position_encoding", action="store_true")
    ap.add_argument("--no_patch_position_gate", action="store_true")
    ap.add_argument("--no_patch_position_norm", action="store_true")
    ap.add_argument("--no_region_relpos", action="store_true")
    ap.add_argument("--finetune_epochs", type=int, default=30)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--finetune_lr", type=float, default=5e-5)
    ap.add_argument("--trunk_lr", type=float, default=5e-5)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--val_fraction", type=float, default=0.15)
    ap.add_argument("--no_resample_patches_each_epoch", action="store_true")
    ap.add_argument("--progress", action="store_true")
    ap.add_argument("--seed", type=int, default=20260715)
    args = ap.parse_args()
    args.method = "region_both" if args.arch == "single" else "ms_region_both"
    args.detach_pathway_head = False
    args.no_early_stopping = False
    args.no_patch_position_encoding = not bool(args.patch_position_encoding)

    mol.set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    manifest = pd.read_csv(STEP2 / "paired_wsi_rna_case_manifest.csv")
    fold_df = pd.read_csv(FOLD_FILE)
    master = pd.read_csv(STEP1 / "tcga_crc_case_master.csv").set_index("case_id")
    meta = fold_df[["case_id", "fold"]].join(master[[TARGET_COL]], on="case_id").set_index("case_id")
    meta["target"] = np.log1p(pd.to_numeric(meta[TARGET_COL], errors="coerce"))
    in_dim = infer_dim(manifest, args.encoder)
    pathway_dim = pd.read_csv(STEP2 / "pathway_targets_paired_raw.csv", nrows=1).shape[1] - 1
    gene_dim = pd.read_csv(STEP2 / "rna_top_variable_1024_paired_zscore.tsv.gz", sep="\t", nrows=1).shape[1] - 1
    rows = []
    for fold in sorted(fold_df["fold"].unique()):
        checkpoint = Path(args.pretrain_dir) / f"molecular_pretrain_fold{int(fold) + 1}.pt"
        state = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
        if args.arch == "single":
            trunk, _, _ = rg.build(args, in_dim, pathway_dim, gene_dim, device)
        else:
            trunk, _, _ = ms.build(args, in_dim, pathway_dim, gene_dim, device)
        trunk.load_state_dict(state)
        model = RegressionHead(trunk, args.embed_dim, args.dropout, args.arch).to(device)
        train_all = fold_df.loc[fold_df["fold"] != fold, "case_id"].tolist()
        test_cases = [c for c in fold_df.loc[fold_df["fold"] == fold, "case_id"] if pd.notna(meta.loc[c, "target"])]
        train_cases, val_cases = split_regression_val(train_all, meta["target"], args.val_fraction, args.seed + 701 * int(fold))
        y_train_raw = meta.loc[train_cases, "target"].to_numpy(np.float32)
        center, scale = float(y_train_raw.mean()), float(y_train_raw.std() or 1.0)
        y_train = (y_train_raw - center) / scale
        y_val = (meta.loc[val_cases, "target"].to_numpy(np.float32) - center) / scale if val_cases else np.asarray([])
        opt = torch.optim.AdamW([
            {"params": model.trunk.parameters(), "lr": args.trunk_lr},
            {"params": model.head.parameters(), "lr": args.finetune_lr},
        ], weight_decay=args.weight_decay)
        loss_fn = nn.MSELoss()
        rng = np.random.default_rng(args.seed + 9001 * int(fold))
        best_score, best_epoch, bad, best_state = -float("inf"), 0, 0, None
        indices = np.arange(len(train_cases))
        label = f"{args.encoder}/tmb_continuous fold-{int(fold) + 1}"
        for epoch in range(1, args.finetune_epochs + 1):
            model.train(); cache = rg.RegionFeatureCache(manifest, args.encoder, args.max_patches, args.seed, resample_each_epoch=not args.no_resample_patches_each_epoch); cache.set_epoch(2000 + epoch)
            rng.shuffle(indices); losses=[]
            starts = range(0, len(indices), args.batch_size)
            if args.progress and tqdm is not None:
                starts = tqdm(starts, desc=f"{label} ep {epoch}/{args.finetune_epochs}", dynamic_ncols=True, mininterval=5)
            for start in starts:
                take = indices[start:start + args.batch_size]
                y = torch.from_numpy(y_train[take]).to(device)
                pred = forward_cases(model, cache, [train_cases[int(i)] for i in take], args, device, train=True)
                loss = loss_fn(pred, y); opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); losses.append(float(loss.item()))
            if val_cases:
                val_pred = predict(model, cache, val_cases, args, device) * scale + center
                val_score = corr(meta.loc[val_cases, "target"].to_numpy(), val_pred, spearmanr)
            else:
                val_score = -float(np.mean(losses))
            if np.isfinite(val_score) and val_score > best_score + 1e-4:
                best_score, best_epoch, bad = float(val_score), epoch, 0
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
            print(f"{label} ep {epoch}/{args.finetune_epochs} loss={np.mean(losses):.4f} val_spearman={val_score:.4f} best={best_score:.4f}@ep{best_epoch} bad={bad}/{args.patience}", flush=True)
            if bad >= args.patience:
                break
        if best_state is not None:
            model.load_state_dict(best_state)
        cache = rg.RegionFeatureCache(manifest, args.encoder, args.max_patches, args.seed, resample_each_epoch=False)
        y_true = meta.loc[test_cases, "target"].to_numpy()
        y_pred = predict(model, cache, test_cases, args, device) * scale + center
        rows.append({"source": f"{args.encoder}_{args.arch}", "task": "tmb_continuous_log1p", "fold": int(fold), "metric": "spearman", "value": corr(y_true, y_pred, spearmanr), "n_train": len(train_cases) + len(val_cases), "n_test": len(test_cases), "best_epoch": best_epoch})
        rows.append({"source": f"{args.encoder}_{args.arch}", "task": "tmb_continuous_log1p", "fold": int(fold), "metric": "pearson", "value": corr(y_true, y_pred, pearsonr), "n_train": len(train_cases) + len(val_cases), "n_test": len(test_cases), "best_epoch": best_epoch})
        rows.append({"source": f"{args.encoder}_{args.arch}", "task": "tmb_continuous_log1p", "fold": int(fold), "metric": "rmse", "value": float(np.sqrt(np.mean((y_true-y_pred)**2))), "n_train": len(train_cases) + len(val_cases), "n_test": len(test_cases), "best_epoch": best_epoch})
        pd.DataFrame(rows).to_csv(out_dir / "tmb_continuous_detail.csv", index=False)
    detail = pd.DataFrame(rows)
    detail.groupby(["source", "task", "metric"])["value"].agg(["count", "mean", "std"]).reset_index().to_csv(out_dir / "tmb_continuous_summary.csv", index=False)
    (out_dir / "config.json").write_text(json.dumps(vars(args), indent=2))


if __name__ == "__main__":
    main()
