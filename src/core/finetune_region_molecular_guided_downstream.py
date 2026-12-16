#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score
from torch import nn

CRC_ROOT = Path("/home/datasets/public_datasets/zyb_data/CRC")
if str(CRC_ROOT) not in sys.path:
    sys.path.insert(0, str(CRC_ROOT))

SCRIPT_DIR = CRC_ROOT / "projects" / "02_tcga_multimodal_mol_guided" / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None

import eval_downstream_transfer_strict_kfold as strict_eval
import train_molecular_guided_repr as mol
import train_region_molecular_guided as rg

STEP1 = CRC_ROOT / "data" / "tcga_crc_multimodal_step1_20260707"
STEP2 = Path(os.environ.get("TCGA_CRC_STEP2_DIR", CRC_ROOT / "data" / "tcga_crc_multimodal_step2_20260708"))
FOLD_FILE = STEP2 / "paired_5fold.csv"
DEFAULT_OUT = CRC_ROOT / "results" / "tcga_region_both_pw03_finetune_downstream_20260723"


def split_label_val(cases: list[str], y: pd.Series, val_fraction: float, seed: int) -> tuple[list[str], list[str]]:
    cases = [c for c in cases if pd.notna(y.loc[c])]
    if val_fraction <= 0 or len(cases) < 4:
        return sorted(cases), []
    rng = np.random.default_rng(seed)
    pos = [c for c in cases if int(y.loc[c]) == 1]
    neg = [c for c in cases if int(y.loc[c]) == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    n_val = max(1, int(round(len(cases) * val_fraction)))
    n_pos = int(round(n_val * len(pos) / max(1, len(cases))))
    n_pos = min(max(1, n_pos), max(0, len(pos) - 1)) if len(pos) > 1 else 0
    n_neg = min(max(1, n_val - n_pos), max(0, len(neg) - 1)) if len(neg) > 1 else 0
    val = set(pos[:n_pos] + neg[:n_neg])
    if not val:
        shuffled = np.array(cases, dtype=object)
        rng.shuffle(shuffled)
        val = set(str(x) for x in shuffled[:n_val])
    train = [c for c in cases if c not in val]
    return sorted(train), sorted(val)


def infer_dim(manifest: pd.DataFrame, encoder: str) -> int:
    path = [p for p in str(manifest.iloc[0][mol.FEATURE_KEYS[encoder]]).split(";") if p][0]
    with h5py.File(path, "r") as f:
        return int(f["features"].shape[1])


class RegionFineTuneClassifier(nn.Module):
    def __init__(self, trunk: nn.Module, embed_dim: int, dropout: float) -> None:
        super().__init__()
        self.trunk = trunk
        self.head = nn.Sequential(nn.LayerNorm(embed_dim), nn.Dropout(dropout), nn.Linear(embed_dim, 1))

    def forward(self, x, region_id, num_regions, centers, region_slide, local):
        out = self.trunk(x, region_id, num_regions, centers, region_slide, local)
        return self.head(out["embedding"]).squeeze(-1)


def configure_finetune(model: RegionFineTuneClassifier, args) -> torch.optim.Optimizer:
    for p in model.parameters():
        p.requires_grad = True
    strategy = getattr(args, "finetune_strategy", "full")
    if strategy == "head_only":
        for p in model.trunk.parameters():
            p.requires_grad = False
    elif strategy == "partial":
        freeze_prefixes = (
            "instance.",
            "position_encoder.",
            "patch_pos_gamma",
            "patch_pos_norm.",
            "p_v.",
            "p_u.",
            "p_w.",
            "region_norm.",
            "slide_proj.",
            "pathway_key.",
            "pathway_proto",
            "pathway_bias",
        )
        for name, p in model.trunk.named_parameters():
            if name.startswith(freeze_prefixes):
                p.requires_grad = False
    head_params = [p for p in model.head.parameters() if p.requires_grad]
    trunk_params = [p for p in model.trunk.parameters() if p.requires_grad]
    if strategy == "head_only":
        groups = [{"params": head_params, "lr": args.finetune_lr}]
    else:
        groups = [
            {"params": trunk_params, "lr": args.trunk_lr},
            {"params": head_params, "lr": args.finetune_lr},
        ]
    return torch.optim.AdamW(groups, weight_decay=args.finetune_weight_decay)


def forward_cases(model, cache, cases: list[str], args, device: torch.device, train: bool) -> torch.Tensor:
    logits = []
    for cid in cases:
        x, region_id, num_regions, centers, region_slide, local, _, _ = rg.prepare_case_region(
            cache, cid, args.grid_size, device, resample=train
        )
        logits.append(model(x, region_id, num_regions, centers, region_slide, local))
    return torch.stack(logits, dim=0)


@torch.no_grad()
def eval_auc(model, cache, cases: list[str], y: np.ndarray, args, device: torch.device) -> float | None:
    model.eval()
    probs = []
    for start in range(0, len(cases), args.batch_size):
        batch = cases[start:start + args.batch_size]
        logits = forward_cases(model, cache, batch, args, device, train=False)
        probs.append(torch.sigmoid(logits).cpu().numpy())
    if not probs or len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, np.concatenate(probs)))


def finetune_task_fold(args, pretrained_model, cache, task: str, fold: int, fold_df, meta, device) -> dict:
    col = strict_eval.BINARY_TASKS[task]
    outer_train_all = fold_df.loc[fold_df["fold"] != fold, "case_id"].tolist()
    heldout = [c for c in fold_df.loc[fold_df["fold"] == fold, "case_id"].tolist() if pd.notna(meta.loc[c, col])]
    label_series = meta[col]
    ft_train, ft_val = split_label_val(outer_train_all, label_series, args.finetune_val_fraction, args.seed + 7001 * fold)
    y_train = label_series.loc[ft_train].astype(int).to_numpy()
    y_val = label_series.loc[ft_val].astype(int).to_numpy() if ft_val else np.asarray([], dtype=int)
    y_test = label_series.loc[heldout].astype(int).to_numpy()

    model = RegionFineTuneClassifier(pretrained_model, args.embed_dim, args.dropout).to(device)
    pos = max(1, int(y_train.sum()))
    neg = max(1, int(len(y_train) - y_train.sum()))
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([neg / pos], dtype=torch.float32, device=device))
    opt = configure_finetune(model, args)

    idx = np.arange(len(ft_train))
    rng = np.random.default_rng(args.seed + 10007 * fold)
    best_auc = -float("inf")
    best_epoch = 0
    bad = 0
    best_state = None
    label = f"{args.encoder}/{task}/finetune fold-{fold + 1}"
    for epoch in range(1, args.finetune_epochs + 1):
        model.train()
        cache.set_epoch(1000 + epoch)
        rng.shuffle(idx)
        losses = []
        starts = range(0, len(idx), args.batch_size)
        if args.progress and tqdm is not None:
            starts = tqdm(starts, desc=f"{label} ep {epoch}/{args.finetune_epochs}", dynamic_ncols=True, leave=True, mininterval=5)
        for start in starts:
            batch_idx = idx[start:start + args.batch_size]
            batch_cases = [ft_train[int(i)] for i in batch_idx]
            y = torch.from_numpy(y_train[batch_idx].astype(np.float32)).to(device)
            logits = forward_cases(model, cache, batch_cases, args, device, train=True)
            loss = loss_fn(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        val_auc = eval_auc(model, cache, ft_val, y_val, args, device) if ft_val else None
        score = val_auc if val_auc is not None else -float(np.mean(losses))
        if score > best_auc + args.min_delta:
            best_auc = float(score)
            best_epoch = epoch
            bad = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            mark = "*"
        else:
            bad += 1
            mark = ""
        print(
            f"{label} ep {epoch}/{args.finetune_epochs} loss={mol.fmt_float(float(np.mean(losses)))} "
            f"val_auc={mol.fmt_float(val_auc)} best={mol.fmt_float(best_auc)}@ep{best_epoch}{mark} "
            f"bad={bad}/{args.finetune_patience}",
            flush=True,
        )
        if bad >= args.finetune_patience:
            print(f"{label} early-stop ep {epoch}: best={mol.fmt_float(best_auc)}@ep{best_epoch}", flush=True)
            break
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    test_auc = eval_auc(model, cache, heldout, y_test, args, device)
    print(f"{label} done test_auc={mol.fmt_float(test_auc)} best_ep={best_epoch}", flush=True)
    return {
        "source": f"{args.encoder}_region_both_pw03_{args.finetune_strategy}",
        "task": task,
        "metric": "auc",
        "fold": int(fold),
        "value": test_auc,
        "n_train": int(len(ft_train) + len(ft_val)),
        "n_test": int(len(heldout)),
        "n_pos_train": int(label_series.loc[ft_train + ft_val].astype(int).sum()),
        "n_pos_test": int(y_test.sum()),
        "best_epoch": int(best_epoch),
        "best_val_auc": None if best_auc == -float("inf") else float(best_auc),
    }


def pretrain_fold(args, fold: int, fold_df, cache, pathway_raw, gene_raw, in_dim, device):
    outer_tr = fold_df.loc[fold_df["fold"] != fold, "case_id"].tolist()
    tr, inner_val = rg.split_inner_train_val(outer_tr, args.inner_val_fraction, args.seed + 1009 * fold)
    p_mean, p_std = mol.zscore_fit(pathway_raw.loc[tr].to_numpy(np.float64))
    g_mean, g_std = mol.zscore_fit(gene_raw.loc[tr].to_numpy(np.float64))
    p_tr = torch.from_numpy(((pathway_raw.loc[tr].to_numpy(np.float64) - p_mean) / p_std).astype(np.float32)).to(device)
    g_tr = torch.from_numpy(((gene_raw.loc[tr].to_numpy(np.float64) - g_mean) / g_std).astype(np.float32)).to(device)
    p_val = torch.from_numpy(((pathway_raw.loc[inner_val].to_numpy(np.float64) - p_mean) / p_std).astype(np.float32)).to(device)
    g_val = torch.from_numpy(((gene_raw.loc[inner_val].to_numpy(np.float64) - g_mean) / g_std).astype(np.float32)).to(device)
    model, gene_enc, opt = rg.build(args, in_dim, pathway_raw.shape[1], gene_raw.shape[1], device)
    pre_label = f"{args.encoder}/region_both pretrain fold-{fold + 1}"
    pre_info = rg.train_one(
        args, model, gene_enc, opt, cache, tr, p_tr, g_tr, device, args.seed + fold,
        val_cases=inner_val, p_val=p_val, g_val=g_val, label=pre_label,
    )
    return model, pre_info


def load_pretrain_checkpoint(path: Path):
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
        state = payload["state_dict"]
        if not isinstance(state, dict) or not state:
            raise ValueError("missing or empty state_dict")
        return state, payload.get("pretrain_info", {"best_epoch": None, "stopped_epoch": None})
    except Exception as exc:
        print(f"[resume] invalid molecular checkpoint {path.name}: {exc}; retraining this fold", flush=True)
        return None


def save_pretrain_checkpoint(path: Path, state_dict: dict, fold: int, pretrain_info: dict, args) -> None:
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save({"state_dict": state_dict, "fold": fold, "pretrain_info": pretrain_info, "args": vars(args)}, tmp_path)
    tmp_path.replace(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", choices=["crc_dsp", "uni2h"], default="crc_dsp")
    ap.add_argument("--tasks", nargs="+", default=list(strict_eval.BINARY_TASKS), choices=list(strict_eval.BINARY_TASKS))
    ap.add_argument("--out_dir", default=str(DEFAULT_OUT))
    ap.add_argument("--grid_size", type=float, default=3584.0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--max_patches", type=int, default=0)
    ap.add_argument("--hidden_dim", type=int, default=512)
    ap.add_argument("--embed_dim", type=int, default=256)
    ap.add_argument("--attn_dim", type=int, default=256)
    ap.add_argument("--proj_dim", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.25)
    ap.add_argument("--region_attention_heads", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--align_weight", type=float, default=1.0)
    ap.add_argument("--pathway_weight", type=float, default=0.3)
    ap.add_argument("--ortho_weight", type=float, default=0.01)
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--inner_val_fraction", type=float, default=0.15)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--min_delta", type=float, default=1e-4)
    ap.add_argument("--no_region_relpos", action="store_true")
    pe_group = ap.add_mutually_exclusive_group()
    pe_group.add_argument("--patch_position_encoding", action="store_true", dest="patch_position_encoding")
    pe_group.add_argument("--no_patch_position_encoding", action="store_false", dest="patch_position_encoding")
    ap.set_defaults(patch_position_encoding=False)
    ap.add_argument("--position_num_frequencies", type=int, default=4)
    ap.add_argument("--patch_position_gate_init", type=float, default=0.0)
    ap.add_argument("--no_patch_position_gate", action="store_true")
    ap.add_argument("--no_patch_position_norm", action="store_true")
    ap.add_argument("--finetune_epochs", type=int, default=30)
    ap.add_argument("--finetune_lr", type=float, default=5e-5)
    ap.add_argument("--trunk_lr", type=float, default=5e-5)
    ap.add_argument("--finetune_weight_decay", type=float, default=1e-4)
    ap.add_argument("--finetune_patience", type=int, default=8)
    ap.add_argument("--finetune_val_fraction", type=float, default=0.15)
    ap.add_argument("--finetune_strategy", choices=["full", "head_only", "partial"], default="full")
    ap.add_argument("--no_resample_patches_each_epoch", action="store_true")
    ap.add_argument("--detach_pathway_head", action="store_true",
                    help="stop pathway MSE gradients into visual trunk; pathway becomes auxiliary readout")
    ap.add_argument("--progress", action="store_true")
    ap.add_argument("--seed", type=int, default=20260715)
    args = ap.parse_args()
    args.method = "region_both"
    args.no_patch_position_encoding = not bool(args.patch_position_encoding)
    args.no_early_stopping = False

    mol.set_seed(args.seed)
    out_dir = Path(args.out_dir) / args.encoder
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest = pd.read_csv(STEP2 / "paired_wsi_rna_case_manifest.csv")
    fold_df = pd.read_csv(FOLD_FILE)
    paired_cases = fold_df["case_id"].tolist()
    pathway_raw = rg.load_pathway_targets(paired_cases)
    gene_raw = pd.read_csv(STEP2 / "rna_top_variable_1024_paired_zscore.tsv.gz", sep="\t", index_col=0).loc[paired_cases]
    master = pd.read_csv(STEP1 / "tcga_crc_case_master.csv").set_index("case_id")
    meta = fold_df[["case_id", "fold"]].join(master[list(strict_eval.BINARY_TASKS.values())], on="case_id").set_index("case_id")
    in_dim = infer_dim(manifest, args.encoder)
    detail_path = out_dir / f"finetune_detail_{args.encoder}_{'_'.join(args.tasks)}.csv"
    if detail_path.exists():
        existing = pd.read_csv(detail_path)
        existing = existing[existing["task"].isin(args.tasks)].copy()
        rows = existing.to_dict("records")
    else:
        rows = []
    completed = {(str(row["task"]), int(row["fold"])) for row in rows}
    for fold in sorted(fold_df["fold"].unique()):
        cache = rg.RegionFeatureCache(
            manifest,
            args.encoder,
            args.max_patches,
            args.seed,
            resample_each_epoch=not bool(args.no_resample_patches_each_epoch),
        )
        checkpoint_path = out_dir / f"molecular_pretrain_fold{int(fold) + 1}.pt"
        loaded = load_pretrain_checkpoint(checkpoint_path) if checkpoint_path.exists() else None
        if loaded is not None:
            pretrained_state, pre_info = loaded
            print(f"[resume] loaded molecular checkpoint fold-{int(fold) + 1}", flush=True)
        else:
            pretrained_model, pre_info = pretrain_fold(
                args, int(fold), fold_df, cache, pathway_raw, gene_raw, in_dim, device
            )
            pretrained_state = {k: v.detach().cpu().clone() for k, v in pretrained_model.state_dict().items()}
            save_pretrain_checkpoint(checkpoint_path, pretrained_state, int(fold), pre_info, args)
            del pretrained_model
        for task in args.tasks:
            if (task, int(fold)) in completed:
                print(f"[resume] skip completed {task} fold-{int(fold) + 1}", flush=True)
                continue
            model, _, _ = rg.build(args, in_dim, pathway_raw.shape[1], gene_raw.shape[1], device)
            model.load_state_dict(copy.deepcopy(pretrained_state))
            ft_res = finetune_task_fold(args, model, cache, task, int(fold), fold_df, meta, device)
            ft_res["pretrain_best_epoch"] = pre_info["best_epoch"]
            ft_res["pretrain_stopped_epoch"] = pre_info["stopped_epoch"]
            rows.append(ft_res)
            pd.DataFrame(rows).to_csv(detail_path, index=False)
    detail = pd.DataFrame(rows)
    summary = detail.groupby(["source", "task", "metric"])["value"].agg(["count", "mean", "std"]).reset_index()
    detail.to_csv(out_dir / "finetune_detail.csv", index=False)
    summary.to_csv(out_dir / "finetune_summary.csv", index=False)
    (out_dir / "finetune_config.json").write_text(json.dumps(vars(args) | {"device": str(device), "step2": str(STEP2)}, indent=2))
    print(summary.to_string(index=False), flush=True)
    print(f"[done] {out_dir}", flush=True)


if __name__ == "__main__":
    main()
