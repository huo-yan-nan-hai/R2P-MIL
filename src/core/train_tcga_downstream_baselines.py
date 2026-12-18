#!/usr/bin/env python3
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
from sklearn.metrics import roc_auc_score
from torch import nn

CRC_ROOT = Path(os.environ.get("DATA_ROOT", ".")) / "CRC"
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
import train_region_molecular_guided as region_mol
try:
    import train_region_graph_molecular_guided as region_graph
except ImportError:
    region_graph = None

STEP1 = CRC_ROOT / "data" / "tcga_crc_multimodal_step1_20260707"
STEP2 = Path(os.environ.get("TCGA_CRC_STEP2_DIR", CRC_ROOT / "data" / "tcga_crc_multimodal_step2_20260708"))
FOLD_FILE = STEP2 / "paired_5fold.csv"
DEFAULT_OUT = CRC_ROOT / "results" / "tcga_downstream_baselines_hm20_clean_allpatch_20260722"


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def infer_feature_dim(manifest: pd.DataFrame, encoder: str) -> int:
    path = [p for p in str(manifest.iloc[0][mol.FEATURE_KEYS[encoder]]).split(";") if p][0]
    with h5py.File(path, "r") as f:
        return int(f["features"].shape[1])


def split_inner_train_val(cases: list[str], labels: pd.Series, val_fraction: float, seed: int) -> tuple[list[str], list[str]]:
    cases = list(cases)
    if val_fraction <= 0 or len(cases) < 4:
        return cases, []
    rng = np.random.default_rng(seed)
    y = labels.loc[cases]
    pos = [c for c in cases if int(y.loc[c]) == 1]
    neg = [c for c in cases if int(y.loc[c]) == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)
    n_val = max(1, int(round(len(cases) * val_fraction)))
    n_pos = int(round(n_val * (len(pos) / max(1, len(cases)))))
    n_pos = min(max(1, n_pos), max(0, len(pos) - 1)) if len(pos) > 1 else 0
    n_neg = min(max(1, n_val - n_pos), max(0, len(neg) - 1)) if len(neg) > 1 else 0
    val = set(pos[:n_pos] + neg[:n_neg])
    if not val:
        shuffled = np.array(cases, dtype=object)
        rng.shuffle(shuffled)
        val = set(str(x) for x in shuffled[:n_val])
    train = [c for c in cases if c not in val]
    return sorted(train), sorted(val)


class ABMILClassifier(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, embed_dim: int, dropout: float) -> None:
        super().__init__()
        self.instance = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.ReLU(inplace=True),
        )
        self.attn_v = nn.Linear(embed_dim, embed_dim)
        self.attn_u = nn.Linear(embed_dim, embed_dim)
        self.attn_w = nn.Linear(embed_dim, 1)
        self.head = nn.Sequential(nn.LayerNorm(embed_dim), nn.Dropout(dropout), nn.Linear(embed_dim, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.instance(x)
        logits = self.attn_w(torch.tanh(self.attn_v(h)) * torch.sigmoid(self.attn_u(h))).squeeze(-1)
        attn = torch.softmax(logits, dim=0)
        bag = torch.sum(attn[:, None] * h, dim=0)
        return self.head(bag).squeeze(-1)


class HierMILClassifier(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        embed_dim: int,
        dropout: float,
        region_attention_heads: int,
        use_relpos: bool,
        use_graph: bool,
        graph_heads: int,
        graph_layers: int,
    ) -> None:
        super().__init__()
        self.instance = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.ReLU(inplace=True),
        )
        self.p_v = nn.Linear(embed_dim, embed_dim)
        self.p_u = nn.Linear(embed_dim, embed_dim)
        self.p_w = nn.Linear(embed_dim, 1)
        self.region_norm = nn.LayerNorm(embed_dim)
        self.relpos = (
            region_mol.RelativePositionAttention(embed_dim, region_attention_heads, dropout)
            if use_relpos
            else None
        )
        self.graph = nn.ModuleList(
            [region_graph.RegionGAT(embed_dim, graph_heads, dropout) for _ in range(max(0, graph_layers))]
        ) if use_graph else nn.ModuleList()
        self.r_v = nn.Linear(embed_dim, embed_dim)
        self.r_u = nn.Linear(embed_dim, embed_dim)
        self.r_w = nn.Linear(embed_dim, 1)
        self.slide_norm = nn.LayerNorm(embed_dim)
        self.head = nn.Sequential(nn.LayerNorm(embed_dim), nn.Dropout(dropout), nn.Linear(embed_dim, 1))

    def forward(
        self,
        x: torch.Tensor,
        region_id: torch.Tensor,
        num_regions: int,
        centers: torch.Tensor,
        region_slide: torch.Tensor,
        adj: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = self.instance(x)
        p_logit = self.p_w(torch.tanh(self.p_v(h)) * torch.sigmoid(self.p_u(h))).squeeze(-1)
        p_attn = region_mol.segment_softmax(p_logit, region_id, num_regions)
        region = region_mol.segment_sum(p_attn[:, None] * h, region_id, num_regions)
        region = self.region_norm(region)
        if self.relpos is not None:
            out = region.clone()
            for sid in torch.unique(region_slide):
                mask = region_slide == sid
                if int(mask.sum().item()) <= 1:
                    continue
                z = region[mask].unsqueeze(0)
                c = centers[mask].to(region.device, dtype=region.dtype).unsqueeze(0)
                valid = torch.ones(1, z.shape[1], dtype=torch.bool, device=region.device)
                out[mask] = self.relpos(z, c, valid).squeeze(0)
            region = out
        if len(self.graph):
            if adj is None:
                adj = region_graph.build_region_adj(centers, region_slide, 6)
            for layer in self.graph:
                region = layer(region, adj)
        r_logit = self.r_w(torch.tanh(self.r_v(region)) * torch.sigmoid(self.r_u(region))).squeeze(-1)
        r_attn = torch.softmax(r_logit, dim=0)
        bag = self.slide_norm(torch.sum(r_attn[:, None] * region, dim=0))
        return self.head(bag).squeeze(-1)


def make_model(args, baseline: str, in_dim: int, device: torch.device) -> nn.Module:
    if baseline == "abmil":
        return ABMILClassifier(in_dim, args.hidden_dim, args.embed_dim, args.dropout).to(device)
    if baseline == "habmil_grid8":
        return HierMILClassifier(
            in_dim,
            args.hidden_dim,
            args.embed_dim,
            args.dropout,
            args.region_attention_heads,
            use_relpos=True,
            use_graph=False,
            graph_heads=args.gat_heads,
            graph_layers=0,
        ).to(device)
    if baseline == "msha_image":
        return HierMILClassifier(
            in_dim,
            args.hidden_dim,
            args.embed_dim,
            args.dropout,
            args.region_attention_heads,
            use_relpos=False,
            use_graph=True,
            graph_heads=args.gat_heads,
            graph_layers=args.gat_layers,
        ).to(device)
    raise ValueError(f"Unsupported baseline: {baseline}")


def prepare_case(cache, case_id: str, args, device: torch.device, with_graph: bool, resample: bool | None = None) -> dict:
    x_np, c_np, slide_np = cache.get(case_id, resample=resample)
    region_id_np, num_regions, centers_np, region_slide_np = cache.get_regions(
        case_id,
        args.grid_size,
        resample=resample,
        coords=c_np,
        slide_id=slide_np,
    )
    x = torch.from_numpy(x_np).to(device)
    region_id = torch.from_numpy(region_id_np).to(device)
    centers = torch.from_numpy(centers_np).to(device=device, dtype=torch.float32)
    region_slide = torch.from_numpy(region_slide_np).to(device)
    adj = region_graph.build_region_adj(centers, region_slide, args.knn) if with_graph else None
    return {
        "x": x,
        "region_id": region_id,
        "num_regions": num_regions,
        "centers": centers,
        "region_slide": region_slide,
        "adj": adj,
    }


def forward_cases(model, baseline: str, cache, cases: list[str], args, device: torch.device, train: bool) -> torch.Tensor:
    logits = []
    with_graph = baseline == "msha_image"
    for cid in cases:
        if baseline == "abmil":
            x_np, _, _ = cache.get(cid, resample=train)
            logits.append(model(torch.from_numpy(x_np).to(device)))
        else:
            g = prepare_case(cache, cid, args, device, with_graph=with_graph, resample=train)
            logits.append(model(g["x"], g["region_id"], g["num_regions"], g["centers"], g["region_slide"], g["adj"]))
    return torch.stack(logits, dim=0)


@torch.no_grad()
def evaluate_auc(model, baseline: str, cache, cases: list[str], y: np.ndarray, args, device: torch.device) -> float | None:
    model.eval()
    probs = []
    for start in range(0, len(cases), args.batch_size):
        batch_cases = cases[start:start + args.batch_size]
        logits = forward_cases(model, baseline, cache, batch_cases, args, device, train=False)
        probs.append(torch.sigmoid(logits).detach().cpu().numpy())
    prob = np.concatenate(probs)
    if len(np.unique(y)) < 2:
        return None
    return float(roc_auc_score(y, prob))


def train_one_fold(args, baseline: str, encoder: str, task: str, fold: int, fold_df, meta, cache, in_dim: int, device: torch.device) -> dict:
    col = strict_eval.BINARY_TASKS[task]
    outer_train = fold_df.loc[fold_df["fold"] != fold, "case_id"].tolist()
    heldout_all = fold_df.loc[fold_df["fold"] == fold, "case_id"].tolist()
    label_series = meta[col]
    outer_train = [c for c in outer_train if pd.notna(label_series.loc[c])]
    heldout = [c for c in heldout_all if pd.notna(label_series.loc[c])]
    inner_train, inner_val = split_inner_train_val(outer_train, label_series, args.inner_val_fraction, args.seed + 1009 * fold)
    y_train = label_series.loc[inner_train].astype(int).to_numpy()
    y_val = label_series.loc[inner_val].astype(int).to_numpy() if inner_val else np.asarray([], dtype=int)
    y_test = label_series.loc[heldout].astype(int).to_numpy()

    model = make_model(args, baseline, in_dim, device)
    pos = max(1, int(y_train.sum()))
    neg = max(1, int(len(y_train) - y_train.sum()))
    pos_weight = torch.tensor([neg / pos], dtype=torch.float32, device=device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_state = None
    best_score = -float("inf")
    best_epoch = 0
    bad_epochs = 0
    idx = np.arange(len(inner_train))
    rng = np.random.default_rng(args.seed + fold)
    label = f"{encoder}/{baseline}/{task} fold-{fold + 1}"

    for epoch in range(1, args.epochs + 1):
        model.train()
        cache.set_epoch(epoch)
        rng.shuffle(idx)
        losses = []
        batch_iter = range(0, len(idx), args.batch_size)
        if args.progress and tqdm is not None:
            batch_iter = tqdm(batch_iter, desc=f"{label} ep {epoch}/{args.epochs}", dynamic_ncols=True, leave=True, mininterval=5)
        for start in batch_iter:
            batch_idx = idx[start:start + args.batch_size]
            batch_cases = [inner_train[int(i)] for i in batch_idx]
            y = torch.from_numpy(y_train[batch_idx].astype(np.float32)).to(device)
            logits = forward_cases(model, baseline, cache, batch_cases, args, device, train=True)
            loss = loss_fn(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))

        val_auc = evaluate_auc(model, baseline, cache, inner_val, y_val, args, device) if inner_val else None
        score = val_auc if val_auc is not None else -float(np.mean(losses))
        if score > best_score + args.min_delta:
            best_score = float(score)
            best_epoch = epoch
            bad_epochs = 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            mark = "*"
        else:
            bad_epochs += 1
            mark = ""
        print(
            f"{label} ep {epoch}/{args.epochs} loss={mol.fmt_float(float(np.mean(losses)))} "
            f"val_auc={mol.fmt_float(val_auc)} best={mol.fmt_float(best_score)}@ep{best_epoch}{mark} "
            f"bad={bad_epochs}/{args.patience}",
            flush=True,
        )
        if bad_epochs >= args.patience:
            break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    test_auc = evaluate_auc(model, baseline, cache, heldout, y_test, args, device)
    print(f"{label} done test_auc={mol.fmt_float(test_auc)} best_ep={best_epoch}", flush=True)
    return {
        "source": f"{encoder}_{baseline}",
        "task": task,
        "metric": "auc",
        "fold": int(fold),
        "value": test_auc,
        "n_train": int(len(outer_train)),
        "n_test": int(len(heldout)),
        "n_pos_train": int(label_series.loc[outer_train].astype(int).sum()),
        "n_pos_test": int(y_test.sum()),
        "best_epoch": int(best_epoch),
        "best_val_auc": None if best_score == -float("inf") else float(best_score),
    }


def run_raw(args, encoder: str, fold_df, meta, out_dir: Path) -> None:
    rows = []
    strict_eval.eval_raw_baseline(encoder, fold_df, meta, rows)
    detail = pd.DataFrame(rows)
    detail.to_csv(out_dir / f"baseline_detail_{encoder}_mean_pool.csv", index=False)
    summary = detail.groupby(["source", "task", "metric"])["value"].agg(["count", "mean", "std"]).reset_index()
    summary.to_csv(out_dir / f"baseline_summary_{encoder}_mean_pool.csv", index=False)
    print(summary.to_string(index=False), flush=True)
    print(f"[done] {out_dir / f'baseline_summary_{encoder}_mean_pool.csv'}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", choices=["crc_dsp", "uni2h"], default="crc_dsp")
    ap.add_argument("--baselines", nargs="+", choices=["mean_pool", "abmil", "habmil_grid8", "msha_image"], required=True)
    ap.add_argument("--tasks", nargs="+", default=list(strict_eval.BINARY_TASKS), choices=list(strict_eval.BINARY_TASKS))
    ap.add_argument("--out_dir", default=str(DEFAULT_OUT))
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--max_patches", type=int, default=0)
    ap.add_argument("--grid_size", type=float, default=3584.0)
    ap.add_argument("--hidden_dim", type=int, default=512)
    ap.add_argument("--embed_dim", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.25)
    ap.add_argument("--region_attention_heads", type=int, default=4)
    ap.add_argument("--knn", type=int, default=6)
    ap.add_argument("--gat_heads", type=int, default=4)
    ap.add_argument("--gat_layers", type=int, default=1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--inner_val_fraction", type=float, default=0.15)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--min_delta", type=float, default=1e-4)
    ap.add_argument("--progress", action="store_true")
    ap.add_argument("--no_resample_patches_each_epoch", action="store_true")
    ap.add_argument("--seed", type=int, default=20260715)
    args = ap.parse_args()

    set_seed(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest = pd.read_csv(STEP2 / "paired_wsi_rna_case_manifest.csv")
    fold_df = pd.read_csv(FOLD_FILE)
    master = pd.read_csv(STEP1 / "tcga_crc_case_master.csv").set_index("case_id")
    label_cols = list(strict_eval.BINARY_TASKS.values()) + [strict_eval.SURV_TIME, strict_eval.SURV_EVENT]
    meta = fold_df[["case_id", "fold"]].join(master[label_cols], on="case_id").set_index("case_id")
    (out_dir / "baseline_config.json").write_text(json.dumps(vars(args) | {"device": str(device), "step2": str(STEP2)}, indent=2))

    if "mean_pool" in args.baselines:
        run_raw(args, args.encoder, fold_df, meta, out_dir)

    train_baselines = [b for b in args.baselines if b != "mean_pool"]
    if not train_baselines:
        return

    in_dim = infer_feature_dim(manifest, args.encoder)
    cache = region_mol.RegionFeatureCache(
        manifest,
        args.encoder,
        args.max_patches,
        args.seed,
        resample_each_epoch=not bool(args.no_resample_patches_each_epoch),
    )
    rows = []
    for baseline in train_baselines:
        for task in args.tasks:
            for fold in sorted(fold_df["fold"].unique()):
                rows.append(train_one_fold(args, baseline, args.encoder, task, int(fold), fold_df, meta, cache, in_dim, device))
        detail = pd.DataFrame(rows)
        detail.to_csv(out_dir / f"baseline_detail_{args.encoder}_{baseline}.csv", index=False)
        summary = detail.groupby(["source", "task", "metric"])["value"].agg(["count", "mean", "std"]).reset_index()
        summary.to_csv(out_dir / f"baseline_summary_{args.encoder}_{baseline}.csv", index=False)
        print(summary.to_string(index=False), flush=True)
    print(f"[done] {out_dir}", flush=True)


if __name__ == "__main__":
    main()
