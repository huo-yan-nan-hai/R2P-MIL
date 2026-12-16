#!/usr/bin/env python3
"""Molecular-guided pathology representation learning with leakage-safe 5-fold CV.

For each fold we train an attention-MIL slide encoder on the training cases and
produce out-of-fold (OOF) slide embeddings for the held-out cases. Concatenating
across folds yields OOF embeddings for all 364 paired cases in which no case ever
saw its own molecular target during training. These embeddings feed the
downstream transfer evaluation (eval_downstream_transfer.py).

Methods (what shapes the representation):
  - pathway : regress 10 curated pathway scores (MSE).           [A: reliable re-run]
  - align   : InfoNCE alignment slide-embedding <-> bulk RNA.     [C: molecular guidance]
  - both    : pathway MSE + lambda * InfoNCE.                     [C]
  - hier    : hierarchical region-token<->pathway attention MIL   [C: planned new point]
              (fine, region level) + slide<->RNA InfoNCE (coarse, global level).

Target standardization (pathway z-score, gene z-score) is fit on TRAINING cases
only, per fold, to avoid the global-zscore leakage in the previous step2 file.
"""
from __future__ import annotations
import os

import argparse
import hashlib
import json
import random
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch

try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None
from torch import nn

import eval_downstream_transfer_strict_kfold as strict_eval


CRC_ROOT = Path("/home/datasets/public_datasets/zyb_data/CRC")
STEP1 = CRC_ROOT / "data" / "tcga_crc_multimodal_step1_20260707"
STEP2 = Path(os.environ.get("TCGA_CRC_STEP2_DIR", CRC_ROOT / "data" / "tcga_crc_multimodal_step2_20260708"))
FOLD_FILE = STEP2 / "paired_5fold.csv"
DEFAULT_OUT = CRC_ROOT / "results" / "tcga_mol_guided_repr_20260709"

FEATURE_KEYS = {"crc_dsp": "crc_dsp_feature_h5s", "uni2h": "uni2h_feature_h5s"}
EXPECTED_HALLMARK_N = int(os.environ.get("TCGA_CRC_EXPECTED_HALLMARK_N", "50"))


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def compact_run_label(log_context: dict) -> str:
    source = str(log_context.get("source", "")).strip()
    encoder = str(log_context.get("encoder", "")).strip()
    method = str(log_context.get("method", "")).strip()
    if source and not (encoder and method):
        for suffix in ("pathway", "align", "both", "hier"):
            marker = f"_{suffix}"
            if source.endswith(marker):
                encoder = source[: -len(marker)]
                method = suffix
                break
    if encoder and method:
        label = f"{encoder}/{method}"
    else:
        label = source or "run"
    if log_context.get("fold", "") != "":
        label += f" fold-{int(log_context['fold']) + 1}"
    stage = str(log_context.get("stage", "")).strip()
    if stage and stage not in {"strict_kfold", "oof"}:
        label += f" {stage}"
    return label


def fmt_float(value, digits: int = 4) -> str:
    if value is None:
        return "NA"
    try:
        return f"{float(value):.{digits}f}"
    except Exception:
        return str(value)



def load_pathway_targets(case_ids: list[str]) -> pd.DataFrame:
    path = STEP2 / "pathway_targets_paired_raw.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Expected Hallmark pathway target file not found: {path}. "
            "Set TCGA_CRC_STEP2_DIR to the Hallmark/HVG step2 directory."
        )
    df = pd.read_csv(path)
    if "case_id" in df.columns:
        df = df.set_index("case_id")
    missing = [cid for cid in case_ids if cid not in df.index]
    if missing:
        raise KeyError(f"{len(missing)} case_ids missing from Hallmark pathway targets, first={missing[:5]}")
    if df.shape[1] != EXPECTED_HALLMARK_N or not all(str(c).startswith("HALLMARK_") for c in df.columns):
        raise ValueError(
            f"Expected {EXPECTED_HALLMARK_N} MSigDB Hallmark columns, got shape={df.shape}, "
            f"first_cols={list(df.columns[:5])}"
        )
    return df.loc[case_ids]

def pearson_by_col(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    out = []
    for j in range(y_true.shape[1]):
        a = y_true[:, j] - y_true[:, j].mean()
        b = y_pred[:, j] - y_pred[:, j].mean()
        denom = np.sqrt(np.sum(a * a) * np.sum(b * b))
        out.append(float(np.sum(a * b) / denom) if denom > 0 else 0.0)
    return np.asarray(out, dtype=np.float64)


class CaseFeatureCache:
    """Loads per-case patch features with optional epoch-wise subsampling.

    max_patches <= 0 means all patches. During training, epoch-wise resampling
    can draw a fresh deterministic subset for every case at every epoch. During
    validation/test embedding, callers use resample=False so the subset is fixed
    and evaluation stays reproducible.
    """

    def __init__(
        self,
        manifest: pd.DataFrame,
        encoder: str,
        max_patches: int,
        seed: int,
        resample_each_epoch: bool = False,
    ) -> None:
        self.key = FEATURE_KEYS[encoder]
        self.max_patches = max_patches
        self.seed = seed
        self.resample_each_epoch = resample_each_epoch
        self.epoch = 0
        self.paths = {r["case_id"]: [p for p in str(r[self.key]).split(";") if p] for _, r in manifest.iterrows()}
        self._cache: dict[str, np.ndarray] = {}
        self._shape_cache: dict[str, tuple[list[int], int | None]] = {}

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _case_seed(self, case_id: str, epoch: int | None = None) -> int:
        digest = hashlib.md5(case_id.encode("utf-8")).hexdigest()
        seed = self.seed + int(digest[:8], 16)
        if epoch is not None:
            seed += int(epoch) * 1000003
        return seed

    def _shapes(self, case_id: str) -> tuple[list[int], int | None]:
        if case_id in self._shape_cache:
            return self._shape_cache[case_id]
        shapes = []
        dim = None
        for path in self.paths[case_id]:
            with h5py.File(path, "r") as f:
                n, d = f["features"].shape
            shapes.append(int(n))
            dim = int(d)
        self._shape_cache[case_id] = (shapes, dim)
        return shapes, dim

    def get(self, case_id: str, resample: bool | None = None) -> np.ndarray:
        if resample is None:
            resample = self.resample_each_epoch
        use_cache = not bool(resample)
        if use_cache and case_id in self._cache:
            return self._cache[case_id]

        paths = self.paths[case_id]
        shapes, dim = self._shapes(case_id)
        total = int(sum(shapes))
        if total == 0:
            x = np.zeros((0, int(dim or 0)), dtype=np.float32)
            if use_cache:
                self._cache[case_id] = x
            return x

        if 0 < self.max_patches < total:
            epoch = self.epoch if resample else None
            rng = np.random.default_rng(self._case_seed(case_id, epoch))
            selected = np.sort(rng.choice(total, size=self.max_patches, replace=False))
        else:
            selected = np.arange(total, dtype=np.int64)

        arrays = []
        offset = 0
        for path, n in zip(paths, shapes):
            local = selected[(selected >= offset) & (selected < offset + n)] - offset
            offset += n
            if len(local) == 0:
                continue
            local = np.asarray(local, dtype=np.int64)
            with h5py.File(path, "r") as f:
                arrays.append(f["features"][local])
        x = np.concatenate(arrays, axis=0) if len(arrays) > 1 else arrays[0]
        x = x.astype(np.float32, copy=False)
        if use_cache:
            self._cache[case_id] = x
        return x

class GatedAttentionMIL(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, embed_dim: int, n_pathways: int, proj_dim: int, dropout: float) -> None:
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
        self.norm = nn.LayerNorm(embed_dim)
        self.pathway_head = nn.Sequential(
            nn.Linear(embed_dim, embed_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, n_pathways),
        )
        self.slide_proj = nn.Linear(embed_dim, proj_dim)

    def forward(self, x: torch.Tensor) -> dict:
        h = self.instance(x)
        logits = self.attn_w(torch.tanh(self.attn_v(h)) * torch.sigmoid(self.attn_u(h))).squeeze(-1)
        attn = torch.softmax(logits, dim=0)
        bag = self.norm(torch.sum(attn[:, None] * h, dim=0))
        return {
            "embedding": bag,
            "pathway": self.pathway_head(bag),
            "proj": self.slide_proj(bag),
        }


class HierPathwayMIL(nn.Module):
    """Hierarchical region-token <-> pathway alignment MIL.

    Each pathway owns a learnable prototype. Patch tokens are scored against every
    pathway prototype to form a pathway-specific attention over patches; the
    resulting pathway region embedding predicts that pathway's score, i.e. every
    pathway is aligned to the WSI regions that drive it (fine, region level). A
    separate gated-attention bag gives the slide embedding used downstream and for
    the global slide<->RNA InfoNCE (coarse, global level). Same forward interface
    as GatedAttentionMIL (embedding / pathway / proj) so the training loop and the
    downstream evaluation are unchanged.
    """

    def __init__(self, in_dim: int, hidden_dim: int, embed_dim: int, n_pathways: int, proj_dim: int, dropout: float) -> None:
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
        self.norm = nn.LayerNorm(embed_dim)
        self.slide_proj = nn.Linear(embed_dim, proj_dim)
        self.pathway_key = nn.Linear(embed_dim, embed_dim)
        self.pathway_proto = nn.Parameter(torch.randn(n_pathways, embed_dim) * 0.02)
        self.pathway_bias = nn.Parameter(torch.zeros(n_pathways))
        self.pathway_temp = float(embed_dim) ** 0.5

    def forward(self, x: torch.Tensor) -> dict:
        h = self.instance(x)  # [N, D]
        logits = self.attn_w(torch.tanh(self.attn_v(h)) * torch.sigmoid(self.attn_u(h))).squeeze(-1)
        attn = torch.softmax(logits, dim=0)
        bag = self.norm(torch.sum(attn[:, None] * h, dim=0))
        # region-token <-> pathway attention: softmax over patches, per pathway.
        sim = (self.pathway_key(h) @ self.pathway_proto.t()) / self.pathway_temp  # [N, P]
        patch_attn = torch.softmax(sim, dim=0)  # [N, P]
        region = patch_attn.t() @ h  # [P, D] pathway-specific region embedding
        pathway = (region * self.pathway_proto).sum(dim=-1) + self.pathway_bias  # [P]
        return {
            "embedding": bag,
            "pathway": pathway,
            "proj": self.slide_proj(bag),
        }


class GeneEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, proj_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, proj_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def info_nce(
    slide_proj: torch.Tensor,
    gene_proj: torch.Tensor,
    temperature: float,
    slide_queue: torch.Tensor | None = None,
    gene_queue: torch.Tensor | None = None,
) -> torch.Tensor:
    s = nn.functional.normalize(slide_proj, dim=1)
    g = nn.functional.normalize(gene_proj, dim=1)
    gene_bank = g if gene_queue is None or gene_queue.numel() == 0 else torch.cat([g, gene_queue.to(g.device)], dim=0)
    slide_bank = s if slide_queue is None or slide_queue.numel() == 0 else torch.cat([s, slide_queue.to(s.device)], dim=0)
    logits = s @ gene_bank.t() / temperature
    logits_t = g @ slide_bank.t() / temperature
    labels = torch.arange(s.shape[0], device=s.device)
    return 0.5 * (nn.functional.cross_entropy(logits, labels) + nn.functional.cross_entropy(logits_t, labels))


def sinkhorn_log(cost: torch.Tensor, a: torch.Tensor, b: torch.Tensor, eps: float, iters: int) -> torch.Tensor:
    """Entropic OT plan via log-domain Sinkhorn. cost:(n,m) a:(n,) b:(m,)."""
    log_a = torch.log(a.clamp_min(torch.finfo(a.dtype).tiny))
    log_b = torch.log(b.clamp_min(torch.finfo(b.dtype).tiny))
    K = -cost / eps
    f = torch.zeros_like(a)
    g = torch.zeros_like(b)
    for _ in range(max(1, iters)):
        f = log_a - torch.logsumexp(K + g[None, :], dim=1)
        g = log_b - torch.logsumexp(K + f[:, None], dim=0)
    return torch.exp(f[:, None] + K + g[None, :])


def sinkhorn_align_loss(slide_proj: torch.Tensor, gene_proj: torch.Tensor, eps: float, iters: int) -> torch.Tensor:
    """Sinkhorn-OT replacement for batch-level slide<->RNA InfoNCE."""
    s = nn.functional.normalize(slide_proj, dim=1)
    g = nn.functional.normalize(gene_proj, dim=1)
    b = s.shape[0]
    if b < 2:
        return (1.0 - (s * g).sum(dim=1)).mean()
    cost = 1.0 - s @ g.t()
    marg = torch.full((b,), 1.0 / b, device=s.device, dtype=s.dtype)
    plan = sinkhorn_log(cost, marg, marg, eps, iters)
    tiny = torch.finfo(plan.dtype).tiny
    assign = (b * plan).clamp_min(tiny)
    diag = torch.arange(b, device=s.device)
    return -torch.log(assign[diag, diag]).mean()


def _pathway_negative_mask(
    pathway_target: torch.Tensor,
    threshold: float,
    min_negatives: int,
    extra_bank: int = 0,
) -> tuple[torch.Tensor, float]:
    """Allowed contrastive targets after removing pathway-similar false negatives.

    The diagonal positive is always kept. Queue entries, when present, are kept
    because their pathway targets are not tracked in the old queue format.
    """
    p = nn.functional.normalize(pathway_target.detach().float(), dim=1)
    sim = p @ p.t()
    bsz = int(sim.shape[0])
    device = sim.device
    allowed = torch.ones(bsz, bsz + int(extra_bank), dtype=torch.bool, device=device)
    in_batch = sim < float(threshold)
    in_batch.fill_diagonal_(True)
    allowed[:, :bsz] = in_batch
    min_negatives = max(0, int(min_negatives))
    if min_negatives > 0 and bsz > 1:
        eye = torch.eye(bsz, dtype=torch.bool, device=device)
        for i in range(bsz):
            neg_allowed = allowed[i, :bsz].clone()
            neg_allowed[i] = False
            current = int(neg_allowed.sum().item()) + int(extra_bank)
            if current >= min_negatives:
                continue
            candidates = torch.arange(bsz, device=device)[~eye[i]]
            order = candidates[torch.argsort(sim[i, candidates])]
            need = min(min_negatives - current, int(order.numel()))
            if need > 0:
                allowed[i, order[:need]] = True
    removed = (~allowed[:, :bsz]).float().sum()
    possible = max(1, bsz * max(0, bsz - 1))
    return allowed, float(removed.item() / possible)


def pathway_aware_info_nce(
    slide_proj: torch.Tensor,
    gene_proj: torch.Tensor,
    pathway_target: torch.Tensor,
    temperature: float,
    false_negative_threshold: float,
    min_negatives: int,
    slide_queue: torch.Tensor | None = None,
    gene_queue: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float]:
    s = nn.functional.normalize(slide_proj, dim=1)
    g = nn.functional.normalize(gene_proj, dim=1)
    gene_bank = g if gene_queue is None or gene_queue.numel() == 0 else torch.cat([g, gene_queue.to(g.device)], dim=0)
    slide_bank = s if slide_queue is None or slide_queue.numel() == 0 else torch.cat([s, slide_queue.to(s.device)], dim=0)
    logits = s @ gene_bank.t() / temperature
    logits_t = g @ slide_bank.t() / temperature
    labels = torch.arange(s.shape[0], device=s.device)
    allowed, removed_ratio = _pathway_negative_mask(
        pathway_target,
        threshold=false_negative_threshold,
        min_negatives=min_negatives,
        extra_bank=max(0, int(gene_bank.shape[0] - g.shape[0])),
    )
    logits = logits.masked_fill(~allowed.to(logits.device), torch.finfo(logits.dtype).min)
    logits_t = logits_t.masked_fill(~allowed.to(logits_t.device), torch.finfo(logits_t.dtype).min)
    loss = 0.5 * (nn.functional.cross_entropy(logits, labels) + nn.functional.cross_entropy(logits_t, labels))
    return loss, removed_ratio


def compute_align_loss(
    args,
    slide_proj: torch.Tensor,
    gene_proj: torch.Tensor,
    pathway_target: torch.Tensor | None = None,
    slide_queue: torch.Tensor | None = None,
    gene_queue: torch.Tensor | None = None,
) -> tuple[torch.Tensor, float]:
    if getattr(args, "align_mode", "infonce") == "ot":
        return sinkhorn_align_loss(
            slide_proj,
            gene_proj,
            getattr(args, "align_sinkhorn_eps", 0.05),
            getattr(args, "align_sinkhorn_iters", 50),
        ), 0.0
    if bool(getattr(args, "pathway_aware_infonce", False)):
        if pathway_target is None:
            raise ValueError("pathway-aware InfoNCE requires pathway_target for the current batch")
        return pathway_aware_info_nce(
            slide_proj,
            gene_proj,
            pathway_target,
            args.temperature,
            getattr(args, "pathway_false_negative_threshold", 0.9),
            getattr(args, "pathway_min_negatives", 1),
            slide_queue,
            gene_queue,
        )
    return info_nce(slide_proj, gene_proj, args.temperature, slide_queue, gene_queue), 0.0


def enqueue_embeddings(
    queue: torch.Tensor | None,
    values: torch.Tensor,
    max_size: int,
) -> torch.Tensor | None:
    if max_size <= 0:
        return None
    values = nn.functional.normalize(values.detach(), dim=1).cpu()
    if queue is None or queue.numel() == 0:
        updated = values
    else:
        updated = torch.cat([queue, values], dim=0)
    if updated.shape[0] > max_size:
        updated = updated[-max_size:]
    return updated


def zscore_fit(train: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = train.mean(axis=0)
    std = train.std(axis=0)
    std[std == 0] = 1.0
    return mean, std


PATHWAY_METHODS = {"pathway", "both", "hier"}
ALIGN_METHODS = {"align", "both", "hier"}


def build_models(args, in_dim: int, n_pathways: int, n_genes: int, device: torch.device):
    method = getattr(args, "method", "")
    mil_cls = HierPathwayMIL if method == "hier" else GatedAttentionMIL
    model = mil_cls(
        in_dim, args.hidden_dim, args.embed_dim, n_pathways, args.proj_dim, args.dropout
    ).to(device)
    gene_enc = GeneEncoder(n_genes, args.hidden_dim, args.proj_dim, args.dropout).to(device)
    params = list(model.parameters()) + (
        list(gene_enc.parameters()) if method in ALIGN_METHODS else []
    )
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    return model, gene_enc, opt




def evaluate_molecular_loss(args, model, gene_enc, cache, cases, p_target, g_target, device):
    mse = nn.MSELoss()
    model.eval()
    gene_enc.eval()
    total_loss = 0.0
    total_pathway_loss = 0.0
    total_align_loss = 0.0
    n_cases_seen = 0
    with torch.no_grad():
        for start in range(0, len(cases), args.batch_size):
            batch_cases = cases[start : start + args.batch_size]
            embeds, projs = [], []
            for cid in batch_cases:
                x = torch.from_numpy(cache.get(cid, resample=False)).to(device)
                out = model(x)
                embeds.append(out["pathway"])
                projs.append(out["proj"])
            idx = slice(start, start + len(batch_cases))
            pred = torch.stack(embeds, dim=0)
            loss = torch.tensor(0.0, device=device)
            pathway_loss = torch.tensor(0.0, device=device)
            align_loss = torch.tensor(0.0, device=device)
            if args.method in PATHWAY_METHODS:
                pathway_loss = mse(pred, p_target[idx])
                loss = loss + args.pathway_weight * pathway_loss
            if args.method in ALIGN_METHODS:
                slide_proj = torch.stack(projs, dim=0)
                gene_proj = gene_enc(g_target[idx])
                align_loss, _ = compute_align_loss(args, slide_proj, gene_proj, p_target[idx])
                loss = loss + args.align_weight * align_loss
            bs = len(batch_cases)
            total_loss += float(loss.item()) * bs
            total_pathway_loss += float(pathway_loss.item()) * bs
            total_align_loss += float(align_loss.item()) * bs
            n_cases_seen += bs
    denom = max(1, n_cases_seen)
    return {
        "val_loss": total_loss / denom,
        "val_pathway_loss": total_pathway_loss / denom,
        "val_align_loss": total_align_loss / denom,
        "val_cases": int(n_cases_seen),
    }


def _state_to_cpu(module):
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def _restore_state(module, state, device):
    module.load_state_dict({k: v.to(device) for k, v in state.items()})


def train_loop(
    args,
    model,
    gene_enc,
    opt,
    cache,
    train_cases,
    p_target,
    g_target,
    device,
    seed,
    log_context=None,
    val_cases=None,
    p_val=None,
    g_val=None,
):
    mse = nn.MSELoss()
    train_idx = np.arange(len(train_cases))
    rng = np.random.default_rng(seed)
    log_context = dict(log_context or {})
    log_context.setdefault("encoder", getattr(args, "encoder", ""))
    log_context.setdefault("method", getattr(args, "method", ""))
    use_progress = bool(getattr(args, "progress", False)) and tqdm is not None
    use_early = (
        val_cases is not None
        and p_val is not None
        and g_val is not None
        and len(val_cases) > 0
        and bool(getattr(args, "early_stopping", False))
        and int(getattr(args, "patience", 0)) > 0
    )
    best_loss = float("inf")
    best_epoch = 0
    bad_epochs = 0
    best_model_state = None
    best_gene_state = None
    min_delta = float(getattr(args, "min_delta", 0.0))
    patience = int(getattr(args, "patience", 0))
    align_queue_size = int(getattr(args, "align_queue_size", 0))
    slide_queue = None
    gene_queue = None

    for epoch in range(1, args.epochs + 1):
        if hasattr(cache, "set_epoch"):
            cache.set_epoch(epoch)
        model.train()
        gene_enc.train()
        rng.shuffle(train_idx)
        total_loss = 0.0
        total_pathway_loss = 0.0
        total_align_loss = 0.0
        total_removed_ratio = 0.0
        n_steps = 0
        n_cases_seen = 0
        batch_starts = range(0, len(train_idx), args.batch_size)
        run_label = compact_run_label(log_context)
        if use_progress:
            batch_iter = tqdm(
                batch_starts,
                desc=f"{run_label} ep {epoch}/{args.epochs}",
                dynamic_ncols=True,
                leave=True,
                miniters=max(1, len(batch_starts)),
                mininterval=30,
            )
        else:
            batch_iter = batch_starts
        for start in batch_iter:
            batch_idx = train_idx[start : start + args.batch_size]
            embeds, projs = [], []
            for bi in batch_idx:
                x = torch.from_numpy(cache.get(train_cases[bi], resample=bool(getattr(cache, "resample_each_epoch", False)))).to(device)
                out = model(x)
                embeds.append(out["pathway"])
                projs.append(out["proj"])
            pred = torch.stack(embeds, dim=0)
            loss = torch.tensor(0.0, device=device)
            pathway_loss = torch.tensor(0.0, device=device)
            align_loss = torch.tensor(0.0, device=device)
            if args.method in PATHWAY_METHODS:
                pathway_loss = mse(pred, p_target[batch_idx])
                loss = loss + args.pathway_weight * pathway_loss
            if args.method in ALIGN_METHODS:
                slide_proj = torch.stack(projs, dim=0)
                gene_proj = gene_enc(g_target[batch_idx])
                align_loss, removed_ratio = compute_align_loss(
                    args,
                    slide_proj,
                    gene_proj,
                    p_target[batch_idx],
                    slide_queue,
                    gene_queue,
                )
                loss = loss + args.align_weight * align_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if args.method in ALIGN_METHODS and align_queue_size > 0:
                slide_queue = enqueue_embeddings(slide_queue, slide_proj, align_queue_size)
                gene_queue = enqueue_embeddings(gene_queue, gene_proj, align_queue_size)
            bs = len(batch_idx)
            total_loss += float(loss.item()) * bs
            total_pathway_loss += float(pathway_loss.item()) * bs
            total_align_loss += float(align_loss.item()) * bs
            total_removed_ratio += float(removed_ratio) * bs
            n_steps += 1
            n_cases_seen += bs
        denom = max(1, n_cases_seen)
        rec = {
            **log_context,
            "epoch": epoch,
            "epochs": int(args.epochs),
            "train_loss": total_loss / denom,
            "pathway_loss": total_pathway_loss / denom,
            "align_loss": total_align_loss / denom,
            "pathway_false_negative_removed": total_removed_ratio / denom,
            "n_steps": int(n_steps),
            "n_cases": int(n_cases_seen),
            "batch_size": int(args.batch_size),
            "max_patches": int(args.max_patches),
            "align_queue_size": int(align_queue_size),
            "pathway_aware_infonce": bool(getattr(args, "pathway_aware_infonce", False)),
        }
        if use_early:
            val_rec = evaluate_molecular_loss(args, model, gene_enc, cache, val_cases, p_val, g_val, device)
            rec.update(val_rec)
            current = float(val_rec["val_loss"])
            if current < best_loss - min_delta:
                best_loss = current
                best_epoch = epoch
                bad_epochs = 0
                best_model_state = _state_to_cpu(model)
                best_gene_state = _state_to_cpu(gene_enc)
                rec["best_epoch"] = int(best_epoch)
                rec["best_val_loss"] = float(best_loss)
                rec["early_stop_bad_epochs"] = int(bad_epochs)
                rec["is_best"] = True
            else:
                bad_epochs += 1
                rec["best_epoch"] = int(best_epoch)
                rec["best_val_loss"] = float(best_loss)
                rec["early_stop_bad_epochs"] = int(bad_epochs)
                rec["is_best"] = False
        summary = (
            f"{run_label} ep {epoch}/{args.epochs} "
            f"loss={fmt_float(rec['train_loss'])} "
            f"path={fmt_float(rec['pathway_loss'])} "
            f"align={fmt_float(rec['align_loss'])}"
        )
        if bool(getattr(args, "pathway_aware_infonce", False)):
            summary += f" fn_mask={fmt_float(rec['pathway_false_negative_removed'])}"
        if align_queue_size > 0:
            qn = 0 if gene_queue is None else int(gene_queue.shape[0])
            summary += f" q={qn}/{align_queue_size}"
        if use_early:
            marker = "*" if rec.get("is_best") else ""
            summary += (
                f" val={fmt_float(rec.get('val_loss'))} "
                f"best={fmt_float(rec.get('best_val_loss'))}@ep{rec.get('best_epoch', 0)}{marker} "
                f"bad={rec.get('early_stop_bad_epochs', 0)}/{patience}"
            )
        print(summary, flush=True)
        if use_early and bad_epochs >= patience:
            stop_rec = {
                **log_context,
                "event": "early_stop",
                "epoch": int(epoch),
                "best_epoch": int(best_epoch),
                "best_val_loss": float(best_loss),
                "patience": int(patience),
            }
            print(
                f"{run_label} early-stop ep {epoch}: "
                f"best={fmt_float(best_loss)}@ep{best_epoch}, patience={patience}",
                flush=True,
            )
            break

    if use_early and best_model_state is not None:
        _restore_state(model, best_model_state, device)
        _restore_state(gene_enc, best_gene_state, device)
    return {
        "early_stopping": bool(use_early),
        "best_epoch": int(best_epoch or args.epochs),
        "best_val_loss": None if best_loss == float("inf") else float(best_loss),
        "stopped_epoch": int(epoch),
    }


def embed_cases(model, cache, cases, device):
    model.eval()
    embeds, preds = [], []
    with torch.no_grad():
        for cid in cases:
            x = torch.from_numpy(cache.get(cid, resample=False)).to(device)
            out = model(x)
            embeds.append(out["embedding"].cpu().numpy())
            preds.append(out["pathway"].cpu().numpy())
    return np.vstack(embeds), np.vstack(preds)


def split_inner_train_val(cases: list[str], val_fraction: float, seed: int) -> tuple[list[str], list[str]]:
    if val_fraction <= 0:
        return list(cases), []
    rng = np.random.default_rng(seed)
    shuffled = np.array(list(cases), dtype=object)
    rng.shuffle(shuffled)
    n_val = int(round(len(shuffled) * val_fraction))
    n_val = max(1, min(len(shuffled) - 1, n_val))
    val_cases = sorted(str(x) for x in shuffled[:n_val])
    train_cases = sorted(str(x) for x in shuffled[n_val:])
    return train_cases, val_cases


def run_full_fit(
    args,
    fold_df: pd.DataFrame,
    cache: CaseFeatureCache,
    pathway_raw: pd.DataFrame,
    gene_raw: pd.DataFrame,
    in_dim: int,
    device: torch.device,
) -> dict:
    """Train one model on ALL paired cases to obtain a single coherent embedding
    space for downstream transfer. Downstream clinical labels (MSI/stage/TMB/
    survival) are never used here, so frozen-feature transfer stays leakage-safe.
    """
    all_cases = fold_df["case_id"].tolist()
    p_mean, p_std = zscore_fit(pathway_raw.loc[all_cases].to_numpy(np.float64))
    g_mean, g_std = zscore_fit(gene_raw.loc[all_cases].to_numpy(np.float64))
    p_target = torch.from_numpy(
        ((pathway_raw.loc[all_cases].to_numpy(np.float64) - p_mean) / p_std).astype(np.float32)
    ).to(device)
    g_target = torch.from_numpy(
        ((gene_raw.loc[all_cases].to_numpy(np.float64) - g_mean) / g_std).astype(np.float32)
    ).to(device)

    model, gene_enc, opt = build_models(
        args, in_dim, pathway_raw.shape[1], gene_raw.shape[1], device
    )
    train_loop(args, model, gene_enc, opt, cache, all_cases, p_target, g_target, device, args.seed, {"stage": "full_fit"})
    emb, _ = embed_cases(model, cache, all_cases, device)
    return {"cases": all_cases, "embeddings": emb}


def run_fold(
    args,
    fold: int,
    fold_df: pd.DataFrame,
    cache: CaseFeatureCache,
    pathway_raw: pd.DataFrame,
    gene_raw: pd.DataFrame,
    in_dim: int,
    device: torch.device,
) -> dict:
    outer_train_cases = fold_df.loc[fold_df["fold"] != fold, "case_id"].tolist()
    heldout_cases = fold_df.loc[fold_df["fold"] == fold, "case_id"].tolist()
    if bool(getattr(args, "no_early_stopping", False)):
        train_cases, inner_val_cases = list(outer_train_cases), []
    else:
        train_cases, inner_val_cases = split_inner_train_val(
            outer_train_cases,
            float(getattr(args, "inner_val_fraction", 0.15)),
            int(args.seed + 1009 * fold),
        )

    p_mean, p_std = zscore_fit(pathway_raw.loc[train_cases].to_numpy(np.float64))
    g_mean, g_std = zscore_fit(gene_raw.loc[train_cases].to_numpy(np.float64))

    def pathway_target(cids):
        return ((pathway_raw.loc[cids].to_numpy(np.float64) - p_mean) / p_std).astype(np.float32)

    def gene_target(cids):
        return ((gene_raw.loc[cids].to_numpy(np.float64) - g_mean) / g_std).astype(np.float32)

    model, gene_enc, opt = build_models(
        args, in_dim, pathway_raw.shape[1], gene_raw.shape[1], device
    )
    p_target_train = torch.from_numpy(pathway_target(train_cases)).to(device)
    g_target_train = torch.from_numpy(gene_target(train_cases)).to(device)
    p_target_inner_val = torch.from_numpy(pathway_target(inner_val_cases)).to(device) if inner_val_cases else None
    g_target_inner_val = torch.from_numpy(gene_target(inner_val_cases)).to(device) if inner_val_cases else None
    args.early_stopping = not bool(getattr(args, "no_early_stopping", False))
    train_loop(
        args, model, gene_enc, opt, cache, train_cases,
        p_target_train, g_target_train, device, args.seed + fold,
        {
            "stage": "oof",
            "fold": int(fold),
            "n_outer_train": int(len(outer_train_cases)),
            "n_inner_train": int(len(train_cases)),
            "n_inner_val": int(len(inner_val_cases)),
        },
        val_cases=inner_val_cases,
        p_val=p_target_inner_val,
        g_val=g_target_inner_val,
    )

    # Fold-wise inference for strict downstream transfer
    train_embeds, _ = embed_cases(model, cache, outer_train_cases, device)
    val_embeds, val_preds = embed_cases(model, cache, heldout_cases, device)
    val_target = pathway_target(heldout_cases)
    return {
        "train_cases": outer_train_cases,
        "train_embeddings": train_embeds,
        "val_cases": heldout_cases,
        "val_embeddings": val_embeds,
        "val_pred": val_preds,
        "val_target": val_target,
        "n_inner_train": int(len(train_cases)),
        "n_inner_val": int(len(inner_val_cases)),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--encoder", choices=["crc_dsp", "uni2h"], required=True)
    parser.add_argument("--method", choices=["pathway", "align", "both", "hier"], required=True)
    parser.add_argument("--out_dir", default=str(DEFAULT_OUT))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--max_patches", type=int, default=2048)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--embed_dim", type=int, default=256)
    parser.add_argument("--proj_dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.25)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--align_weight", type=float, default=1.0)
    parser.add_argument("--pathway_weight", type=float, default=1.0, help="weight for pathway MSE in pathway/both/hier methods")
    parser.add_argument("--align_queue_size", type=int, default=0, help="memory-bank negatives for InfoNCE; 0 disables the queue")
    parser.add_argument("--pathway_aware_infonce", action="store_true", help="mask highly pathway-similar in-batch cases as false negatives in InfoNCE")
    parser.add_argument("--pathway_false_negative_threshold", type=float, default=0.9, help="cosine threshold on normalized pathway targets for false-negative masking")
    parser.add_argument("--pathway_min_negatives", type=int, default=2, help="minimum in-batch negatives kept per case after pathway-aware masking")
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=20260709)
    parser.add_argument("--progress", action="store_true", help="show tqdm progress bars in interactive tmux runs")
    parser.add_argument("--inner_val_fraction", type=float, default=0.15, help="fraction of each outer-train fold reserved for validation")
    parser.add_argument("--patience", type=int, default=8, help="early stopping patience on inner validation molecular loss")
    parser.add_argument("--min_delta", type=float, default=1e-4, help="minimum validation-loss improvement for early stopping")
    parser.add_argument("--no_early_stopping", action="store_true", help="disable inner validation early stopping")
    parser.add_argument("--no_resample_patches_each_epoch", action="store_true", help="disable epoch-wise random patch bag resampling during training")
    parser.add_argument("--skip_full_fit", action="store_true", help="skip leakage-prone full-fit embedding export; strict fold-wise metrics are still written")
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = f"{args.encoder}_{args.method}"
    out_dir = Path(args.out_dir) / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(STEP2 / "paired_wsi_rna_case_manifest.csv")
    fold_df = pd.read_csv(FOLD_FILE)
    paired_cases = fold_df["case_id"].tolist()
    pathway_raw = load_pathway_targets(paired_cases)
    gene_raw = pd.read_csv(STEP2 / "rna_top_variable_1024_paired_zscore.tsv.gz", sep="\t", index_col=0)
    gene_raw = gene_raw.loc[paired_cases]
    pathway_names = pathway_raw.columns.tolist()
    master = pd.read_csv(strict_eval.STEP1 / "tcga_crc_case_master.csv").set_index("case_id")
    label_cols = list(strict_eval.BINARY_TASKS.values()) + [strict_eval.SURV_TIME, strict_eval.SURV_EVENT]
    meta = fold_df[["case_id", "fold"]].join(master[label_cols], on="case_id").set_index("case_id")

    cache = CaseFeatureCache(manifest, args.encoder, args.max_patches, args.seed, resample_each_epoch=not bool(getattr(args, "no_resample_patches_each_epoch", False)))
    sample_path = [p for p in str(manifest.iloc[0][FEATURE_KEYS[args.encoder]]).split(";") if p][0]
    with h5py.File(sample_path, "r") as f:
        in_dim = int(f["features"].shape[1])

    oof_cases, oof_embed, oof_pred, oof_target = [], [], [], []
    per_fold_pearson = []
    downstream_rows = []
    source = f"{args.encoder}_{args.method}_strict_allpatch"
    for fold in range(int(fold_df["fold"].max()) + 1):
        res = run_fold(args, fold, fold_df, cache, pathway_raw, gene_raw, in_dim, device)
        strict_eval.append_fold_metrics(
            downstream_rows,
            source,
            int(fold),
            res["train_embeddings"],
            res["val_embeddings"],
            res["train_cases"],
            res["val_cases"],
            meta,
        )
        oof_cases += res["val_cases"]
        oof_embed.append(res["val_embeddings"])
        oof_pred.append(res["val_pred"])
        oof_target.append(res["val_target"])
        fold_pear = pearson_by_col(res["val_target"], res["val_pred"])
        per_fold_pearson.append(fold_pear)
        print(
            f"{args.encoder}/{args.method} fold-{fold + 1} done: "
            f"pearson={fmt_float(np.mean(fold_pear))} "
            f"inner={int(res['n_inner_train'])}/{int(res['n_inner_val'])}",
            flush=True,
        )

    oof_embed = np.vstack(oof_embed)
    oof_pred = np.vstack(oof_pred)
    oof_target = np.vstack(oof_target)
    per_fold_pearson = np.vstack(per_fold_pearson)

    np.savez_compressed(
        out_dir / "oof_slide_embeddings.npz",
        case_id=np.asarray(oof_cases),
        embedding=oof_embed.astype(np.float32),
    )

    downstream_detail = pd.DataFrame(downstream_rows)
    downstream_detail.to_csv(out_dir / "strict_downstream_detail.csv", index=False)
    if not downstream_detail.empty:
        downstream_summary = (
            downstream_detail.groupby(["source", "task", "metric"])["value"]
            .agg(["count", "mean", "std"])
            .reset_index()
            .sort_values(["source", "task"])
        )
        downstream_summary.to_csv(out_dir / "strict_downstream_summary.csv", index=False)
        print(downstream_summary.to_string(index=False), flush=True)

    if not args.skip_full_fit:
        # Full-fit is exploratory only; strict metrics above use fold-wise embeddings.
        # downstream transfer comparison (frozen features + light head on clinical
        # labels that never entered pretraining).
        full = run_full_fit(args, fold_df, cache, pathway_raw, gene_raw, in_dim, device)
        np.savez_compressed(
            out_dir / "slide_embeddings_full.npz",
            case_id=np.asarray(full["cases"]),
            embedding=full["embeddings"].astype(np.float32),
        )
        print(f"{args.encoder}/{args.method} full-fit done: cases={len(full['cases'])}", flush=True)
    oof_pearson = pearson_by_col(oof_target, oof_pred)
    metrics = {
        "tag": tag,
        "encoder": args.encoder,
        "method": args.method,
        "n_cases": len(oof_cases),
        "args": vars(args),
        "pathway_names": pathway_names,
        "oof_pearson_by_pathway": dict(zip(pathway_names, oof_pearson.tolist())),
        "oof_mean_pearson": float(np.mean(oof_pearson)),
        "fold_mean_pearson_mean": float(np.mean(per_fold_pearson.mean(axis=1))),
        "fold_mean_pearson_std": float(np.std(per_fold_pearson.mean(axis=1))),
        "per_fold_mean_pearson": per_fold_pearson.mean(axis=1).tolist(),
    }
    (out_dir / "pathway_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(
        f"{args.encoder}/{args.method} OOF summary: "
        f"mean_pearson={fmt_float(metrics['oof_mean_pearson'])} "
        f"fold_mean={fmt_float(metrics['fold_mean_pearson_mean'])}"
        f"+/-{fmt_float(metrics['fold_mean_pearson_std'])}",
        flush=True,
    )
    print(f"[done] {out_dir}")


if __name__ == "__main__":
    main()
