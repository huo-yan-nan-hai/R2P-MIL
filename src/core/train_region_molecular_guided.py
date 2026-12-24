#!/usr/bin/env python3
"""Innovation #3: region-level spatial x molecular alignment (MSHA x HierPathway).

This is the "region" line we discussed: instead of pooling a flat bag of patches,
we group patches into physical spatial regions (a grid on patch coordinates, in
the spirit of MSHA-MIL / HABMIL), encode each region as a token, and align those
REGION tokens to Hallmark pathway prototypes. Every pathway therefore attends to
the WSI regions that drive it, which (a) gives a region->pathway alignment signal
and (b) yields a per-pathway attention map that can be painted back onto the slide
as a pathway heatmap.

Hierarchy:
    patch --(gated attn within region)--> region token
    region token --(gated attn)--------> slide embedding  (downstream + global InfoNCE)
    region token <--(prototype attn)---> pathway score     (region<->pathway alignment)

Losses:
    pathway MSE (region-based prediction)  + align_weight * slide<->RNA InfoNCE.

Leakage-safe by construction: target z-score is fit on TRAINING cases per fold,
and downstream clinical labels never enter this pretraining. Full-fit embeddings
(one coherent space over all paired cases) are written for the downstream transfer
eval, mirroring train_molecular_guided_repr.py.

Reads coords from the feature H5 (keys: features, coords). Honors TCGA_CRC_STEP2_DIR
so it can run on the hallmark/HVG cleaned step2 data.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import torch
from torch import nn

CRC_ROOT = Path(os.environ.get("DATA_ROOT", ".")) / "CRC"
for _p in (Path(__file__).resolve().parent, Path(__file__).resolve().parents[2], CRC_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from src.wsi.habmil import FourierPositionEncoding, RelativePositionAttention

try:
    from tqdm.auto import tqdm
except Exception:
    tqdm = None

import train_molecular_guided_repr as mol
import eval_downstream_transfer_strict_kfold as strict_eval

STEP1 = CRC_ROOT / "data" / "tcga_crc_multimodal_step1_20260707"
STEP2 = Path(os.environ.get("TCGA_CRC_STEP2_DIR", CRC_ROOT / "data" / "tcga_crc_multimodal_step2_20260708"))
FOLD_FILE = STEP2 / "paired_5fold.csv"
DEFAULT_OUT = CRC_ROOT / "results" / "tcga_region_mol_guided_20260715"
FEATURE_KEYS = mol.FEATURE_KEYS


def load_pathway_targets(case_ids: list[str]) -> pd.DataFrame:
    """Delegate strict Hallmark loading to the shared molecular-guided module."""
    return mol.load_pathway_targets(case_ids)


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


def state_to_cpu(module: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in module.state_dict().items()}


def restore_state(module: nn.Module, state: dict[str, torch.Tensor], device: torch.device) -> None:
    module.load_state_dict({k: v.to(device) for k, v in state.items()})


class RegionFeatureCache:
    """Per-case patch features AND coordinates, with optional epoch-wise resample."""

    def __init__(
        self,
        manifest: pd.DataFrame,
        encoder: str,
        max_patches: int,
        seed: int,
        resample_each_epoch: bool = False,
        hest_pathway_dir: str | None = None,
        hest_prior_mode: str = "concat",
    ) -> None:
        self.key = FEATURE_KEYS[encoder]
        self.max_patches = max_patches
        self.seed = seed
        self.resample_each_epoch = bool(resample_each_epoch and max_patches > 0)
        self.epoch = 0
        self.paths = {r["case_id"]: [p for p in str(r[self.key]).split(";") if p] for _, r in manifest.iterrows()}
        # HEST-predicted pathway prior (row-aligned with CRC-DSP feature H5).
        #   concat      : early-fuse into patch features (in_dim += 20)
        #   soft_target : keep visual features intact; return pathway as patch targets
        self.hest_pathway_dir = Path(hest_pathway_dir) if hest_pathway_dir else None
        self.hest_prior_mode = str(hest_prior_mode)
        if self.hest_pathway_dir is not None and self.hest_prior_mode not in {"concat", "soft_target"}:
            raise ValueError(f"hest_prior_mode must be concat|soft_target, got {self.hest_prior_mode}")
        self.hest_pathway_dim = 0
        if self.hest_pathway_dir is not None:
            any_path = next((p for ps in self.paths.values() for p in ps), None)
            if any_path is not None:
                with h5py.File(self.hest_pathway_dir / Path(any_path).name, "r") as f:
                    self.hest_pathway_dim = int(f["pathway_pred"].shape[1])
        self._cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]] = {}
        self._region_cache: dict[tuple[str, float], tuple[np.ndarray, int, np.ndarray, np.ndarray]] = {}

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _case_seed(self, case_id: str, epoch: int | None) -> int:
        digest = hashlib.md5(case_id.encode("utf-8")).hexdigest()
        seed = self.seed + int(digest[:8], 16)
        if epoch is not None:
            seed += int(epoch) * 1000003
        return seed

    def get(self, case_id: str, resample: bool | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        if resample is None:
            resample = self.resample_each_epoch
        use_cache = not bool(resample)
        if use_cache and case_id in self._cache:
            return self._cache[case_id]

        shapes = []
        dims = []
        for path in self.paths[case_id]:
            with h5py.File(path, "r") as f:
                n, d = f["features"].shape
                shapes.append(int(n))
                dims.append(int(d))

        total = int(sum(shapes))
        if 0 < self.max_patches < total:
            epoch = self.epoch if resample else None
            rng = np.random.default_rng(self._case_seed(case_id, epoch))
            selected = np.sort(rng.choice(total, size=self.max_patches, replace=False))
        else:
            selected = np.arange(total, dtype=np.int64)

        feats, coords, slide_ids, pw_feats = [], [], [], []
        offset = 0
        need_pw = self.hest_pathway_dir is not None
        for slide_index, (path, n) in enumerate(zip(self.paths[case_id], shapes)):
            local = selected[(selected >= offset) & (selected < offset + n)] - offset
            offset += n
            if len(local) == 0:
                continue
            local = np.asarray(local, dtype=np.int64)
            with h5py.File(path, "r") as f:
                feats.append(f["features"][local])
                coords.append(f["coords"][local])
                slide_ids.append(np.full(len(local), slide_index, dtype=np.int64))
            if need_pw:
                with h5py.File(self.hest_pathway_dir / Path(path).name, "r") as pf:
                    pw_feats.append(np.asarray(pf["pathway_pred"][local], dtype=np.float32))
        dim = int(dims[0]) if dims else 0
        x = np.concatenate(feats, axis=0) if feats else np.zeros((0, dim), dtype=np.float32)
        pw = None
        if need_pw:
            pw = np.concatenate(pw_feats, axis=0) if pw_feats else np.zeros((0, self.hest_pathway_dim), dtype=np.float32)
            if self.hest_prior_mode == "concat":
                x = np.concatenate([x.astype(np.float32, copy=False), pw], axis=1)
                pw = None  # consumed as features
        c = np.concatenate(coords, axis=0) if coords else np.zeros((0, 2), dtype=np.float64)
        s = np.concatenate(slide_ids, axis=0) if slide_ids else np.zeros((0,), dtype=np.int64)
        x = x.astype(np.float32, copy=False)
        c = c.astype(np.float64, copy=False)
        s = s.astype(np.int64, copy=False)
        if use_cache:
            self._cache[case_id] = (x, c, s, pw)
        return x, c, s, pw

    def get_regions(
        self,
        case_id: str,
        grid_size: float,
        resample: bool | None = None,
        coords: np.ndarray | None = None,
        slide_id: np.ndarray | None = None,
    ) -> tuple[np.ndarray, int, np.ndarray, np.ndarray]:
        if resample is None:
            resample = self.resample_each_epoch
        key = (case_id, float(grid_size))
        if not resample and key in self._region_cache:
            return self._region_cache[key]
        if coords is None or slide_id is None:
            _, coords, slide_id, _ = self.get(case_id, resample=resample)
        region = assign_grid_regions_by_slide(coords, slide_id, grid_size)
        if not resample:
            self._region_cache[key] = region
        return region


def assign_grid_regions_by_slide(
    coords: np.ndarray,
    slide_id: np.ndarray,
    grid_size: float,
) -> tuple[np.ndarray, int, np.ndarray, np.ndarray]:
    """Map patches to grid regions independently for each slide in a case."""
    if coords.shape[0] == 0:
        return (
            np.zeros((0,), dtype=np.int64),
            0,
            np.zeros((0, 2), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
        )
    region_id = np.empty(coords.shape[0], dtype=np.int64)
    centers = []
    region_slide = []
    offset = 0
    for sid in np.unique(slide_id):
        mask = slide_id == sid
        local_coords = coords[mask]
        origin = local_coords.min(axis=0)
        cells = np.floor((local_coords - origin) / grid_size).astype(np.int64)
        width = int(cells[:, 0].max()) + 1
        cell_id = cells[:, 1] * width + cells[:, 0]
        unique_cells, local_region = np.unique(cell_id, return_inverse=True)
        region_id[mask] = local_region + offset
        for rid in range(len(unique_cells)):
            centers.append(local_coords[local_region == rid].mean(axis=0))
            region_slide.append(int(sid))
        offset += len(unique_cells)

    region_centers = np.asarray(centers, dtype=np.float32)
    region_slide_id = np.asarray(region_slide, dtype=np.int64)
    for sid in np.unique(region_slide_id):
        mask = region_slide_id == sid
        c = region_centers[mask]
        lower = c.min(axis=0)
        scale = max(float((c.max(axis=0) - lower).max()), 1.0)
        region_centers[mask] = (c - lower) / scale
    return region_id.astype(np.int64), int(offset), region_centers, region_slide_id


def local_grid_coords_by_slide(
    coords: np.ndarray,
    slide_id: np.ndarray,
    grid_size: float,
) -> np.ndarray:
    """Patch coordinates normalized inside each physical grid cell."""
    if coords.shape[0] == 0:
        return np.zeros((0, 2), dtype=np.float32)
    out = np.zeros((coords.shape[0], 2), dtype=np.float32)
    for sid in np.unique(slide_id):
        mask = slide_id == sid
        local_coords = coords[mask]
        origin = local_coords.min(axis=0)
        shifted = local_coords - origin
        cells = np.floor(shifted / grid_size)
        cell_origin = origin + cells * grid_size
        out[mask] = ((local_coords - cell_origin) / grid_size).astype(np.float32)
    return out


def estimate_coord_step(cache: RegionFeatureCache, cases: list[str], n_cases: int = 8) -> dict:
    diffs = []
    for cid in cases[:n_cases]:
        for path in cache.paths[cid][:1]:
            with h5py.File(path, "r") as f:
                coords = np.asarray(f["coords"][: min(len(f["coords"]), 20000)], dtype=np.float64)
            if coords.shape[0] < 2:
                continue
            for axis in (0, 1):
                vals = np.unique(coords[:, axis])
                vals.sort()
                d = np.diff(vals)
                d = d[d > 0]
                if len(d):
                    diffs.extend(d.tolist())
    if not diffs:
        return {"n_diffs": 0, "median_step": None, "common_steps": []}
    rounded = np.asarray(diffs)
    vals, counts = np.unique(np.round(rounded, 3), return_counts=True)
    order = np.argsort(counts)[::-1][:5]
    return {
        "n_diffs": int(len(diffs)),
        "median_step": float(np.median(rounded)),
        "common_steps": [
            {"step": float(vals[i]), "count": int(counts[i])}
            for i in order
        ],
    }


def segment_softmax(logits: torch.Tensor, region_id: torch.Tensor, num_regions: int) -> torch.Tensor:
    """Softmax of patch logits within each spatial region."""
    max_per_region = torch.full(
        (num_regions,),
        torch.finfo(logits.dtype).min,
        device=logits.device,
        dtype=logits.dtype,
    )
    if hasattr(max_per_region, "scatter_reduce_"):
        max_per_region.scatter_reduce_(0, region_id, logits, reduce="amax", include_self=True)
    else:
        for rid in range(num_regions):
            mask = region_id == rid
            if bool(mask.any()):
                max_per_region[rid] = logits[mask].max()
    shifted = logits - max_per_region[region_id]
    e = shifted.exp()
    denom = torch.zeros(num_regions, device=logits.device, dtype=e.dtype).index_add(0, region_id, e)
    return e / denom[region_id].clamp_min(torch.finfo(e.dtype).tiny)


def segment_sum(values: torch.Tensor, region_id: torch.Tensor, num_regions: int) -> torch.Tensor:
    out = torch.zeros(num_regions, values.shape[1], device=values.device, dtype=values.dtype)
    return out.index_add(0, region_id, values)


class RegionHierPathwayMIL(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        embed_dim: int,
        attn_dim: int,
        n_pathways: int,
        proj_dim: int,
        dropout: float,
        use_region_relpos: bool = True,
        region_attention_heads: int = 4,
        detach_pathway_head: bool = False,
        use_patch_position_encoding: bool = True,
        position_num_frequencies: int = 8,
        patch_position_gate_init: float = 0.0,
        patch_position_gate: bool = True,
        patch_position_norm: bool = True,
        use_patch_soft_target: bool = False,
    ) -> None:
        super().__init__()
        self.instance = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
            nn.ReLU(inplace=True),
        )
        self.position_encoder = (
            FourierPositionEncoding(embed_dim, position_num_frequencies)
            if use_patch_position_encoding
            else None
        )
        if patch_position_gate:
            self.patch_pos_gamma = nn.Parameter(torch.tensor(float(patch_position_gate_init)))
        else:
            self.register_buffer("patch_pos_gamma", torch.tensor(1.0), persistent=False)
        self.patch_pos_norm = nn.LayerNorm(embed_dim) if patch_position_norm else nn.Identity()
        # patch -> region gated attention
        self.p_v = nn.Linear(embed_dim, attn_dim)
        self.p_u = nn.Linear(embed_dim, attn_dim)
        self.p_w = nn.Linear(attn_dim, 1)
        self.region_norm = nn.LayerNorm(embed_dim)
        # region -> slide gated attention
        self.r_v = nn.Linear(embed_dim, attn_dim)
        self.r_u = nn.Linear(embed_dim, attn_dim)
        self.r_w = nn.Linear(attn_dim, 1)
        self.slide_norm = nn.LayerNorm(embed_dim)
        self.slide_proj = nn.Linear(embed_dim, proj_dim)
        self.region_attention = (
            RelativePositionAttention(embed_dim, region_attention_heads, dropout)
            if use_region_relpos
            else None
        )
        # region <-> pathway prototypes (bulk pathway readout; unused as loss under soft_target)
        self.pathway_key = nn.Linear(embed_dim, embed_dim)
        self.pathway_proto = nn.Parameter(torch.randn(n_pathways, embed_dim) * 0.02)
        self.pathway_bias = nn.Parameter(torch.zeros(n_pathways))
        self.pathway_temp = float(embed_dim) ** 0.5
        self.detach_pathway_head = bool(detach_pathway_head)
        # HEST soft target: patch embedding -> pathway score (no bulk pathway MSE)
        self.patch_pathway_head = nn.Linear(embed_dim, n_pathways) if use_patch_soft_target else None

    def _apply_region_attention(
        self,
        region: torch.Tensor,
        region_centers: torch.Tensor | None,
        region_slide_id: torch.Tensor | None,
    ) -> torch.Tensor:
        if self.region_attention is None or region_centers is None or region_slide_id is None:
            return region
        out = region.clone()
        for sid in torch.unique(region_slide_id):
            mask = region_slide_id == sid
            if int(mask.sum().item()) <= 1:
                continue
            z = region[mask].unsqueeze(0)
            centers = region_centers[mask].to(region.device, dtype=region.dtype).unsqueeze(0)
            valid = torch.ones(1, z.shape[1], dtype=torch.bool, device=region.device)
            out[mask] = self.region_attention(z, centers, valid).squeeze(0)
        return out

    def forward(
        self,
        x: torch.Tensor,
        region_id: torch.Tensor,
        num_regions: int,
        region_centers: torch.Tensor | None = None,
        region_slide_id: torch.Tensor | None = None,
        patch_local_coords: torch.Tensor | None = None,
        want_heatmap: bool = False,
    ) -> dict:
        h = self.instance(x)  # (N, E)
        if self.position_encoder is not None:
            if patch_local_coords is None:
                raise ValueError("patch_local_coords is required when Fourier patch position encoding is enabled")
            pos = self.patch_pos_norm(self.position_encoder(patch_local_coords)).to(h.dtype)
            h = h + self.patch_pos_gamma.to(h.dtype) * pos
        patch_pathway_pred = self.patch_pathway_head(h) if self.patch_pathway_head is not None else None
        # patch -> region
        p_logit = self.p_w(torch.tanh(self.p_v(h)) * torch.sigmoid(self.p_u(h))).squeeze(-1)  # (N,)
        p_attn = segment_softmax(p_logit, region_id, num_regions)  # (N,)
        region = segment_sum(p_attn[:, None] * h, region_id, num_regions)  # (M, E)
        region = self.region_norm(region)
        region = self._apply_region_attention(region, region_centers, region_slide_id)
        # region -> slide
        r_logit = self.r_w(torch.tanh(self.r_v(region)) * torch.sigmoid(self.r_u(region))).squeeze(-1)  # (M,)
        r_attn = torch.softmax(r_logit, dim=0)  # (M,)
        bag = self.slide_norm(torch.sum(r_attn[:, None] * region, dim=0))  # (E,)
        # region <-> pathway
        # In detach mode, pathway is only a readout head: gradients update
        # pathway_key/prototypes but do not reshape the visual trunk.
        pathway_source = region.detach() if self.detach_pathway_head else region
        sim = (self.pathway_key(pathway_source) @ self.pathway_proto.t()) / self.pathway_temp  # (M, P)
        region_pathway_attn = torch.softmax(sim, dim=0)  # (M, P): attention over regions per pathway
        pathway_region = region_pathway_attn.t() @ pathway_source  # (P, E)
        pathway = (pathway_region * self.pathway_proto).sum(dim=-1) + self.pathway_bias  # (P,)

        out = {"embedding": bag, "pathway": pathway, "proj": self.slide_proj(bag)}
        if patch_pathway_pred is not None:
            out["patch_pathway_pred"] = patch_pathway_pred
        if want_heatmap:
            # patch-level per-pathway weight = within-region patch attn * region's pathway attn
            patch_pathway = p_attn[:, None] * region_pathway_attn[region_id]  # (N, P)
            out["patch_pathway"] = patch_pathway
            out["region_id"] = region_id
        return out


def orthogonality_penalty(proto: torch.Tensor) -> torch.Tensor:
    """Soft de-correlation of pathway prototypes (off-diagonal cosine energy).

    Kept soft on purpose: Hallmark pathways are biologically correlated, so we only
    discourage excessive redundancy rather than forcing strict orthogonality."""
    p = nn.functional.normalize(proto, dim=1)
    gram = p @ p.t()
    off = gram - torch.diag(torch.diagonal(gram))
    return (off ** 2).mean()


def prepare_case_region(cache: RegionFeatureCache, case_id: str, grid_size: float, device: torch.device, resample: bool | None = None):
    x_np, c_np, slide_np, pw_np = cache.get(case_id, resample=resample)
    region_id_np, num_regions, centers_np, region_slide_np = cache.get_regions(
        case_id, grid_size, resample=resample, coords=c_np, slide_id=slide_np
    )
    local_np = local_grid_coords_by_slide(c_np, slide_np, grid_size)
    x = torch.from_numpy(x_np).to(device)
    region_id = torch.from_numpy(region_id_np).to(device)
    centers = torch.from_numpy(centers_np).to(device)
    region_slide = torch.from_numpy(region_slide_np).to(device)
    local = torch.from_numpy(local_np).to(device)
    hest_pw = torch.from_numpy(pw_np).to(device) if pw_np is not None else None
    return x, region_id, num_regions, centers, region_slide, local, c_np, hest_pw


def compute_batch_loss(args, model, gene_enc, cache, batch_cases, p_target_batch, g_target_batch, device, resample):
    """Shared train/eval forward+loss for one case batch."""
    mse = nn.MSELoss()
    preds, projs = [], []
    soft_losses = []
    for cid in batch_cases:
        x, region_id, num_regions, centers, region_slide, local, _, hest_pw = prepare_case_region(
            cache, cid, args.grid_size, device, resample=resample
        )
        o = model(x, region_id, num_regions, centers, region_slide, local)
        preds.append(o["pathway"])
        projs.append(o["proj"])
        if args.method == "region_hest_soft":
            if hest_pw is None or "patch_pathway_pred" not in o:
                raise RuntimeError("region_hest_soft requires hest_prior_mode=soft_target and patch_pathway_head")
            soft_losses.append(mse(o["patch_pathway_pred"], hest_pw))
    pred = torch.stack(preds, dim=0)
    pathway_loss = mse(pred, p_target_batch)
    align_loss = torch.tensor(0.0, device=device)
    ortho = torch.tensor(0.0, device=device)
    if args.method == "region_align":
        slide_proj = torch.stack(projs, dim=0)
        gene_proj = gene_enc(g_target_batch)
        align_loss = mol.info_nce(slide_proj, gene_proj, args.temperature)
        pathway_loss = torch.tensor(0.0, device=device)
        loss = align_loss
    elif args.method == "region_hest_soft":
        pathway_loss = torch.stack(soft_losses).mean()
        slide_proj = torch.stack(projs, dim=0)
        gene_proj = gene_enc(g_target_batch)
        align_loss = mol.info_nce(slide_proj, gene_proj, args.temperature)
        loss = args.pathway_weight * pathway_loss + args.align_weight * align_loss
    else:
        loss = args.pathway_weight * pathway_loss
        if args.method == "region_both":
            slide_proj = torch.stack(projs, dim=0)
            gene_proj = gene_enc(g_target_batch)
            align_loss = mol.info_nce(slide_proj, gene_proj, args.temperature)
            loss = loss + args.align_weight * align_loss
        ortho = orthogonality_penalty(model.pathway_proto)
        if args.ortho_weight > 0:
            loss = loss + args.ortho_weight * ortho
    return loss, pathway_loss, align_loss, ortho


@torch.no_grad()
def evaluate_region_loss(args, model, gene_enc, cache, cases, p_target, g_target, device):
    model.eval(); gene_enc.eval()
    total = total_p = total_a = total_o = 0.0
    seen = 0
    for start in range(0, len(cases), args.batch_size):
        batch_cases = cases[start:start + args.batch_size]
        idx = slice(start, start + len(batch_cases))
        loss, pathway_loss, align_loss, ortho = compute_batch_loss(
            args, model, gene_enc, cache, batch_cases, p_target[idx], g_target[idx], device, resample=False
        )
        bs = len(batch_cases); seen += bs
        total += float(loss.item()) * bs
        total_p += float(pathway_loss.item()) * bs
        total_a += float(align_loss.item()) * bs
        total_o += float(ortho.item()) * bs
    denom = max(1, seen)
    return {
        "val_loss": total / denom,
        "val_pathway_loss": total_p / denom,
        "val_align_loss": total_a / denom,
        "val_ortho": total_o / denom,
        "val_cases": int(seen),
    }


def train_one(args, model, gene_enc, opt, cache, train_cases, p_target, g_target, device, seed,
              val_cases=None, p_val=None, g_val=None, label: str = ""):
    idx = np.arange(len(train_cases))
    rng = np.random.default_rng(seed)
    use_early = (
        val_cases is not None
        and p_val is not None
        and g_val is not None
        and len(val_cases) > 0
        and not bool(getattr(args, "no_early_stopping", False))
        and int(getattr(args, "patience", 0)) > 0
    )
    best_loss = float("inf")
    best_epoch = 0
    bad_epochs = 0
    best_model_state = None
    best_gene_state = None
    patience = int(getattr(args, "patience", 0))
    min_delta = float(getattr(args, "min_delta", 0.0))
    label = label or args.method
    for epoch in range(1, args.epochs + 1):
        model.train(); gene_enc.train()
        cache.set_epoch(epoch)
        rng.shuffle(idx)
        tot = tot_p = tot_a = tot_o = 0.0
        seen = 0
        batch_starts = range(0, len(idx), args.batch_size)
        if bool(getattr(args, "progress", False)) and tqdm is not None:
            batch_iter = tqdm(
                batch_starts,
                desc=f"{label} ep {epoch}/{args.epochs}",
                dynamic_ncols=True,
                leave=True,
                miniters=max(1, len(batch_starts) // 20),
                mininterval=5,
            )
        else:
            batch_iter = batch_starts
        for start in batch_iter:
            batch = idx[start:start + args.batch_size]
            batch_cases = [train_cases[bi] for bi in batch]
            loss, pathway_loss, align_loss, ortho = compute_batch_loss(
                args, model, gene_enc, cache, batch_cases, p_target[batch], g_target[batch], device, resample=None
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            bs = len(batch); seen += bs
            tot += float(loss.item()) * bs
            tot_p += float(pathway_loss.item()) * bs
            tot_a += float(align_loss.item()) * bs
            tot_o += float(ortho.item()) * bs
        denom = max(1, seen)
        rec = {
            "loss": tot / denom,
            "pathway_loss": tot_p / denom,
            "align_loss": tot_a / denom,
            "ortho": tot_o / denom,
            "n_cases": seen,
        }
        if use_early:
            val_rec = evaluate_region_loss(args, model, gene_enc, cache, val_cases, p_val, g_val, device)
            rec.update(val_rec)
            current = float(val_rec["val_loss"])
            if current < best_loss - min_delta:
                best_loss = current
                best_epoch = epoch
                bad_epochs = 0
                best_model_state = state_to_cpu(model)
                best_gene_state = state_to_cpu(gene_enc)
                is_best = True
            else:
                bad_epochs += 1
                is_best = False
            marker = "*" if is_best else ""
            print(
                f"{label} ep {epoch}/{args.epochs} loss={mol.fmt_float(rec['loss'])} "
                f"path={mol.fmt_float(rec['pathway_loss'])} align={mol.fmt_float(rec['align_loss'])} "
                f"ortho={mol.fmt_float(rec['ortho'])} val={mol.fmt_float(current)} "
                f"best={mol.fmt_float(best_loss)}@ep{best_epoch}{marker} bad={bad_epochs}/{patience}",
                flush=True,
            )
            if bad_epochs >= patience:
                print(
                    f"{label} early-stop ep {epoch}: best={mol.fmt_float(best_loss)}@ep{best_epoch}, patience={patience}",
                    flush=True,
                )
                break
        else:
            print(
                f"{label} ep {epoch}/{args.epochs} loss={mol.fmt_float(rec['loss'])} "
                f"path={mol.fmt_float(rec['pathway_loss'])} align={mol.fmt_float(rec['align_loss'])} "
                f"ortho={mol.fmt_float(rec['ortho'])}",
                flush=True,
            )
    if use_early and best_model_state is not None:
        restore_state(model, best_model_state, device)
        restore_state(gene_enc, best_gene_state, device)
    return {
        "early_stopping": bool(use_early),
        "best_epoch": int(best_epoch or args.epochs),
        "best_val_loss": None if best_loss == float("inf") else float(best_loss),
        "stopped_epoch": int(epoch),
    }


@torch.no_grad()
def embed(model, cache, cases, grid_size, device):
    model.eval()
    embs, preds = [], []
    for cid in cases:
        x, region_id, num_regions, centers, region_slide, local, _, _ = prepare_case_region(cache, cid, grid_size, device, resample=False)
        o = model(x, region_id, num_regions, centers, region_slide, local)
        embs.append(o["embedding"].cpu().numpy())
        preds.append(o["pathway"].cpu().numpy())
    return np.vstack(embs), np.vstack(preds)


@torch.no_grad()
def export_heatmaps(model, cache, cases, grid_size, device, pathway_names, out_dir: Path, n_cases: int):
    model.eval()
    hm_dir = out_dir / "heatmaps"
    hm_dir.mkdir(parents=True, exist_ok=True)
    for cid in cases[:n_cases]:
        x, region_id, num_regions, centers, region_slide, local, coords, _ = prepare_case_region(cache, cid, grid_size, device, resample=False)
        o = model(x, region_id, num_regions, centers, region_slide, local, want_heatmap=True)
        np.savez_compressed(
            hm_dir / f"{cid}.npz",
            case_id=cid,
            coords=coords.astype(np.int32),
            patch_pathway=o["patch_pathway"].cpu().numpy().astype(np.float32),
            region_id=o["region_id"].cpu().numpy().astype(np.int32),
            pathway_names=np.asarray(pathway_names),
        )
    print(json.dumps({"stage": "heatmap", "n_cases": min(n_cases, len(cases)), "dir": str(hm_dir)}), flush=True)


def build(args, in_dim, n_pathways, n_genes, device):
    model = RegionHierPathwayMIL(
        in_dim,
        args.hidden_dim,
        args.embed_dim,
        args.attn_dim,
        n_pathways,
        args.proj_dim,
        args.dropout,
        use_region_relpos=not args.no_region_relpos,
        region_attention_heads=args.region_attention_heads,
        detach_pathway_head=args.detach_pathway_head,
        use_patch_position_encoding=not args.no_patch_position_encoding,
        position_num_frequencies=args.position_num_frequencies,
        patch_position_gate_init=args.patch_position_gate_init,
        patch_position_gate=not args.no_patch_position_gate,
        patch_position_norm=not args.no_patch_position_norm,
        use_patch_soft_target=(args.method == "region_hest_soft"),
    ).to(device)
    gene_enc = mol.GeneEncoder(n_genes, args.hidden_dim, args.proj_dim, args.dropout).to(device)
    need_gene = args.method in {"region_both", "region_align", "region_hest_soft"}
    params = list(model.parameters()) + (list(gene_enc.parameters()) if need_gene else [])
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    return model, gene_enc, opt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--encoder", choices=["crc_dsp", "uni2h"], required=True)
    ap.add_argument(
        "--method",
        choices=["region_pathway", "region_both", "region_align", "region_hest_soft"],
        default="region_both",
        help="region_hest_soft: patch-level MSE to HEST-predicted pathway + slide↔RNA InfoNCE (no bulk pathway MSE, no feature concat)",
    )
    ap.add_argument("--out_dir", default=str(DEFAULT_OUT))
    ap.add_argument("--grid_size", type=float, default=3584.0, help="spatial region size in coord pixels (~8x8 patches at stride 448)")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--max_patches", type=int, default=4096)
    ap.add_argument("--hidden_dim", type=int, default=512)
    ap.add_argument("--embed_dim", type=int, default=512)
    ap.add_argument("--attn_dim", type=int, default=384)
    ap.add_argument("--proj_dim", type=int, default=128)
    ap.add_argument("--dropout", type=float, default=0.25)
    ap.add_argument("--region_attention_heads", type=int, default=4)
    ap.add_argument("--position_num_frequencies", type=int, default=4)
    ap.add_argument("--patch_position_gate_init", type=float, default=0.0)
    ap.add_argument("--no_patch_position_gate", action="store_true")
    ap.add_argument("--no_patch_position_norm", action="store_true")
    ap.add_argument("--no_patch_position_encoding", action="store_true")
    ap.add_argument("--no_region_relpos", action="store_true", help="disable slide-local relative-position attention between region tokens")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--align_weight", type=float, default=1.0)
    ap.add_argument("--pathway_weight", type=float, default=1.0, help="weight for region-to-pathway MSE; lower values prevent pathway loss from dominating representation learning")
    ap.add_argument("--detach_pathway_head", action="store_true", help="stop gradients from pathway readout into visual region/slide trunk; keeps pathway heatmaps as readout while trunk is shaped by InfoNCE")
    ap.add_argument("--ortho_weight", type=float, default=0.0, help="soft prototype de-correlation weight (innovation #2)")
    ap.add_argument("--temperature", type=float, default=0.1)
    ap.add_argument("--n_heatmap_cases", type=int, default=4)
    ap.add_argument("--progress", action="store_true")
    ap.add_argument("--inner_val_fraction", type=float, default=0.15)
    ap.add_argument("--patience", type=int, default=8)
    ap.add_argument("--min_delta", type=float, default=1e-4)
    ap.add_argument("--no_early_stopping", action="store_true")
    ap.add_argument("--no_resample_patches_each_epoch", action="store_true")
    ap.add_argument("--skip_full_fit", action="store_true", help="skip non-strict full-fit embedding/heatmap export after fold-wise evaluation")
    ap.add_argument("--hest_pathway_dir", default=None,
                    help="optional dir of HEST-predicted per-patch pathway H5 (row-aligned with CRC-DSP features)")
    ap.add_argument(
        "--hest_prior_mode",
        choices=["concat", "soft_target"],
        default="concat",
        help="concat: early-fuse 20-d into patch features; soft_target: use as patch-level regression target "
             "(requires --method region_hest_soft)",
    )
    ap.add_argument("--tag_suffix", default="", help="extra suffix appended to the output tag (e.g. hestprior)")
    ap.add_argument("--seed", type=int, default=20260715)
    args = ap.parse_args()

    if args.method == "region_hest_soft":
        if not args.hest_pathway_dir:
            raise SystemExit("region_hest_soft requires --hest_pathway_dir")
        args.hest_prior_mode = "soft_target"
    elif args.hest_pathway_dir and args.hest_prior_mode == "soft_target" and args.method != "region_hest_soft":
        raise SystemExit("hest_prior_mode=soft_target only supported with --method region_hest_soft")

    mol.set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tag = f"{args.encoder}_{args.method}"
    if args.hest_pathway_dir and args.hest_prior_mode == "concat":
        tag += "_hestprior"
    if args.hest_pathway_dir and args.hest_prior_mode == "soft_target":
        tag += "_hestsoft"
    if args.tag_suffix:
        tag += f"_{args.tag_suffix}"
    out_dir = Path(args.out_dir) / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(STEP2 / "paired_wsi_rna_case_manifest.csv")
    fold_df = pd.read_csv(FOLD_FILE)
    paired_cases = fold_df["case_id"].tolist()
    pathway_raw = load_pathway_targets(paired_cases)
    gene_raw = pd.read_csv(STEP2 / "rna_top_variable_1024_paired_zscore.tsv.gz", sep="\t", index_col=0).loc[paired_cases]
    pathway_names = pathway_raw.columns.tolist()
    master = pd.read_csv(STEP1 / "tcga_crc_case_master.csv").set_index("case_id")
    label_cols = list(strict_eval.BINARY_TASKS.values()) + [strict_eval.SURV_TIME, strict_eval.SURV_EVENT]
    meta = fold_df[["case_id", "fold"]].join(master[label_cols], on="case_id").set_index("case_id")

    cache = RegionFeatureCache(manifest, args.encoder, args.max_patches, args.seed,
                               resample_each_epoch=not args.no_resample_patches_each_epoch,
                               hest_pathway_dir=args.hest_pathway_dir,
                               hest_prior_mode=args.hest_prior_mode if args.hest_pathway_dir else "concat")
    coord_audit = estimate_coord_step(cache, paired_cases)
    median_step = coord_audit.get("median_step")
    if median_step:
        coord_audit["grid_size_in_steps"] = float(args.grid_size) / float(median_step)
    coord_audit["grid_size"] = float(args.grid_size)
    coord_audit["encoder"] = args.encoder
    print(json.dumps({"stage": "coord_audit", **coord_audit}), flush=True)
    sample_path = [p for p in str(manifest.iloc[0][FEATURE_KEYS[args.encoder]]).split(";") if p][0]
    with h5py.File(sample_path, "r") as f:
        in_dim = int(f["features"].shape[1])
    if args.hest_pathway_dir and args.hest_prior_mode == "concat":
        in_dim += cache.hest_pathway_dim
    if cache.hest_pathway_dim > 0:
        print(json.dumps({"stage": "hest_prior", "hest_pathway_dir": str(cache.hest_pathway_dir),
                          "hest_prior_mode": cache.hest_prior_mode,
                          "hest_pathway_dim": cache.hest_pathway_dim, "fused_in_dim": in_dim}), flush=True)

    # 5-fold OOF pathway pearson (honest region->pathway regression, mean +/- std)
    per_fold = []
    fold_infos = []
    downstream_rows = []
    prior_tag = ""
    if args.hest_pathway_dir:
        prior_tag = "_hestprior" if args.hest_prior_mode == "concat" else "_hestsoft"
    source = f"{args.encoder}_{args.method}{prior_tag}_strict_allpatch"
    ckpt_dir = out_dir / "fold_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    for fold in range(int(fold_df["fold"].max()) + 1):
        outer_tr = fold_df.loc[fold_df["fold"] != fold, "case_id"].tolist()
        heldout = fold_df.loc[fold_df["fold"] == fold, "case_id"].tolist()
        if args.no_early_stopping:
            tr, inner_val = list(outer_tr), []
        else:
            tr, inner_val = split_inner_train_val(outer_tr, args.inner_val_fraction, args.seed + 1009 * fold)
        p_mean, p_std = mol.zscore_fit(pathway_raw.loc[tr].to_numpy(np.float64))
        g_mean, g_std = mol.zscore_fit(gene_raw.loc[tr].to_numpy(np.float64))
        p_tr = torch.from_numpy(((pathway_raw.loc[tr].to_numpy(np.float64) - p_mean) / p_std).astype(np.float32)).to(device)
        g_tr = torch.from_numpy(((gene_raw.loc[tr].to_numpy(np.float64) - g_mean) / g_std).astype(np.float32)).to(device)
        p_val = torch.from_numpy(((pathway_raw.loc[inner_val].to_numpy(np.float64) - p_mean) / p_std).astype(np.float32)).to(device) if inner_val else None
        g_val = torch.from_numpy(((gene_raw.loc[inner_val].to_numpy(np.float64) - g_mean) / g_std).astype(np.float32)).to(device) if inner_val else None
        model, gene_enc, opt = build(args, in_dim, pathway_raw.shape[1], gene_raw.shape[1], device)
        label = f"{args.encoder}/{args.method} fold-{fold + 1}"
        train_info = train_one(
            args, model, gene_enc, opt, cache, tr, p_tr, g_tr, device, args.seed + fold,
            val_cases=inner_val, p_val=p_val, g_val=g_val, label=label,
        )
        ckpt_path = ckpt_dir / f"fold{fold}_{args.encoder}_{args.method}.pt"
        torch.save(
            {
                "model": state_to_cpu(model),
                "gene_encoder": state_to_cpu(gene_enc),
                "args": vars(args),
                "fold": int(fold),
                "encoder": args.encoder,
                "method": args.method,
                "in_dim": int(in_dim),
                "n_pathways": int(pathway_raw.shape[1]),
                "n_genes": int(gene_raw.shape[1]),
                "pathway_names": pathway_names,
                "outer_train_cases": list(outer_tr),
                "inner_train_cases": list(tr),
                "inner_val_cases": list(inner_val),
                "heldout_cases": list(heldout),
                "pathway_zscore_mean": p_mean.astype(np.float32),
                "pathway_zscore_std": p_std.astype(np.float32),
                "gene_zscore_mean": g_mean.astype(np.float32),
                "gene_zscore_std": g_std.astype(np.float32),
                "train_info": train_info,
            },
            ckpt_path,
        )
        print(f"{label} checkpoint saved: {ckpt_path}", flush=True)
        train_emb, _ = embed(model, cache, outer_tr, args.grid_size, device)
        va_emb, va_pred = embed(model, cache, heldout, args.grid_size, device)
        strict_eval.append_fold_metrics(
            downstream_rows,
            source,
            int(fold),
            train_emb,
            va_emb,
            outer_tr,
            heldout,
            meta,
        )
        if args.method in {"region_align", "region_hest_soft"}:
            per_fold.append(None)
        else:
            va_target = ((pathway_raw.loc[heldout].to_numpy(np.float64) - p_mean) / p_std)
            fp = mol.pearson_by_col(va_target, va_pred)
            per_fold.append(float(np.mean(fp)))
        fold_infos.append({
            "fold": int(fold),
            "fold_mean_pearson": per_fold[-1],
            "n_outer_train": int(len(outer_tr)),
            "n_inner_train": int(len(tr)),
            "n_inner_val": int(len(inner_val)),
            "n_heldout": int(len(heldout)),
            "train_info": train_info,
        })
        print(
            f"{args.encoder}/{args.method} fold-{fold + 1} done: "
            f"pearson={mol.fmt_float(per_fold[-1])} inner={len(tr)}/{len(inner_val)}",
            flush=True,
        )

    downstream_detail = pd.DataFrame(downstream_rows)
    downstream_detail.to_csv(out_dir / "strict_downstream_detail.csv", index=False)
    downstream_summary = (
        downstream_detail.groupby(["source", "task", "metric"])["value"]
        .agg(["count", "mean", "std"])
        .reset_index()
        .sort_values(["source", "task"])
    )
    downstream_summary.to_csv(out_dir / "strict_downstream_summary.csv", index=False)
    print(downstream_summary.to_string(index=False), flush=True)

    if not args.skip_full_fit:
        # Full-fit is useful only for exploratory visualization. It is not used
        # for strict downstream metrics because held-out molecular targets would
        # participate in representation training.
        p_mean, p_std = mol.zscore_fit(pathway_raw.to_numpy(np.float64))
        g_mean, g_std = mol.zscore_fit(gene_raw.to_numpy(np.float64))
        p_all = torch.from_numpy(((pathway_raw.to_numpy(np.float64) - p_mean) / p_std).astype(np.float32)).to(device)
        g_all = torch.from_numpy(((gene_raw.to_numpy(np.float64) - g_mean) / g_std).astype(np.float32)).to(device)
        model, gene_enc, opt = build(args, in_dim, pathway_raw.shape[1], gene_raw.shape[1], device)
        train_one(args, model, gene_enc, opt, cache, paired_cases, p_all, g_all, device, args.seed,
                  label=f"{args.encoder}/{args.method} full-fit")
        full_emb, _ = embed(model, cache, paired_cases, args.grid_size, device)
        np.savez_compressed(out_dir / "slide_embeddings_full.npz",
                            case_id=np.asarray(paired_cases), embedding=full_emb.astype(np.float32))
        export_heatmaps(model, cache, paired_cases, args.grid_size, device, pathway_names, out_dir, args.n_heatmap_cases)

    metrics = {
        "tag": tag, "encoder": args.encoder, "method": args.method,
        "hest_pathway_dir": args.hest_pathway_dir,
        "hest_prior_mode": args.hest_prior_mode if args.hest_pathway_dir else None,
        "hest_pathway_dim": int(cache.hest_pathway_dim),
        "fused_in_dim": int(in_dim),
        "step2_dir": str(STEP2), "grid_size": args.grid_size,
        "effective_resample_each_epoch": bool(cache.resample_each_epoch),
        "region_relpos": bool(not args.no_region_relpos),
        "n_cases": len(paired_cases), "n_pathways": pathway_raw.shape[1],
        "pathway_names": pathway_names,
        "fold_mean_pearson_mean": (float(np.mean([x for x in per_fold if x is not None])) if any(x is not None for x in per_fold) else None),
        "fold_mean_pearson_std": (float(np.std([x for x in per_fold if x is not None])) if any(x is not None for x in per_fold) else None),
        "per_fold_mean_pearson": per_fold,
        "fold_infos": fold_infos,
        "args": vars(args),
    }
    (out_dir / "region_pathway_metrics.json").write_text(json.dumps(metrics, indent=2))
    print(json.dumps({k: v for k, v in metrics.items() if k != "args"}, indent=2))
    print(f"[done] {out_dir}")


if __name__ == "__main__":
    main()
