import os
#!/usr/bin/env python3
"""Run the final-protocol flat (no-region) R2P-MIL ablation.

This wrapper reuses the final five-fold molecular pretraining and downstream
fine-tuning code.  The only architectural change is replacing the hierarchical
patch-to-region-to-slide trunk with direct patch-to-slide pooling and
patch-to-pathway routing.
"""
from __future__ import annotations

import json
import builtins
import sys
from pathlib import Path

import torch
import numpy as np
from torch import nn


ROOT = Path(os.environ.get("DATA_ROOT", ".")) / "CRC"
SCRIPT_DIR = ROOT / "projects" / "02_tcga_multimodal_mol_guided" / "scripts"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import finetune_region_molecular_guided_downstream as finetune
import train_molecular_guided_repr as mol
import train_region_molecular_guided as region


class NoRegionPathwayMIL(nn.Module):
    """Flat patch-to-slide MIL with the final molecular guidance objectives."""

    def __init__(
        self,
        in_dim: int,
        hidden_dim: int,
        embed_dim: int,
        attn_dim: int,
        n_pathways: int,
        proj_dim: int,
        dropout: float,
        use_patch_position_encoding: bool,
        position_num_frequencies: int,
        patch_position_gate_init: float,
        patch_position_gate: bool,
        patch_position_norm: bool,
        detach_pathway_head: bool,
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
            region.FourierPositionEncoding(embed_dim, position_num_frequencies)
            if use_patch_position_encoding
            else None
        )
        if patch_position_gate:
            self.patch_pos_gamma = nn.Parameter(torch.tensor(float(patch_position_gate_init)))
        else:
            self.register_buffer("patch_pos_gamma", torch.tensor(1.0), persistent=False)
        self.patch_pos_norm = nn.LayerNorm(embed_dim) if patch_position_norm else nn.Identity()
        self.attn_v = nn.Linear(embed_dim, attn_dim)
        self.attn_u = nn.Linear(embed_dim, attn_dim)
        self.attn_w = nn.Linear(attn_dim, 1)
        self.slide_norm = nn.LayerNorm(embed_dim)
        self.slide_proj = nn.Linear(embed_dim, proj_dim)
        self.pathway_key = nn.Linear(embed_dim, embed_dim)
        self.pathway_proto = nn.Parameter(torch.randn(n_pathways, embed_dim) * 0.02)
        self.pathway_bias = nn.Parameter(torch.zeros(n_pathways))
        self.pathway_temp = float(embed_dim) ** 0.5
        self.detach_pathway_head = bool(detach_pathway_head)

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
        del region_id, num_regions, region_centers, region_slide_id
        h = self.instance(x)
        if self.position_encoder is not None:
            if patch_local_coords is None:
                raise ValueError("patch_local_coords is required when Fourier PE is enabled")
            pos = self.patch_pos_norm(self.position_encoder(patch_local_coords)).to(h.dtype)
            h = h + self.patch_pos_gamma.to(h.dtype) * pos

        logits = self.attn_w(torch.tanh(self.attn_v(h)) * torch.sigmoid(self.attn_u(h))).squeeze(-1)
        patch_attn = torch.softmax(logits, dim=0)
        bag = self.slide_norm(torch.sum(patch_attn[:, None] * h, dim=0))

        pathway_source = h.detach() if self.detach_pathway_head else h
        sim = (self.pathway_key(pathway_source) @ self.pathway_proto.t()) / self.pathway_temp
        patch_pathway_attn = torch.softmax(sim, dim=0)
        pathway_patch = patch_pathway_attn.t() @ pathway_source
        pathway = (pathway_patch * self.pathway_proto).sum(dim=-1) + self.pathway_bias

        out = {"embedding": bag, "pathway": pathway, "proj": self.slide_proj(bag)}
        if want_heatmap:
            out["patch_pathway"] = patch_pathway_attn
        return out


def build_no_region(args, in_dim, n_pathways, n_genes, device):
    model = NoRegionPathwayMIL(
        in_dim=in_dim,
        hidden_dim=args.hidden_dim,
        embed_dim=args.embed_dim,
        attn_dim=args.attn_dim,
        n_pathways=n_pathways,
        proj_dim=args.proj_dim,
        dropout=args.dropout,
        use_patch_position_encoding=not args.no_patch_position_encoding,
        position_num_frequencies=args.position_num_frequencies,
        patch_position_gate_init=args.patch_position_gate_init,
        patch_position_gate=not args.no_patch_position_gate,
        patch_position_norm=not args.no_patch_position_norm,
        detach_pathway_head=args.detach_pathway_head,
    ).to(device)
    gene_encoder = mol.GeneEncoder(n_genes, args.hidden_dim, args.proj_dim, args.dropout).to(device)
    params = list(model.parameters()) + list(gene_encoder.parameters())
    optimizer = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.weight_decay)
    return model, gene_encoder, optimizer


def slide_global_coords_by_slide(coords: np.ndarray, slide_id: np.ndarray) -> np.ndarray:
    """Normalize coordinates over a whole slide without defining grid cells."""
    out = np.zeros((coords.shape[0], 2), dtype=np.float32)
    for sid in np.unique(slide_id):
        mask = slide_id == sid
        values = coords[mask].astype(np.float32, copy=False)
        lower = values.min(axis=0)
        scale = max(float((values.max(axis=0) - lower).max()), 1.0)
        out[mask] = (values - lower) / scale
    return out


def prepare_case_flat(cache, case_id, grid_size, device, resample=None):
    del grid_size
    x_np, coords_np, slide_np, pathway_np = cache.get(case_id, resample=resample)
    local_np = slide_global_coords_by_slide(coords_np, slide_np)
    # The flat trunk ignores these placeholders. They keep the shared forward
    # signature intact without computing or passing a spatial grid assignment.
    region_id = torch.zeros(len(x_np), dtype=torch.long, device=device)
    centers = torch.zeros((1, 2), dtype=torch.float32, device=device)
    region_slide = torch.zeros(1, dtype=torch.long, device=device)
    x = torch.from_numpy(x_np).to(device)
    local = torch.from_numpy(local_np).to(device)
    pathway = torch.from_numpy(pathway_np).to(device) if pathway_np is not None else None
    return x, region_id, 1, centers, region_slide, local, coords_np, pathway


def activate_no_region() -> None:
    region.build = build_no_region
    region.prepare_case_region = prepare_case_flat
    finetune.rg.build = build_no_region
    finetune.rg.prepare_case_region = prepare_case_flat


_original_finetune_task_fold = finetune.finetune_task_fold


def finetune_task_fold_with_label(*args, **kwargs):
    result = _original_finetune_task_fold(*args, **kwargs)
    result["source"] = "crc_dsp_no_region_both_pw01_pe_nogate_f4_full"
    return result


def main() -> None:
    only_fold = None
    if "--only_fold" in sys.argv:
        index = sys.argv.index("--only_fold")
        only_fold = int(sys.argv[index + 1])
        del sys.argv[index:index + 2]
        if only_fold not in range(5):
            raise SystemExit("--only_fold must be in [0, 4]")

    activate_no_region()
    finetune.finetune_task_fold = finetune_task_fold_with_label
    if only_fold is not None:
        original_sorted = builtins.sorted

        def selected_fold_sorted(values, *args, **kwargs):
            materialized = list(values)
            try:
                fold_values = {int(value) for value in materialized}
            except (TypeError, ValueError):
                fold_values = set()
            if len(materialized) == 5 and fold_values == set(range(5)):
                return [only_fold]
            return original_sorted(materialized, *args, **kwargs)

        finetune.sorted = selected_fold_sorted
    finetune.main()

    # The reused runner records all numerical hyperparameters. Add the single
    # intended architecture difference explicitly for provenance.
    out_arg = next((sys.argv[i + 1] for i, value in enumerate(sys.argv[:-1]) if value == "--out_dir"), None)
    encoder_arg = next((sys.argv[i + 1] for i, value in enumerate(sys.argv[:-1]) if value == "--encoder"), "crc_dsp")
    if out_arg:
        config_path = Path(out_arg) / encoder_arg / "finetune_config.json"
        if config_path.exists():
            config = json.loads(config_path.read_text())
            config.update(
                {
                    "model_name": "No-region R2P-MIL",
                    "architecture": "flat patch-to-slide pooling",
                    "removed_component": "patch-to-region-to-slide hierarchy",
                    "pathway_routing_unit": "patch",
                    "position_coordinate_system": "slide-global normalized coordinates",
                    "region_assignment_computed": False,
                }
            )
            config_path.write_text(json.dumps(config, indent=2))


if __name__ == "__main__":
    main()
