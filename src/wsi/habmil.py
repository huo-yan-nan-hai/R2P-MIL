"""
H-ABMIL: Hierarchical Attention-Based MIL.
=========================================

参考 MIL-Lab (mahmoodlab/MIL-Lab) 的 ABMIL 风格，扩展为两级层级注意力：
  patch (N, D)  →  chunk-level gated-attention pool (M=N/K, D)
                →  slide-level gated-attention pool (1, D)
                →  classifier (num_classes)

为什么用两级层级而不是单级 ABMIL：
  - 一张 WSI 在 20× 256px 切片下常有 5k–30k patches，单级 softmax 注意力会被海量背景/重复
    tissue 稀释；先在 chunk 内归一化能让稀有 tumor 区在 chunk 级凸显出来。
  - 同时显存大幅降低（chunk 内并行小 softmax 而非 N×N 注意力）。

空间分块（spatial_chunk）：
  - 默认的顺序分块（按 patch 存储顺序每 K 个一块）不含空间结构，等价于 DTFD 的随机
    pseudo-bag，层级注意力学不到局部组织微环境。
  - 开启 spatial_chunk 后，分块前先用 patch 坐标沿 Z-order（Morton）曲线重排，使"连续
    K 个 patch"对应一个空间邻域；downstream 形状与逻辑完全不变。

API 与 MIL-Lab ABMIL 对齐：forward 返回 (results_dict, log_dict)，含 logits / loss / attention。
"""

from __future__ import annotations
from typing import Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def _create_mlp(in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.25,
                num_layers: int = 1) -> nn.Module:
    if num_layers <= 1:
        return nn.Sequential(nn.Linear(in_dim, out_dim), nn.GELU(), nn.Dropout(dropout))
    layers: list[nn.Module] = [nn.Linear(in_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout)]
    for _ in range(num_layers - 2):
        layers += [nn.Linear(hidden_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout)]
    layers += [nn.Linear(hidden_dim, out_dim), nn.GELU(), nn.Dropout(dropout)]
    return nn.Sequential(*layers)


class GatedAttention(nn.Module):
    """ABMIL 的 gated attention（Ilse et al. 2018），返回 attention logits（未 softmax）。"""

    def __init__(self, in_dim: int, attn_dim: int = 384, dropout: float = 0.25, n_heads: int = 1):
        super().__init__()
        self.U = nn.Sequential(nn.Linear(in_dim, attn_dim), nn.GELU(), nn.Dropout(dropout))
        self.V = nn.Sequential(nn.Linear(in_dim, attn_dim), nn.Sigmoid(), nn.Dropout(dropout))
        self.w = nn.Linear(attn_dim, n_heads)
        self.n_heads = n_heads

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, M, D) → logits (B, n_heads, M)。"""
        a = self.U(x) * self.V(x)  # (B, M, attn_dim)
        a = self.w(a)              # (B, M, n_heads)
        return a.transpose(-2, -1)  # (B, n_heads, M)


class DTFDPool(nn.Module):
    """DTFD-style feature pooling with the same feature-only base-MIL API.

    The outer hierarchical wrapper can therefore use DTFD at both patch-to-region
    and region-to-slide levels without changing the spatial partition protocol.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        num_classes: int,
        attn_dim: int,
        dropout: float,
        num_pseudo_bags: int = 8,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.num_pseudo_bags = int(num_pseudo_bags)
        self.embed = nn.Sequential(
            nn.Linear(in_dim, out_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.tier1_attn = GatedAttention(out_dim, attn_dim, dropout)
        self.tier1_cls = nn.Linear(out_dim, self.num_classes)
        self.tier2_attn = GatedAttention(
            out_dim + self.num_classes, attn_dim, dropout
        )
        self.tier2_cls = nn.Linear(out_dim + self.num_classes, self.num_classes)
        self.out_proj = nn.Sequential(
            nn.Linear(out_dim + 2 * self.num_classes, out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def _split_indices(
        self, n: int, device: torch.device
    ) -> list[torch.Tensor]:
        m = max(1, min(self.num_pseudo_bags, n))
        order = (
            torch.randperm(n, device=device)
            if self.training
            else torch.arange(n, device=device)
        )
        return [idx for idx in torch.tensor_split(order, m) if idx.numel() > 0]

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return pooled features, instance attention and tier-2 logits."""
        if x.dim() == 2:
            x = x.unsqueeze(0)
        B, N, _ = x.shape
        if mask is None:
            mask = torch.ones(B, N, dtype=torch.bool, device=x.device)
        else:
            mask = mask.bool()

        # Padding can create empty chunks/regions for one sample in a batch.
        # Feed a zero dummy instance through the pool; the caller masks that
        # chunk or region at the next aggregation level.
        empty = ~mask.any(dim=1)
        if empty.any():
            mask = mask.clone()
            mask[empty, 0] = True

        # Vectorize pseudo-bag formation across the batch. The original
        # per-region Python loop made the spatial wrapper impractically slow.
        order = torch.randperm(N, device=x.device) if self.training else torch.arange(N, device=x.device)
        h = self.embed(x[:, order])
        ordered_mask = mask[:, order]
        m = max(1, min(self.num_pseudo_bags, N))
        q = (N + m - 1) // m
        total = m * q
        if total > N:
            h = F.pad(h, (0, 0, 0, total - N))
            ordered_mask = F.pad(ordered_mask, (0, total - N), value=False)

        grouped_h = h.view(B, m, q, -1)
        grouped_mask = ordered_mask.view(B, m, q)
        tier1_score = self.tier1_attn(grouped_h.view(B * m, q, -1)).squeeze(1)
        tier1_score = tier1_score.masked_fill(
            ~grouped_mask.view(B * m, q), torch.finfo(tier1_score.dtype).min
        )
        local_a = tier1_score.softmax(dim=-1).view(B, m, q)
        local_a = local_a * grouped_mask
        reps = (local_a.unsqueeze(-1) * grouped_h).sum(dim=2)
        tier1_logits = self.tier1_cls(reps)
        pseudo = torch.cat((reps, tier1_logits), dim=-1)
        pseudo_mask = grouped_mask.any(dim=-1)

        tier2_score = self.tier2_attn(pseudo).squeeze(1)
        tier2_score = tier2_score.masked_fill(
            ~pseudo_mask, torch.finfo(tier2_score.dtype).min
        )
        tier2_a = tier2_score.softmax(dim=-1) * pseudo_mask
        bag = (tier2_a.unsqueeze(-1) * pseudo).sum(dim=1)
        tier2_logits = self.tier2_cls(bag)
        feature = self.out_proj(torch.cat((bag, tier2_logits), dim=-1))

        attention_sorted = (tier2_a.unsqueeze(-1) * local_a).view(B, total)[:, :N]
        full_attention = torch.zeros(
            B, N, device=x.device, dtype=attention_sorted.dtype
        )
        full_attention.scatter_(1, order.unsqueeze(0).expand(B, -1), attention_sorted)
        return feature, full_attention, tier2_logits


class FourierPositionEncoding(nn.Module):
    """Encode normalized 2D coordinates with multiple spatial frequencies."""

    def __init__(self, out_dim: int, num_frequencies: int = 8):
        super().__init__()
        if num_frequencies <= 0:
            raise ValueError("num_frequencies must be positive")
        frequencies = 2.0 ** torch.arange(num_frequencies, dtype=torch.float32)
        self.register_buffer("frequencies", frequencies, persistent=False)
        self.proj = nn.Sequential(
            nn.Linear(4 * num_frequencies, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, coords: torch.Tensor) -> torch.Tensor:
        angles = coords.float().unsqueeze(-1) * self.frequencies * torch.pi
        encoded = torch.cat((angles.sin(), angles.cos()), dim=-1).flatten(-2)
        return self.proj(encoded)


class RelativePositionAttention(nn.Module):
    """Region self-attention with a learned 2D relative-position bias."""

    def __init__(self, dim: int, num_heads: int = 4, dropout: float = 0.25):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3)
        self.relative_bias = nn.Sequential(
            nn.Linear(3, 32),
            nn.GELU(),
            nn.Linear(32, num_heads),
        )
        self.attn_dropout = nn.Dropout(dropout)
        self.out = nn.Sequential(nn.Linear(dim, dim), nn.Dropout(dropout))
        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 2, dim),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        centers: torch.Tensor,
        valid: torch.Tensor,
    ) -> torch.Tensor:
        B, M, D = x.shape
        z = self.norm1(x)
        qkv = self.qkv(z).reshape(B, M, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        delta = centers[:, :, None, :] - centers[:, None, :, :]
        distance = delta.square().sum(dim=-1, keepdim=True).sqrt()
        rel = torch.cat((delta, distance), dim=-1)
        bias = self.relative_bias(rel).permute(0, 3, 1, 2)
        logits = (q @ k.transpose(-2, -1)) * self.scale + bias
        logits = logits.masked_fill(
            ~valid[:, None, None, :], torch.finfo(logits.dtype).min
        )
        attention = self.attn_dropout(logits.softmax(dim=-1))
        update = (attention @ v).transpose(1, 2).reshape(B, M, D)
        x = x + self.out(update)
        x = x + self.ffn(self.norm2(x))
        return x * valid.unsqueeze(-1)


class HABMIL(nn.Module):
    """两级 Hierarchical ABMIL。

    Args:
        in_dim: patch 特征维度（UNI2-h = 1536, ViT-B/14 = 768）
        embed_dim: 内部嵌入维度
        attn_dim: 注意力中间维度
        chunk_size: 一级 chunk 大小（patches/chunk）。N % chunk_size != 0 时，最后一块自动 padding+mask。
        dropout: dropout
        num_classes: 输出类别数
        num_fc_layers: patch embed MLP 层数
        spatial_chunk: 兼容旧配置；True 且未指定 spatial_mode 时使用 Morton 分块
        spatial_mode: none / morton / grid
        grid_size: grid 模式下每个二维区域的边长，单位与 coords 相同
    """

    def __init__(
        self,
        in_dim: int = 1536,
        embed_dim: int = 512,
        attn_dim: int = 384,
        chunk_size: int = 256,
        dropout: float = 0.25,
        num_classes: int = 3,
        num_fc_layers: int = 1,
        spatial_chunk: bool = False,
        spatial_mode: str = "none",
        grid_size: int = 3584,
        grid_sizes: Sequence[int] = (1792, 3584, 7168),
        position_num_frequencies: int = 8,
        region_attention_heads: int = 4,
        topk_chunks: int = 0,
        hsr_mil: bool = False,
        hsr_fusion: str = "add",
        scale_fusion: str = "attention",
        use_position_encoding: bool = True,
        base_mil: str = "abmil",
        dtfd_num_pseudo_bags: int = 8,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.embed_dim = embed_dim
        self.chunk_size = chunk_size
        self.num_classes = num_classes
        self.base_mil = str(base_mil).lower()
        if self.base_mil not in {"abmil", "dtfd"}:
            raise ValueError(f"unsupported base_mil={base_mil!r}")
        self.dtfd_num_pseudo_bags = int(dtfd_num_pseudo_bags)
        self.spatial_mode = spatial_mode.lower()
        if self.spatial_mode == "none" and spatial_chunk:
            self.spatial_mode = "morton"
        if self.spatial_mode not in {
            "none",
            "morton",
            "grid",
            "grid_fourier_relpos",
            "grid_multiscale_overlap",
            "grid_multiscale_staggered",
        }:
            raise ValueError(f"unsupported spatial_mode={spatial_mode!r}")
        self.spatial_chunk = self.spatial_mode != "none"
        self.grid_size = int(grid_size)
        if self.grid_size <= 0:
            raise ValueError("grid_size must be positive")
        self.topk_chunks = int(topk_chunks)  # 0 = disabled (global soft attn)
        self.hsr_mil = hsr_mil
        self.hsr_fusion = str(hsr_fusion).lower()
        if self.hsr_fusion not in {"add", "concat"}:
            raise ValueError(f"unsupported hsr_fusion={hsr_fusion!r}")
        self.scale_fusion = str(scale_fusion).lower()
        if self.scale_fusion not in {"attention", "mean", "concat"}:
            raise ValueError(f"unsupported scale_fusion={scale_fusion!r}")
        self.use_position_encoding = bool(use_position_encoding)
        self.grid_sizes = tuple(int(size) for size in grid_sizes)
        if not self.grid_sizes or any(size <= 0 for size in self.grid_sizes):
            raise ValueError("grid_sizes must contain positive integers")

        self.patch_embed = _create_mlp(in_dim, embed_dim, embed_dim, dropout, num_fc_layers)
        if self.base_mil == "dtfd":
            if hsr_mil:
                raise ValueError("hsr_mil is not supported with base_mil='dtfd'")
            if self.topk_chunks > 0:
                raise ValueError("topk_chunks is not supported with base_mil='dtfd'")
            self.dtfd_patch = DTFDPool(
                embed_dim, embed_dim, num_classes, attn_dim, dropout,
                self.dtfd_num_pseudo_bags,
            )
            self.dtfd_slide = DTFDPool(
                embed_dim, embed_dim, num_classes, attn_dim, dropout,
                self.dtfd_num_pseudo_bags,
            )
            self.attn_chunk = None
            self.attn_slide = None
        else:
            self.dtfd_patch = None
            self.dtfd_slide = None
            self.attn_chunk = GatedAttention(embed_dim, attn_dim, dropout, n_heads=1)
        if self.use_position_encoding and self.spatial_mode in {
            "grid_fourier_relpos",
            "grid_multiscale_overlap",
            "grid_multiscale_staggered",
        }:
            self.position_encoder = FourierPositionEncoding(
                embed_dim, position_num_frequencies
            )
            self.region_attention = RelativePositionAttention(
                embed_dim, region_attention_heads, dropout
            )
        else:
            self.position_encoder = None
            self.region_attention = None
        if self.spatial_mode == "grid_multiscale_overlap":
            self.offset_embeddings = nn.Parameter(torch.zeros(4, embed_dim))
            self.scale_embeddings = nn.Parameter(
                torch.zeros(len(self.grid_sizes), embed_dim)
            )
            self.attn_overlap = GatedAttention(embed_dim, attn_dim, dropout)
            self.attn_scale = GatedAttention(embed_dim, attn_dim, dropout)
            self.concat_scale_proj = nn.Sequential(
                nn.Linear(embed_dim * len(self.grid_sizes), embed_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.norm_overlap = nn.LayerNorm(embed_dim)
            self.norm_scale = nn.LayerNorm(embed_dim)
        elif self.spatial_mode == "grid_multiscale_staggered":
            self.register_parameter("offset_embeddings", None)
            self.scale_embeddings = nn.Parameter(
                torch.zeros(len(self.grid_sizes), embed_dim)
            )
            self.attn_overlap = None
            self.attn_scale = GatedAttention(embed_dim, attn_dim, dropout)
            self.concat_scale_proj = nn.Sequential(
                nn.Linear(embed_dim * len(self.grid_sizes), embed_dim),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.norm_overlap = None
            self.norm_scale = nn.LayerNorm(embed_dim)
        else:
            self.register_parameter("offset_embeddings", None)
            self.register_parameter("scale_embeddings", None)
            self.attn_overlap = None
            self.attn_scale = None
            self.concat_scale_proj = None
            self.norm_overlap = None
            self.norm_scale = None
        if self.base_mil == "abmil":
            self.attn_slide = GatedAttention(embed_dim, attn_dim, dropout, n_heads=1)
        
        if self.hsr_mil:
            res_in_dim = embed_dim * 2 if self.hsr_fusion == "concat" else embed_dim
            self.patch_res_proj = nn.Sequential(
                nn.Linear(res_in_dim, embed_dim), nn.GELU(), nn.Dropout(dropout)
            )
            self.slide_res_proj = nn.Sequential(
                nn.Linear(res_in_dim, embed_dim), nn.GELU(), nn.Dropout(dropout)
            )
            self.patch_res_alpha = nn.Parameter(torch.zeros(1))
            self.slide_res_alpha = nn.Parameter(torch.zeros(1))
            
        self.classifier = nn.Linear(embed_dim, num_classes)
        self.norm_chunk = nn.LayerNorm(embed_dim)
        self.initialize_weights()

    def initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    @staticmethod
    def _morton_order(coords: torch.Tensor, mask: torch.Tensor, bits: int = 16) -> torch.Tensor:
        """按 Z-order(Morton) 曲线给每个 sample 内的有效 patch 排序。

        coords: (B, N, 2) 整数像素坐标；mask: (B, N) bool（True=有效）。
        返回 order: (B, N) 的排序索引，有效 patch 按空间局部性排前，padding 排最后。
        """
        B, N, _ = coords.shape
        device = coords.device
        x = coords[..., 0].float()
        y = coords[..., 1].float()
        big = torch.finfo(torch.float32).max
        # 每个 sample 内按有效点归一化到 [0, 2^bits-1]
        x_for_min = torch.where(mask, x, torch.full_like(x, big))
        y_for_min = torch.where(mask, y, torch.full_like(y, big))
        x_for_max = torch.where(mask, x, torch.full_like(x, -big))
        y_for_max = torch.where(mask, y, torch.full_like(y, -big))
        x_min = x_for_min.min(dim=1, keepdim=True).values
        y_min = y_for_min.min(dim=1, keepdim=True).values
        x_max = x_for_max.max(dim=1, keepdim=True).values
        y_max = y_for_max.max(dim=1, keepdim=True).values
        scale = float((1 << bits) - 1)
        xr = (((x - x_min) / (x_max - x_min).clamp(min=1.0)) * scale).clamp(0, scale).to(torch.int64)
        yr = (((y - y_min) / (y_max - y_min).clamp(min=1.0)) * scale).clamp(0, scale).to(torch.int64)
        code = torch.zeros(B, N, dtype=torch.int64, device=device)
        for i in range(bits):
            code |= ((xr >> i) & 1) << (2 * i)
            code |= ((yr >> i) & 1) << (2 * i + 1)
        # 无效点排到最后
        sentinel = torch.full_like(code, 1 << (2 * bits + 1))
        code = torch.where(mask, code, sentinel)
        return torch.argsort(code, dim=1)

    def _chunk(self, h: torch.Tensor, mask: Optional[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """h: (B, N, D), mask: (B, N) bool/int → (B, M, K, D), (B, M, K)。"""
        B, N, D = h.shape
        K = self.chunk_size
        pad = (K - N % K) % K
        if pad > 0:
            h = F.pad(h, (0, 0, 0, pad))
            if mask is None:
                mask = h.new_ones(B, N + pad, dtype=torch.bool)
                mask[:, N:] = False
            else:
                mask = F.pad(mask, (0, pad), value=False)
        if mask is None:
            mask = h.new_ones(B, N, dtype=torch.bool)
        M = (N + pad) // K
        h = h.view(B, M, K, D)
        mask = mask.view(B, M, K)
        return h, mask

    def _grid_regions(
        self,
        h: torch.Tensor,
        coords: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """按固定二维物理网格形成可变长 region，并 padding 成 batch tensor。

        返回 region features (B,M,K,D)、有效 mask (B,M,K) 和原 patch 索引
        (B,M,K)，其中索引 -1 表示 padding。
        """
        B, _, D = h.shape
        samples: list[list[torch.Tensor]] = []
        max_regions = 0
        max_patches = 0
        for b in range(B):
            valid_idx = torch.nonzero(mask[b], as_tuple=False).squeeze(1)
            if valid_idx.numel() == 0:
                raise ValueError("a WSI contains no valid patches")
            valid_coords = coords[b, valid_idx]
            origin = valid_coords.min(dim=0).values
            cells = torch.div(
                valid_coords - origin,
                self.grid_size,
                rounding_mode="floor",
            )
            width = int(cells[:, 0].max().item()) + 1
            cell_id = cells[:, 1] * width + cells[:, 0]
            order = torch.argsort(cell_id, stable=True)
            sorted_idx = valid_idx[order]
            sorted_cell = cell_id[order]
            _, counts = torch.unique_consecutive(sorted_cell, return_counts=True)
            regions = list(torch.split(sorted_idx, counts.tolist()))
            samples.append(regions)
            max_regions = max(max_regions, len(regions))
            max_patches = max(max_patches, max(r.numel() for r in regions))

        h_regions = h.new_zeros(B, max_regions, max_patches, D)
        region_mask = torch.zeros(
            B, max_regions, max_patches, dtype=torch.bool, device=h.device
        )
        patch_indices = torch.full(
            (B, max_regions, max_patches), -1, dtype=torch.long, device=h.device
        )
        region_coords = coords.new_zeros(B, max_regions, max_patches, 2)
        region_centers = coords.new_zeros(B, max_regions, 2)
        for b, regions in enumerate(samples):
            for m, idx in enumerate(regions):
                k = idx.numel()
                h_regions[b, m, :k] = h[b, idx]
                region_mask[b, m, :k] = True
                patch_indices[b, m, :k] = idx
                region_coords[b, m, :k] = coords[b, idx]
                region_centers[b, m] = coords[b, idx].float().mean(dim=0)

        # Normalize centers per slide so relative offsets are scale-stable.
        region_valid = region_mask.any(dim=-1)
        normalized_centers = region_centers.float()
        for b in range(B):
            c = normalized_centers[b, region_valid[b]]
            c_min = c.min(dim=0).values
            # One shared scale preserves the physical aspect ratio and distance.
            scale = (c.max(dim=0).values - c_min).max().clamp_min(1.0)
            normalized_centers[b, region_valid[b]] = (c - c_min) / scale
        return (
            h_regions,
            region_mask,
            patch_indices,
            region_coords,
            normalized_centers,
        )

    def _shifted_grid_regions(
        self,
        h: torch.Tensor,
        coords: torch.Tensor,
        mask: torch.Tensor,
        grid_size: int,
        offset: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build one shifted, non-overlapping partition of a physical grid.

        Repeating this with four half-grid offsets creates overlapping spatial
        views without duplicating patches inside any individual partition.
        """
        B, _, D = h.shape
        samples: list[list[tuple[torch.Tensor, torch.Tensor]]] = []
        max_regions = 0
        max_patches = 0
        shift = coords.new_tensor(offset)
        for b in range(B):
            valid_idx = torch.nonzero(mask[b], as_tuple=False).squeeze(1)
            if valid_idx.numel() == 0:
                raise ValueError("a WSI contains no valid patches")
            valid_coords = coords[b, valid_idx]
            origin = valid_coords.min(dim=0).values
            shifted = valid_coords - origin + shift
            cells = torch.div(shifted, grid_size, rounding_mode="floor")
            width = int(cells[:, 0].max().item()) + 1
            cell_id = cells[:, 1] * width + cells[:, 0]
            order = torch.argsort(cell_id, stable=True)
            sorted_idx = valid_idx[order]
            sorted_cells = cells[order]
            sorted_cell_id = cell_id[order]
            _, counts = torch.unique_consecutive(
                sorted_cell_id, return_counts=True
            )
            idx_groups = torch.split(sorted_idx, counts.tolist())
            cell_groups = torch.split(sorted_cells, counts.tolist())
            regions = [(idx, cell[0]) for idx, cell in zip(idx_groups, cell_groups)]
            samples.append(regions)
            max_regions = max(max_regions, len(regions))
            max_patches = max(max_patches, max(idx.numel() for idx, _ in regions))

        h_regions = h.new_zeros(B, max_regions, max_patches, D)
        region_mask = torch.zeros(
            B, max_regions, max_patches, dtype=torch.bool, device=h.device
        )
        patch_indices = torch.full(
            (B, max_regions, max_patches), -1, dtype=torch.long, device=h.device
        )
        local_coords = h.new_zeros(B, max_regions, max_patches, 2)
        region_centers = h.new_zeros(B, max_regions, 2)
        for b, regions in enumerate(samples):
            valid_coords = coords[b, mask[b]]
            origin = valid_coords.min(dim=0).values
            for m, (idx, cell) in enumerate(regions):
                k = idx.numel()
                cell_origin = origin - shift + cell * grid_size
                h_regions[b, m, :k] = h[b, idx]
                region_mask[b, m, :k] = True
                patch_indices[b, m, :k] = idx
                local_coords[b, m, :k] = (
                    coords[b, idx].float() - cell_origin.float()
                ) / float(grid_size)
                region_centers[b, m] = coords[b, idx].float().mean(dim=0)

        region_valid = region_mask.any(dim=-1)
        for b in range(B):
            centers = region_centers[b, region_valid[b]]
            lower = centers.min(dim=0).values
            scale = (centers.max(dim=0).values - lower).max().clamp_min(1.0)
            region_centers[b, region_valid[b]] = (centers - lower) / scale
        return (
            h_regions,
            region_mask,
            patch_indices,
            local_coords,
            region_centers,
        )

    def _pool_spatial_regions(
        self,
        h_regions: torch.Tensor,
        region_mask: torch.Tensor,
        patch_indices: torch.Tensor,
        local_coords: torch.Tensor,
        region_centers: torch.Tensor,
        num_patches: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool patches to regions and regions to one partition representation."""
        B, M, K, D = h_regions.shape
        if self.position_encoder is not None:
            position = self.position_encoder(local_coords)
            h_regions = (
                h_regions
                + position.to(h_regions.dtype) * region_mask.unsqueeze(-1)
            )
        if self.base_mil == "dtfd":
            assert self.dtfd_patch is not None
            region_features, patch_attention, _ = self.dtfd_patch(
                h_regions.view(B * M, K, D),
                region_mask.view(B * M, K),
            )
            region_features = region_features.view(B, M, D)
            patch_attention = patch_attention.view(B, M, K).unsqueeze(2)
        else:
            assert self.attn_chunk is not None
            patch_logits = self.attn_chunk(h_regions.view(B * M, K, D))
            patch_logits = patch_logits.view(B, M, 1, K)
            patch_logits = patch_logits.masked_fill(
                ~region_mask.unsqueeze(2), torch.finfo(patch_logits.dtype).min
            )
            patch_attention = patch_logits.softmax(dim=-1)
            region_features = (patch_attention @ h_regions).squeeze(2)
            if self.hsr_mil:
                patch_index = patch_attention.squeeze(2).argmax(dim=-1)
                salient_patch = torch.gather(
                    h_regions,
                    2,
                    patch_index[..., None, None].expand(-1, -1, 1, D),
                ).squeeze(2)
                if self.hsr_fusion == "concat":
                    region_features = self.patch_res_proj(
                        torch.cat((region_features, salient_patch), dim=-1)
                    )
                else:
                    region_features = (
                        region_features
                        + self.patch_res_alpha * self.patch_res_proj(salient_patch)
                    )
        region_features = self.norm_chunk(region_features)
        region_valid = region_mask.any(dim=-1)
        if self.region_attention is not None:
            region_features = self.region_attention(
                region_features, region_centers, region_valid
            )
        else:
            region_features = region_features * region_valid.unsqueeze(-1)
        if self.base_mil == "dtfd":
            assert self.dtfd_slide is not None
            view_feature, region_attention, _ = self.dtfd_slide(
                region_features, region_valid
            )
            region_attention = region_attention.unsqueeze(1)
        else:
            assert self.attn_slide is not None
            region_logits = self.attn_slide(region_features)
            region_logits = region_logits.masked_fill(
                ~region_valid.unsqueeze(1), torch.finfo(region_logits.dtype).min
            )
            region_attention = region_logits.softmax(dim=-1)
            view_feature = (region_attention @ region_features).squeeze(1)
        if self.hsr_mil:
            region_index = region_attention.squeeze(1).argmax(dim=-1)
            salient_region = torch.gather(
                region_features,
                1,
                region_index[:, None, None].expand(-1, 1, D),
            ).squeeze(1)
            if self.hsr_fusion == "concat":
                view_feature = self.slide_res_proj(
                    torch.cat((view_feature, salient_region), dim=-1)
                )
            else:
                view_feature = (
                    view_feature
                    + self.slide_res_alpha * self.slide_res_proj(salient_region)
                )

        grouped = (
            region_attention.transpose(-2, -1).unsqueeze(-1) * patch_attention
        ).squeeze(2)
        patch_attention_original = grouped.new_zeros(B, num_patches)
        valid = patch_indices >= 0
        patch_attention_original.scatter_add_(
            1,
            patch_indices.clamp_min(0).view(B, -1),
            (grouped * valid).view(B, -1),
        )
        return view_feature, patch_attention_original

    def _forward_multiscale_overlap(
        self,
        h: torch.Tensor,
        coords: torch.Tensor,
        mask: torch.Tensor,
        return_attention: bool,
    ) -> tuple[torch.Tensor, dict]:
        """Fuse four shifted partitions at each scale, then fuse scales."""
        assert self.attn_overlap is not None
        assert self.attn_scale is not None
        assert self.offset_embeddings is not None
        assert self.scale_embeddings is not None
        B, N, _ = h.shape
        scale_features = []
        scale_patch_attention = []
        overlap_attention_all = []
        for scale_index, grid_size in enumerate(self.grid_sizes):
            half = grid_size // 2
            offsets = ((0, 0), (half, 0), (0, half), (half, half))
            view_features = []
            view_patch_attention = []
            for offset_index, offset in enumerate(offsets):
                regions = self._shifted_grid_regions(
                    h, coords, mask, grid_size, offset
                )
                view_feature, patch_attention = self._pool_spatial_regions(
                    *regions, num_patches=N
                )
                view_features.append(
                    view_feature + self.offset_embeddings[offset_index]
                )
                view_patch_attention.append(patch_attention)
            views = torch.stack(view_features, dim=1)
            overlap_logits = self.attn_overlap(views)
            overlap_attention = overlap_logits.softmax(dim=-1)
            scale_feature = (overlap_attention @ views).squeeze(1)
            scale_feature = self.norm_overlap(scale_feature)
            scale_features.append(
                scale_feature + self.scale_embeddings[scale_index]
            )
            overlap_attention_all.append(overlap_attention.squeeze(1))
            view_patch = torch.stack(view_patch_attention, dim=1)
            scale_patch_attention.append(
                (overlap_attention @ view_patch).squeeze(1)
            )

        scales = torch.stack(scale_features, dim=1)
        patch_by_scale = torch.stack(scale_patch_attention, dim=1)
        if self.scale_fusion == "mean":
            scale_attention = scales.new_full(
                (scales.shape[0], 1, scales.shape[1]), 1.0 / scales.shape[1]
            )
            slide_feature = scales.mean(dim=1)
        elif self.scale_fusion == "concat":
            scale_attention = scales.new_full(
                (scales.shape[0], 1, scales.shape[1]), 1.0 / scales.shape[1]
            )
            assert self.concat_scale_proj is not None
            slide_feature = self.concat_scale_proj(scales.flatten(1, 2))
        else:
            scale_logits = self.attn_scale(scales)
            scale_attention = scale_logits.softmax(dim=-1)
            slide_feature = (scale_attention @ scales).squeeze(1)
        slide_feature = self.norm_scale(slide_feature)
        log_dict: dict = {}
        if return_attention:
            log_dict["attention"] = (
                scale_attention @ patch_by_scale
            ).squeeze(1)
            log_dict["attention_overlap"] = torch.stack(
                overlap_attention_all, dim=1
            )
            log_dict["attention_scale"] = scale_attention.squeeze(1)
        return slide_feature, log_dict

    def _forward_multiscale_staggered(
        self,
        h: torch.Tensor,
        coords: torch.Tensor,
        mask: torch.Tensor,
        return_attention: bool,
    ) -> tuple[torch.Tensor, dict]:
        """Fuse one physical-grid partition per scale."""
        assert self.attn_scale is not None
        assert self.scale_embeddings is not None
        assert self.norm_scale is not None
        _, num_patches, _ = h.shape
        scale_features = []
        scale_patch_attention = []
        for scale_index, grid_size in enumerate(self.grid_sizes):
            regions = self._shifted_grid_regions(
                h, coords, mask, grid_size, (0, 0)
            )
            scale_feature, patch_attention = self._pool_spatial_regions(
                *regions, num_patches=num_patches
            )
            scale_features.append(
                scale_feature + self.scale_embeddings[scale_index]
            )
            scale_patch_attention.append(patch_attention)

        scales = torch.stack(scale_features, dim=1)
        patch_by_scale = torch.stack(scale_patch_attention, dim=1)
        if self.scale_fusion == "mean":
            scale_attention = scales.new_full(
                (scales.shape[0], 1, scales.shape[1]), 1.0 / scales.shape[1]
            )
            slide_feature = scales.mean(dim=1)
        elif self.scale_fusion == "concat":
            scale_attention = scales.new_full(
                (scales.shape[0], 1, scales.shape[1]), 1.0 / scales.shape[1]
            )
            assert self.concat_scale_proj is not None
            slide_feature = self.concat_scale_proj(scales.flatten(1, 2))
        else:
            scale_logits = self.attn_scale(scales)
            scale_attention = scale_logits.softmax(dim=-1)
            slide_feature = (scale_attention @ scales).squeeze(1)
        slide_feature = self.norm_scale(slide_feature)
        log_dict: dict = {}
        if return_attention:
            log_dict["attention"] = (
                scale_attention @ patch_by_scale
            ).squeeze(1)
            log_dict["attention_scale"] = scale_attention.squeeze(1)
        return slide_feature, log_dict

    def forward_features(
        self,
        h: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
        coords: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, dict]:
        """h: (B, N, D)（或单 slide 2D 自动扩 batch），attn_mask: (B, N) 1=valid。

        coords: (B, N, 2) 整数像素坐标。当 spatial_chunk=True 且 coords 给定时，
        分块前按 Z-order 曲线重排 patch，使 chunk 对应空间邻域。
        """
        if h.dim() == 2:
            h = h.unsqueeze(0)
            if attn_mask is not None and attn_mask.dim() == 1:
                attn_mask = attn_mask.unsqueeze(0)
            if coords is not None and coords.dim() == 2:
                coords = coords.unsqueeze(0)
        B, N, _ = h.shape

        if self.spatial_mode != "none":
            if coords is None:
                raise ValueError(
                    f"spatial_mode={self.spatial_mode!r} requires coords with shape (B, N, 2); "
                    "the model will not silently fall back to sequential chunks"
                )
            if coords.shape != (B, N, 2):
                raise ValueError(
                    f"coords shape must be {(B, N, 2)}, got {tuple(coords.shape)}"
                )

        h = self.patch_embed(h)  # (B, N, embed_dim)

        # 空间一级区域：旧 Morton 顺序分块，或固定二维网格区域。
        order = None
        patch_indices = None
        region_coords = None
        region_centers = None
        m_full = (attn_mask.bool() if attn_mask is not None
                  else h.new_ones(B, N, dtype=torch.bool))
        if self.spatial_mode == "grid_multiscale_overlap":
            return self._forward_multiscale_overlap(
                h, coords, m_full, return_attention
            )
        if self.spatial_mode == "grid_multiscale_staggered":
            return self._forward_multiscale_staggered(
                h, coords, m_full, return_attention
            )
        if self.spatial_mode == "morton":
            order = self._morton_order(coords, m_full)  # (B, N)
            h = torch.gather(h, 1, order.unsqueeze(-1).expand(-1, -1, h.shape[-1]))
            attn_mask = torch.gather(m_full, 1, order)
            h_ck, m_ck = self._chunk(h, attn_mask)
        elif self.spatial_mode in {"grid", "grid_fourier_relpos"}:
            (
                h_ck,
                m_ck,
                patch_indices,
                region_coords,
                region_centers,
            ) = self._grid_regions(h, coords, m_full)
            if self.spatial_mode == "grid_fourier_relpos":
                assert self.position_encoder is not None
                # Express every patch relative to its own physical grid cell.
                coord_min = region_coords.float().masked_fill(
                    ~m_ck.unsqueeze(-1), torch.finfo(torch.float32).max
                ).amin(dim=2, keepdim=True)
                local_coords = (
                    region_coords.float() - coord_min
                ) / float(self.grid_size)
                local_coords = local_coords.masked_fill(
                    ~m_ck.unsqueeze(-1), 0.0
                )
                position = self.position_encoder(local_coords)
                h_ck = h_ck + position.to(h_ck.dtype) * m_ck.unsqueeze(-1)
        else:
            h_ck, m_ck = self._chunk(h, attn_mask)
        B_, M, K, D = h_ck.shape

        # chunk 内聚合：由 base_mil 选择 ABMIL 或 DTFD。
        if self.base_mil == "dtfd":
            assert self.dtfd_patch is not None
            chunk_feat, a_ck_sm, _ = self.dtfd_patch(
                h_ck.view(B_ * M, K, D),
                m_ck.view(B_ * M, K),
            )
            chunk_feat = chunk_feat.view(B_, M, D)
            a_ck_sm = a_ck_sm.view(B_, M, K)
        else:
            assert self.attn_chunk is not None
            a_ck = self.attn_chunk(h_ck.view(B_ * M, K, D))  # (B*M, 1, K)
            a_ck = a_ck.view(B_, M, 1, K)
            a_ck = a_ck + (1.0 - m_ck.float().unsqueeze(2)) * torch.finfo(a_ck.dtype).min
            a_ck_sm = a_ck.softmax(dim=-1)
            chunk_feat = (a_ck_sm @ h_ck).squeeze(2)  # (B_, M, D)
        
        if getattr(self, "hsr_mil", False):
            # 获取每个 chunk 内 attn 最高的 patch
            max_idx = a_ck.squeeze(2).argmax(dim=-1)  # (B_, M)
            max_idx = max_idx.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, 1, D) # (B_, M, 1, D)
            salient_patch_feat = torch.gather(h_ck, 2, max_idx).squeeze(2) # (B_, M, D)
            if self.hsr_fusion == "concat":
                chunk_feat = self.patch_res_proj(
                    torch.cat((chunk_feat, salient_patch_feat), dim=-1)
                )
            else:
                # 改进：使用可学习的 alpha 缩放残差，0 初始化防止破坏原有分布
                chunk_feat = chunk_feat + self.patch_res_alpha * self.patch_res_proj(salient_patch_feat)

        chunk_feat = self.norm_chunk(chunk_feat)

        # chunk 是否含至少 1 个 valid patch
        chunk_valid = m_ck.any(dim=-1)  # (B, M)
        if self.spatial_mode == "grid_fourier_relpos":
            assert self.region_attention is not None
            chunk_feat = self.region_attention(
                chunk_feat, region_centers, chunk_valid
            )
        if self.base_mil == "dtfd":
            assert self.dtfd_slide is not None
            slide_feat, a_sl_sm, _ = self.dtfd_slide(chunk_feat, chunk_valid)
        else:
            assert self.attn_slide is not None
            a_sl = self.attn_slide(chunk_feat)  # (B, 1, M)
            a_sl = a_sl + (1.0 - chunk_valid.float().unsqueeze(1)) * torch.finfo(a_sl.dtype).min
            if self.topk_chunks > 0:
                # Top-K hard attention：只让得分最高的 K 个 chunk 参与 softmax
                K_TOP = min(self.topk_chunks, M)
                topk_idx = a_sl.topk(K_TOP, dim=-1).indices          # (B, 1, K_TOP)
                topk_mask = torch.zeros_like(a_sl, dtype=torch.bool)
                topk_mask.scatter_(-1, topk_idx, True)
                a_sl = a_sl.masked_fill(~topk_mask, torch.finfo(a_sl.dtype).min)
            a_sl_sm = a_sl.softmax(dim=-1)
            slide_feat = (a_sl_sm @ chunk_feat).squeeze(1)  # (B, D)

        if getattr(self, "hsr_mil", False):
            # 获取最高 attn 的 chunk
            max_idx_sl = a_sl.squeeze(1).argmax(dim=-1) # (B,)
            max_idx_sl = max_idx_sl.unsqueeze(-1).unsqueeze(-1).expand(-1, 1, D) # (B, 1, D)
            salient_chunk_feat = torch.gather(chunk_feat, 1, max_idx_sl).squeeze(1) # (B, D)
            if self.hsr_fusion == "concat":
                slide_feat = self.slide_res_proj(
                    torch.cat((slide_feat, salient_chunk_feat), dim=-1)
                )
            else:
                # 改进：使用可学习的 alpha 缩放残差
                slide_feat = slide_feat + self.slide_res_alpha * self.slide_res_proj(salient_chunk_feat)

        log_dict: dict = {}
        if return_attention:
            with torch.no_grad():
                # 还原回 patch 级注意力：a_patch = a_slide_chunk * a_chunk_patch（带 mask）
                if self.base_mil == "dtfd":
                    a_patch_grouped = a_sl_sm.unsqueeze(-1) * a_ck_sm
                else:
                    a_patch = (a_sl_sm.transpose(-2, -1).unsqueeze(-1) * a_ck_sm)  # (B,M,1,K)
                    a_patch_grouped = a_patch.squeeze(2)
                if patch_indices is not None:
                    a_patch = a_patch_grouped.new_zeros(B_, N)
                    valid = patch_indices >= 0
                    a_patch.scatter_add_(
                        1,
                        patch_indices.clamp_min(0).view(B_, -1),
                        (a_patch_grouped * valid).view(B_, -1),
                    )
                else:
                    a_patch = a_patch_grouped.view(B_, -1)[:, :N]
                if order is not None:
                    # sorted position j came from original position order[j].
                    a_patch_original = torch.zeros_like(a_patch)
                    a_patch_original.scatter_(1, order, a_patch)
                    a_patch = a_patch_original
                log_dict["attention"] = a_patch
                log_dict["attention_chunk"] = a_sl_sm.squeeze(1)
        return slide_feat, log_dict

    def forward(
        self,
        h: torch.Tensor,
        loss_fn: Optional[nn.Module] = None,
        label: Optional[torch.LongTensor] = None,
        attn_mask: Optional[torch.Tensor] = None,
        return_attention: bool = False,
        return_slide_feats: bool = False,
        coords: Optional[torch.Tensor] = None,
    ) -> tuple[dict, dict]:
        slide_feat, log_dict = self.forward_features(
            h, attn_mask=attn_mask, return_attention=return_attention, coords=coords)
        logits = self.classifier(slide_feat)

        cls_loss = None
        if loss_fn is not None and label is not None:
            cls_loss = loss_fn(logits, label)
        results = {"logits": logits, "loss": cls_loss}
        log_dict["loss"] = cls_loss.item() if cls_loss is not None else -1.0
        if return_slide_feats:
            log_dict["slide_feats"] = slide_feat
        return results, log_dict


def build_habmil(cfg: dict, in_dim: int, num_classes: int) -> HABMIL:
    """从 yaml cfg 构造 H-ABMIL。"""
    mc = cfg.get("model", {})
    return HABMIL(
        in_dim=in_dim,
        embed_dim=int(mc.get("embed_dim", 512)),
        attn_dim=int(mc.get("attn_dim", 384)),
        chunk_size=int(mc.get("chunk_size", 256)),
        dropout=float(mc.get("dropout", 0.25)),
        num_classes=num_classes,
        num_fc_layers=int(mc.get("num_fc_layers", 1)),
        spatial_chunk=bool(mc.get("spatial_chunk", False)),
        spatial_mode=str(mc.get("spatial_mode", "none")),
        grid_size=int(mc.get("grid_size", 3584)),
        grid_sizes=tuple(mc.get("grid_sizes", (1792, 3584, 7168))),
        position_num_frequencies=int(mc.get("position_num_frequencies", 8)),
        region_attention_heads=int(mc.get("region_attention_heads", 4)),
        topk_chunks=int(mc.get("topk_chunks", 0)),
        hsr_mil=bool(mc.get("hsr_mil", False)),
        hsr_fusion=str(mc.get("hsr_fusion", "add")),
        scale_fusion=str(mc.get("scale_fusion", "attention")),
        use_position_encoding=bool(mc.get("use_position_encoding", True)),
        base_mil=str(mc.get("base_mil", "abmil")),
        dtfd_num_pseudo_bags=int(mc.get("dtfd_num_pseudo_bags", 8)),
    )
