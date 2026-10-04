"""Pairwise geometric transformer encoder for Suika fruit boards.

Standard self-attention over unary (x, y) tokens struggles to recover exact circle-on-circle
surface gaps, burials, and split same-tier pairs. This encoder injects explicit pairwise
geometric features as per-head attention biases in every Pre-LN transformer block and trims
unused trailing fruit slots per batch so inference stays fast in real time.
"""

from __future__ import annotations

import torch
from torch import nn

PAIRWISE_EDGE_FEATURES = 10
LARGE_FRUIT_TIER = 5
CONTACT_SHARPNESS = 40.0
SPLIT_PAIR_MIN_DX = 0.35
# Fixed active-fruit cap during ONNX export; live Suika boards never exceed ~30 fruits.
ONNX_ACTIVE_FRUITS = 40


def build_pairwise_features(
    raw_x: torch.Tensor,
    raw_y: torch.Tensor,
    fruit_r: torch.Tensor,
    types: torch.Tensor,
    present: torch.Tensor,
    span_x: float,
    span_y: float,
) -> torch.Tensor:
    """Computes [B, M, M, PAIRWISE_EDGE_FEATURES] geometric relations between every fruit pair."""
    dx_raw = raw_x.unsqueeze(1) - raw_x.unsqueeze(2)
    dy_raw = raw_y.unsqueeze(1) - raw_y.unsqueeze(2)
    dist_raw = torch.sqrt(dx_raw.square() + dy_raw.square() + 1e-10)
    radii_sum = fruit_r.unsqueeze(1) + fruit_r.unsqueeze(2)
    surface_gap = (dist_raw - radii_sum) / span_x

    dx_norm = dx_raw / span_x
    dy_norm = dy_raw / span_y
    dist_norm = dist_raw / span_x
    is_touching = torch.sigmoid(-surface_gap * CONTACT_SHARPNESS)

    type_i = types.unsqueeze(2)
    type_j = types.unsqueeze(1)
    same_tier = (type_i == type_j).float()
    next_tier_up = (type_j == type_i + 1).float()
    next_tier_down = (type_i == type_j + 1).float()

    # Fruit i is buried under j when j is strictly larger, sits above i (smaller y), and overlaps x.
    buried_under = ((type_j > type_i) & (dy_raw < 0.0) & (dx_raw.abs() < radii_sum)).float()
    # Two large same-tier fruits separated horizontally across the container.
    split_large_pair = (
        (type_i == type_j) & (type_i >= LARGE_FRUIT_TIER) & (dx_norm.abs() > SPLIT_PAIR_MIN_DX)
    ).float()

    # Mask out self-pairs and any pair touching an empty slot.
    pair_present = present.unsqueeze(2) * present.unsqueeze(1)
    not_self = 1.0 - torch.eye(types.size(1), device=types.device, dtype=present.dtype).unsqueeze(0)
    valid = pair_present * not_self

    features = torch.stack(
        [
            dx_norm,
            dy_norm,
            dist_norm,
            surface_gap,
            is_touching,
            same_tier,
            next_tier_up,
            next_tier_down,
            buried_under,
            split_large_pair,
        ],
        dim=-1,
    )
    return features * valid.unsqueeze(-1)


class PairwiseAttentionBlock(nn.Module):
    """Pre-LN multi-head self-attention block with additive per-head pairwise bias and values."""

    def __init__(self, width: int, heads: int, dropout: float = 0.0):
        super().__init__()
        if width % heads != 0:
            raise ValueError(f"width ({width}) must be divisible by heads ({heads})")
        self.width = width
        self.heads = heads
        self.head_dim = width // heads
        self.scale = self.head_dim**-0.5

        self.norm1 = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.attn_drop = nn.Dropout(dropout)
        self.proj = nn.Linear(width, width)
        self.resid_drop = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * width, width),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        tokens: torch.Tensor,
        attn_bias: torch.Tensor,
        key_padding_mask: torch.Tensor,
        edge_values: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """tokens [B, L, W], attn_bias [B, H, L, L], key_padding_mask [B, L] (True = masked)."""
        batch, length, _ = tokens.shape
        normed = self.norm1(tokens)
        qkv = self.qkv(normed).reshape(batch, length, 3, self.heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale + attn_bias
        scores = scores.masked_fill(key_padding_mask.unsqueeze(1).unsqueeze(2), -1e4)
        weights = self.attn_drop(torch.softmax(scores, dim=-1))
        out = torch.matmul(weights, v)
        if edge_values is not None:
            edge_msg = torch.einsum("bhij,bijd->bhid", weights[:, :, 1:, 1:], edge_values)
            out = out.clone()
            out[:, :, 1:, :] = out[:, :, 1:, :] + edge_msg
        out = out.transpose(1, 2).reshape(batch, length, self.width)

        tokens = tokens + self.resid_drop(self.proj(out))
        tokens = tokens + self.ffn(self.norm2(tokens))
        return tokens


class PairwiseBoardEncoder(nn.Module):
    """Encodes board + active fruits with shared geometric pairwise attention biases and values."""

    def __init__(
        self,
        width: int,
        heads: int,
        layers: int,
        dropout: float = 0.0,
        edge_values: bool = False,
    ):
        super().__init__()
        self.heads = heads
        self.edge_bias = nn.Sequential(
            nn.Linear(PAIRWISE_EDGE_FEATURES, 2 * heads),
            nn.GELU(),
            nn.Linear(2 * heads, heads),
        )
        head_dim = width // heads
        self.edge_value = (
            nn.Sequential(
                nn.Linear(PAIRWISE_EDGE_FEATURES, head_dim),
                nn.GELU(),
                nn.Linear(head_dim, head_dim),
            )
            if edge_values
            else None
        )
        self.blocks = nn.ModuleList(
            [PairwiseAttentionBlock(width, heads, dropout=dropout) for _ in range(layers)]
        )
        self.final_norm = nn.LayerNorm(width)

    def forward(
        self,
        board_token: torch.Tensor,
        fruit_tokens: torch.Tensor,
        raw_x: torch.Tensor,
        raw_y: torch.Tensor,
        fruit_r: torch.Tensor,
        types: torch.Tensor,
        empty: torch.Tensor,
        span_x: float,
        span_y: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (encoded_board [B, W], encoded_fruits [B, M, W])."""
        batch, max_fruits, width = fruit_tokens.shape
        if torch.onnx.is_in_onnx_export():
            active = min(max_fruits, ONNX_ACTIVE_FRUITS)
        else:
            occupied_slots = (~empty).any(dim=0).nonzero(as_tuple=False)
            if occupied_slots.numel() == 0:
                active = 1
            else:
                active = int(occupied_slots[-1].item()) + 1

        active_fruits = fruit_tokens[:, :active]
        active_empty = empty[:, :active]
        active_present = (~active_empty).float()

        edge_feats = build_pairwise_features(
            raw_x[:, :active],
            raw_y[:, :active],
            fruit_r[:, :active],
            types[:, :active],
            active_present,
            span_x,
            span_y,
        )
        fruit_bias = self.edge_bias(edge_feats).permute(0, 3, 1, 2)
        edge_val = self.edge_value(edge_feats) if self.edge_value is not None else None

        # Pad attention bias by 1 along both axes for the leading board token.
        attn_bias = nn.functional.pad(fruit_bias, (1, 0, 1, 0))

        tokens = torch.cat([board_token, active_fruits], dim=1)
        padding = torch.cat([torch.zeros_like(active_empty[:, :1]), active_empty], dim=1)
        for block in self.blocks:
            tokens = block(tokens, attn_bias, padding, edge_values=edge_val)
        tokens = self.final_norm(tokens)

        encoded_board = tokens[:, 0]
        if active == max_fruits:
            encoded_fruits = tokens[:, 1:]
        else:
            pad_tail = fruit_tokens.new_zeros(batch, max_fruits - active, width)
            encoded_fruits = torch.cat([tokens[:, 1:], pad_tail], dim=1)
        return encoded_board, encoded_fruits
