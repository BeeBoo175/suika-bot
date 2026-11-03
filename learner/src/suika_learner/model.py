"""The player's network: one encoder over the board, an analytical raycast policy head and a critic.

The encoder reads every fruit as a token (type, physical radius, kill-line clearance and merge
relations to the held/next fruit) with a transformer, joined by an always-present board token and
both mean and max board pooling so a single fruit near the kill line is never washed out. The
policy head performs an analytical circle-drop raycast at each drop column's exact physical release
coordinate x_c: it computes the exact first-contact impact height y_hit(c), impact top-edge
clearance to the kill line, impact roll slope sin(theta), and secondary roll-pocket merge targets.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch
from torch import nn

from suika_learner.expert_data import ObservationLayout
from suika_learner.pairwise_encoder import PairwiseBoardEncoder

# Rows of the fruit-type embeddings: every type id fits, 0 marks an empty slot.
TYPE_SLOTS = 32
WATERMELON_TYPE = 11
# World units span about 0.3 across the container; this brings positions near unit range.
POSITION_SCALE = 10.0

# Container geometry from packages/core/src/constants.ts (world units, y points down).
LEFT_WALL_INNER_X = 0.0179
RIGHT_WALL_INNER_X = 0.2779
FLOOR_TOP_Y = 0.4032
DANGER_LINE_Y = 0.0032 + 350.0 / 4500.0
DROP_WALL_MARGIN = 10.0 / 4500.0
CONTAINER_SPAN_X = RIGHT_WALL_INNER_X - LEFT_WALL_INNER_X
CONTAINER_SPAN_Y = FLOOR_TOP_Y - DANGER_LINE_Y
SPRITE_SCALE = 197e-6

# Exact fruit physical radii by type id (0 = empty, 1..23 = Cherry..Blueberry).
FRUIT_RADII: tuple[float, ...] = (
    0.0,
    98 * 0.5007070063694267 * SPRITE_SCALE,
    132 * 0.5 * SPRITE_SCALE,
    200 * 0.5 * SPRITE_SCALE,
    208 * 0.5 * SPRITE_SCALE,
    265 * 0.5 * SPRITE_SCALE,
    341 * 0.5 * SPRITE_SCALE,
    394 * 0.5 * SPRITE_SCALE,
    484 * 0.4839186335599873 * SPRITE_SCALE,
    536 * 0.5 * SPRITE_SCALE,
    660 * 0.5 * SPRITE_SCALE,
    778 * 0.49924357034795763 * SPRITE_SCALE,
    113 * 0.4327431046821617 * SPRITE_SCALE,
    132 * 0.5 * SPRITE_SCALE,
    200 * 0.4731308966763676 * SPRITE_SCALE,
    208 * 0.5 * SPRITE_SCALE,
    265 * 0.5 * SPRITE_SCALE,
    341 * 0.5 * SPRITE_SCALE,
    394 * 0.5 * SPRITE_SCALE,
    484 * 0.49018336302281945 * SPRITE_SCALE,
    536 * 0.5 * SPRITE_SCALE,
    660 * 0.5 * SPRITE_SCALE,
    778 * 0.5 * SPRITE_SCALE,
    150 * 0.37282330897417126 * SPRITE_SCALE,
    *([0.01] * 8),
)

FRUIT_GEOM_FEATURES = 8
COLUMN_LOCAL_SCALARS = 9
COLUMN_LOCAL_SCALARS_RICH = 14


@dataclass(frozen=True)
class NetworkConfig:
    width: int = 64
    layers: int = 2
    heads: int = 4
    hidden: int = 256
    pairwise: bool = False
    edge_values: bool = False
    dropout: float = 0.0
    column_attn: bool = False
    # The wider set of per-column inputs. Unset means it follows `column_attn`, as in checkpoints
    # saved before the two could be chosen apart.
    rich_columns: bool | None = None
    # False blanks everything the drop raycast tells the column head, leaving only the position.
    raycast: bool = True
    queue_in_encoder: bool = False
    # Game stages the value tells apart by how many watermelons are on the board (0, 1, ...,
    # capped at `value_stages - 1`); 1 keeps a single value head.
    value_stages: int = 1
    # An extra head, used only in training, that predicts whether a watermelon forms soon.
    melon_head: bool = False
    # Outputs of a training-only head for planning targets (see expert_labels.py); 0 for none.
    aux_dim: int = 0

    def __post_init__(self) -> None:
        if self.rich_columns is None:
            object.__setattr__(self, "rich_columns", self.column_attn)


class ColumnInteractionHead(nn.Module):
    """Compares all 32 candidate drop columns via local 1D conv + global Pre-LN self-attention."""

    def __init__(self, in_dim: int, width: int, heads: int, dropout: float = 0.0):
        super().__init__()
        self.proj_in = nn.Sequential(
            nn.Linear(in_dim, width),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.local_conv = nn.Conv1d(width, width, kernel_size=5, padding=2)
        self.norm1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, 2 * width),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * width, width),
            nn.Dropout(dropout),
        )
        self.out = nn.Linear(width, 1)

    def forward(self, col_input: torch.Tensor) -> torch.Tensor:
        """col_input [B, C, in_dim] -> column logits [B, C]."""
        h = self.proj_in(col_input)
        h = h + nn.functional.gelu(self.local_conv(h.transpose(1, 2)).transpose(1, 2))
        normed = self.norm1(h)
        attn_out, _ = self.attn(normed, normed, normed, need_weights=False)
        h = h + attn_out
        h = h + self.ffn(self.norm2(h))
        return self.out(h).squeeze(-1)


@dataclass(frozen=True)
class Observation:
    types: torch.Tensor  # [B, M] long, 0 for an empty slot
    positions: torch.Tensor  # [B, M, 2] scaled
    held: torch.Tensor  # [B] long
    next: torch.Tensor  # [B] long
    bag: torch.Tensor  # [B, bag_types] float


def split_observation(rows: torch.Tensor, layout: ObservationLayout) -> Observation:
    """Cuts flat observation rows into the parts the network reads."""
    slots_end = layout.max_fruits * layout.fruit_fields
    slots = rows[:, :slots_end].reshape(-1, layout.max_fruits, layout.fruit_fields)
    return Observation(
        types=slots[:, :, 0].long(),
        positions=slots[:, :, 1:3] * POSITION_SCALE,
        held=rows[:, slots_end].long(),
        next=rows[:, slots_end + 1].long(),
        bag=rows[:, slots_end + 2 : slots_end + 2 + layout.bag_types],
    )


class PolicyValueNet(nn.Module):
    def __init__(self, layout: ObservationLayout, config: NetworkConfig = NetworkConfig()):
        super().__init__()
        self.layout = layout
        self.config = config
        width = config.width
        self.register_buffer("radii", torch.tensor(FRUIT_RADII, dtype=torch.float32))
        self.type_embedding = nn.Embedding(TYPE_SLOTS, width)
        self.position = nn.Sequential(
            nn.Linear(FRUIT_GEOM_FEATURES, width),
            nn.ReLU(),
            nn.Linear(width, width),
        )
        self.board_token = nn.Parameter(torch.zeros(1, 1, width))
        if config.pairwise:
            self.pairwise_encoder = PairwiseBoardEncoder(
                width,
                config.heads,
                config.layers,
                dropout=config.dropout,
                edge_values=config.edge_values,
            )
            self.encoder = None
        else:
            block = nn.TransformerEncoderLayer(
                width, config.heads, 2 * width, dropout=config.dropout, batch_first=True
            )
            self.encoder = nn.TransformerEncoder(block, config.layers, enable_nested_tensor=False)
            self.pairwise_encoder = None
        self.held_embedding = nn.Embedding(TYPE_SLOTS, width)
        self.next_embedding = nn.Embedding(TYPE_SLOTS, width)
        self.bag = nn.Linear(layout.bag_types, width)
        self.trunk = nn.Sequential(
            nn.Linear(6 * width, config.hidden),
            nn.ReLU(),
            nn.Linear(config.hidden, config.hidden),
            nn.ReLU(),
        )
        self.policy = nn.Linear(config.hidden, layout.columns)
        column_scalars = COLUMN_LOCAL_SCALARS_RICH if config.rich_columns else COLUMN_LOCAL_SCALARS
        column_inputs = config.hidden + 2 * width + column_scalars
        if config.column_attn:
            self.column_head = ColumnInteractionHead(
                column_inputs, width, config.heads, dropout=config.dropout
            )
        else:
            self.column_head = nn.Sequential(
                nn.Linear(column_inputs, width),
                nn.ReLU(),
                nn.Linear(width, 1),
            )
        self.value = nn.Linear(config.hidden, 1)
        # Each stage adds a correction to the stage before it, starting at zero, so a model that
        # gains stages begins exactly as the single-head model it came from (weight promotion).
        self.stage_value: nn.Linear | None = None
        if config.value_stages > 1:
            self.stage_value = nn.Linear(config.hidden, config.value_stages - 1)
            nn.init.zeros_(self.stage_value.weight)
            nn.init.zeros_(self.stage_value.bias)
        self.melon: nn.Linear | None = nn.Linear(config.hidden, 1) if config.melon_head else None
        self.aux: nn.Linear | None = (
            nn.Linear(config.hidden, config.aux_dim) if config.aux_dim > 0 else None
        )

    def _encode_board(
        self, rows: torch.Tensor
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        observation = split_observation(rows, self.layout)
        types = observation.types.clamp(0, TYPE_SLOTS - 1)
        held = observation.held.clamp(0, TYPE_SLOTS - 1)
        nxt = observation.next.clamp(0, TYPE_SLOTS - 1)
        empty = types == 0
        present = (~empty).float()

        raw_x = observation.positions[:, :, 0] / POSITION_SCALE
        raw_y = observation.positions[:, :, 1] / POSITION_SCALE
        fruit_r = self.radii[types]
        held_r = self.radii[held]

        norm_x = ((raw_x - LEFT_WALL_INNER_X) / CONTAINER_SPAN_X) * present
        norm_y = ((raw_y - DANGER_LINE_Y) / CONTAINER_SPAN_Y) * present
        norm_r = (fruit_r / CONTAINER_SPAN_X) * present
        top_clearance = (((raw_y - fruit_r) - DANGER_LINE_Y) / CONTAINER_SPAN_Y) * present + (
            1.0 - present
        )
        danger_alarm = torch.relu(1.0 - top_clearance * 3.5) * present
        matches_held = (types == held.unsqueeze(1)).float() * present
        matches_next = (types == nxt.unsqueeze(1)).float() * present
        matches_chain = (types == (held.unsqueeze(1) + 1)).float() * present

        geom = torch.stack(
            [
                norm_x,
                norm_y,
                norm_r,
                top_clearance,
                danger_alarm,
                matches_held,
                matches_next,
                matches_chain,
            ],
            dim=-1,
        )
        held_emb = self.held_embedding(held)
        next_emb = self.next_embedding(nxt)
        bag_emb = self.bag(observation.bag)
        fruit = (self.type_embedding(types) + self.position(geom)) * present.unsqueeze(-1)
        board_tokens = self.board_token.expand(rows.shape[0], -1, -1)
        if self.config.queue_in_encoder:
            board_tokens = board_tokens + (held_emb + next_emb + bag_emb).unsqueeze(1)
        if self.pairwise_encoder is not None:
            encoded_board, raw_encoded_fruits = self.pairwise_encoder(
                board_tokens,
                fruit,
                raw_x,
                raw_y,
                fruit_r,
                types,
                empty,
                CONTAINER_SPAN_X,
                CONTAINER_SPAN_Y,
            )
        else:
            tokens = torch.cat([board_tokens, fruit], dim=1)
            padding = torch.cat([torch.zeros_like(empty[:, :1]), empty], dim=1)
            encoded = self.encoder(tokens, src_key_padding_mask=padding)
            encoded_board = encoded[:, 0]
            raw_encoded_fruits = encoded[:, 1:]

        present_mask = present.unsqueeze(-1)
        encoded_fruits = raw_encoded_fruits * present_mask
        fruit_mean = encoded_fruits.sum(1) / present_mask.sum(1).clamp(min=1.0)
        has_any = (present_mask.sum(1) > 0).float()
        fruit_max = (
            raw_encoded_fruits.masked_fill(empty.unsqueeze(-1), -1e4).max(dim=1).values * has_any
        )

        joined = torch.cat(
            [
                encoded_board,
                fruit_mean,
                fruit_max,
                held_emb,
                next_emb,
                bag_emb,
            ],
            dim=-1,
        )
        features = self.trunk(joined)
        return (
            features,
            encoded_fruits,
            raw_x,
            raw_y,
            fruit_r,
            held_r,
            types,
            held,
            nxt,
            danger_alarm,
            matches_held,
            matches_next,
            matches_chain,
            present,
        )

    def forward_value(self, rows: torch.Tensor) -> torch.Tensor:
        """Value-only pass: skips the 32-column raycast and column interaction head."""
        features = self._encode_board(rows)[0]
        return self._value_of(features, rows)

    def forward(self, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """rows [B, observation_size] -> column logits [B, columns], value [B]."""
        logits, values, _ = self._forward_heads(rows)
        return logits, values

    def forward_with_melon(
        self, rows: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Like `forward`, plus the logit [B] that a watermelon forms within the next drops."""
        if self.melon is None:
            raise ValueError("this network has no watermelon head")
        logits, values, features = self._forward_heads(rows)
        return logits, values, self.melon(features).squeeze(-1)

    def forward_with_aux(
        self, rows: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Like `forward`, plus the planning-target outputs [B, aux_dim]."""
        if self.aux is None:
            raise ValueError("this network has no planning-target head")
        logits, values, features = self._forward_heads(rows)
        return logits, values, self.aux(features)

    def _forward_heads(self, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        (
            features,
            encoded_fruits,
            raw_x,
            raw_y,
            fruit_r,
            held_r,
            types,
            held,
            nxt,
            danger_alarm,
            matches_held,
            matches_next,
            matches_chain,
            present,
        ) = self._encode_board(rows)
        column_logits = self._score_columns(
            features,
            encoded_fruits,
            raw_x,
            raw_y,
            fruit_r,
            held_r,
            types,
            held,
            nxt,
            danger_alarm,
            matches_held,
            matches_next,
            matches_chain,
            present,
        )
        return self.policy(features) + column_logits, self._value_of(features, rows), features

    def _value_of(self, features: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
        base = self.value(features).squeeze(-1)
        if self.stage_value is None:
            return base
        stage = self._stage_of(rows)
        corrections = self.stage_value(features)
        reached = torch.arange(1, self.config.value_stages, device=rows.device) <= stage.unsqueeze(
            -1
        )
        return base + (corrections * reached).sum(dim=-1)

    def _stage_of(self, rows: torch.Tensor) -> torch.Tensor:
        layout = self.layout
        types = rows[:, : layout.max_fruits * layout.fruit_fields : layout.fruit_fields]
        watermelons = (types == WATERMELON_TYPE).sum(dim=1)
        return watermelons.clamp(max=self.config.value_stages - 1)

    def _score_columns(
        self,
        features: torch.Tensor,
        encoded_fruits: torch.Tensor,
        raw_x: torch.Tensor,
        raw_y: torch.Tensor,
        fruit_r: torch.Tensor,
        held_r: torch.Tensor,
        types: torch.Tensor,
        held: torch.Tensor,
        nxt: torch.Tensor,
        danger_alarm: torch.Tensor,
        matches_held: torch.Tensor,
        matches_next: torch.Tensor,
        matches_chain: torch.Tensor,
        present: torch.Tensor,
    ) -> torch.Tensor:
        """Analytical circle-drop raycast at each drop column's exact world coordinate x_c."""
        columns = self.layout.columns
        steps = torch.linspace(0.0, 1.0, columns, device=features.device)
        margin = held_r + DROP_WALL_MARGIN
        min_x = LEFT_WALL_INNER_X + margin
        max_x = RIGHT_WALL_INNER_X - margin
        col_x = min_x.unsqueeze(1) + (max_x - min_x).unsqueeze(1) * steps.unsqueeze(0)

        dx = raw_x.unsqueeze(1) - col_x.unsqueeze(2)
        contact_r = (held_r.unsqueeze(1).unsqueeze(2) + fruit_r.unsqueeze(1)).clamp(min=1e-4)
        norm_dx = dx / contact_r
        present_col = present.unsqueeze(1)

        # Exact circle-on-circle contact height: y_hit = y_m - sqrt(R^2 - dx^2).
        in_shaft = (norm_dx.abs() < 1.0) & (present_col > 0.5)
        dy_contact = torch.sqrt((contact_r.square() - dx.square()).clamp(min=0.0))
        floor_y = (FLOOR_TOP_Y - held_r).unsqueeze(1).unsqueeze(2)
        y_hit = torch.where(in_shaft, raw_y.unsqueeze(1) - dy_contact, floor_y)

        # First-contact fruit is the one with the minimum y_hit (highest point in the shaft).
        hit_score = -y_hit / CONTAINER_SPAN_Y * 35.0
        hit_score = hit_score.masked_fill(~in_shaft, -1e4)
        has_hit = in_shaft.any(dim=-1, keepdim=True).float()
        first_hit_attn = torch.softmax(hit_score, dim=-1) * in_shaft.float()
        first_hit_attn = first_hit_attn / first_hit_attn.sum(dim=-1, keepdim=True).clamp(min=1e-5)

        min_y_hit = y_hit.min(dim=-1).values
        impact_top_y = min_y_hit - held_r.unsqueeze(1)
        impact_clearance = (impact_top_y - DANGER_LINE_Y) / CONTAINER_SPAN_Y
        impact_kill_alarm = torch.relu(1.0 - impact_clearance * 4.0)

        # Roll direction off first-contact fruit: sin(theta) = (x_m - x_c) / R.
        sin_theta = (norm_dx.clamp(-1.0, 1.0) * first_hit_attn).sum(dim=-1)
        hit_x = (raw_x.unsqueeze(1) * first_hit_attn).sum(dim=-1)
        hit_r = (contact_r * first_hit_attn).sum(dim=-1)
        roll_dir = torch.where(sin_theta >= 0.0, -1.0, 1.0)
        roll_pocket_x = (hit_x + roll_dir * hit_r * 0.85).clamp(
            LEFT_WALL_INNER_X, RIGHT_WALL_INNER_X
        )

        pocket_dx = (raw_x.unsqueeze(1) - roll_pocket_x.unsqueeze(2)) / contact_r
        pocket_dy = (raw_y.unsqueeze(1) - min_y_hit.unsqueeze(2)) / CONTAINER_SPAN_Y
        pocket_dist2 = pocket_dx.square() + (pocket_dy * 3.0).square()
        pocket_weight = torch.exp(-0.5 * pocket_dist2) * present_col * has_hit
        pocket_norm = pocket_weight / pocket_weight.sum(dim=-1, keepdim=True).clamp(min=1e-5)

        near_weight = torch.exp(-0.5 * (norm_dx / 1.4).square()) * present_col
        near_norm = near_weight / near_weight.sum(dim=-1, keepdim=True).clamp(min=1e-5)
        col_near_encoded = torch.bmm(near_norm, encoded_fruits)
        col_surface_encoded = torch.bmm(first_hit_attn, encoded_fruits)

        col_instant_merge = (matches_held.unsqueeze(1) * first_hit_attn).sum(dim=-1)
        col_next_merge = (matches_next.unsqueeze(1) * first_hit_attn).sum(dim=-1)
        col_chain_merge = (matches_chain.unsqueeze(1) * first_hit_attn).sum(dim=-1)
        col_roll_merge = (matches_held.unsqueeze(1) * pocket_norm).sum(dim=-1)
        col_roll_chain = (matches_chain.unsqueeze(1) * pocket_norm).sum(dim=-1)
        col_danger = torch.maximum(
            impact_kill_alarm, (danger_alarm.unsqueeze(1) * first_hit_attn).sum(dim=-1)
        )
        col_pos = steps.unsqueeze(0).expand(features.shape[0], -1)

        scalar_list = [
            1.0 - impact_clearance.clamp(-0.5, 1.5),
            col_danger,
            col_instant_merge,
            col_next_merge,
            col_chain_merge,
            col_roll_merge,
            col_roll_chain,
            sin_theta,
            col_pos,
        ]
        if self.config.rich_columns:
            held_col = held.unsqueeze(1)
            smaller_fruit = ((types < held_col) & (present > 0.5)).float()
            larger_fruit = ((types > held_col) & (present > 0.5)).float()
            tier_diff = ((types - held_col).float() / 10.0) * present
            col_hits_floor = 1.0 - has_hit.squeeze(-1)
            col_buries_smaller = (smaller_fruit.unsqueeze(1) * first_hit_attn).sum(dim=-1)
            col_lands_larger = (larger_fruit.unsqueeze(1) * first_hit_attn).sum(dim=-1)
            col_tier_diff = (tier_diff.unsqueeze(1) * first_hit_attn).sum(dim=-1)
            next_is_chain = (nxt == (held + 1)).float().unsqueeze(1)
            col_post_merge_combo = col_instant_merge * next_is_chain
            scalar_list.extend(
                [
                    col_hits_floor,
                    col_buries_smaller,
                    col_lands_larger,
                    col_tier_diff,
                    col_post_merge_combo,
                ]
            )
        scalars = torch.stack(scalar_list, dim=-1)
        if not self.config.raycast:
            position_only = torch.zeros_like(scalars[0, 0])
            position_only[COLUMN_LOCAL_SCALARS - 1] = 1.0
            scalars = scalars * position_only
            col_near_encoded = torch.zeros_like(col_near_encoded)
            col_surface_encoded = torch.zeros_like(col_surface_encoded)
        expanded_global = features.unsqueeze(1).expand(-1, columns, -1)
        col_input = torch.cat(
            [expanded_global, col_near_encoded, col_surface_encoded, scalars], dim=-1
        )
        if self.config.column_attn:
            return self.column_head(col_input)
        return self.column_head(col_input).squeeze(-1)


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_network(network: PolicyValueNet, path: Path, extra: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "layout": asdict(network.layout),
            "config": asdict(network.config),
            "state": network.state_dict(),
            "extra": extra or {},
        },
        path,
    )


def with_value_stages(network: PolicyValueNet, stages: int) -> PolicyValueNet:
    """A copy of `network` that tells `stages` game stages apart and values boards as before."""
    if stages <= network.config.value_stages:
        return network
    config = replace(network.config, value_stages=stages)
    upgraded = PolicyValueNet(network.layout, config).to(next(network.parameters()).device)
    upgraded.load_state_dict(network.state_dict(), strict=False)
    return upgraded.eval()


def with_melon_head(network: PolicyValueNet) -> PolicyValueNet:
    """A copy of `network` with a watermelon head added; it plays exactly as before."""
    if network.melon is not None:
        return network
    upgraded = PolicyValueNet(network.layout, replace(network.config, melon_head=True))
    upgraded = upgraded.to(next(network.parameters()).device)
    upgraded.load_state_dict(network.state_dict(), strict=False)
    return upgraded.eval()


def network_config(saved: dict) -> NetworkConfig:
    """The config of a saved network.

    Some checkpoints carry the settings of an optional outcome head. Without the head they describe
    exactly this network and are dropped; with it the file holds a network that cannot be built.
    """
    settings = dict(saved)
    if settings.pop("outcome_head", False):
        raise ValueError("this checkpoint has an outcome head, which this network does not have")
    settings.pop("outcome_weight", None)
    return NetworkConfig(**settings)


def load_network(path: Path, device: torch.device) -> PolicyValueNet:
    saved = torch.load(path, map_location=device, weights_only=True)
    config = network_config(saved["config"])
    network = PolicyValueNet(ObservationLayout(**saved["layout"]), config)
    network.load_state_dict(saved["state"])
    return network.to(device).eval()
