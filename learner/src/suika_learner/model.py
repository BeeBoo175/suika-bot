"""The player's network: one encoder over the board, a policy head and a value head.

The encoder reads every fruit as a token (type and position) with a small transformer, joined by
one always-present board token so an empty container still encodes; the held fruit, the next fruit
and the bag's remaining counts join the pooled board. The policy head scores every column (the
actor); the value head estimates how many more drops the game will last (the critic).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn

from suika_learner.expert_data import ObservationLayout

# Rows of the fruit-type embeddings: every type id fits, 0 marks an empty slot.
TYPE_SLOTS = 32
# World units span about 0.3 across the container; this brings positions near unit range.
POSITION_SCALE = 10.0


@dataclass(frozen=True)
class NetworkConfig:
    width: int = 64
    layers: int = 2
    heads: int = 4
    hidden: int = 256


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
        self.type_embedding = nn.Embedding(TYPE_SLOTS, width)
        self.position = nn.Linear(2, width)
        self.board_token = nn.Parameter(torch.zeros(1, 1, width))
        block = nn.TransformerEncoderLayer(
            width, config.heads, 2 * width, dropout=0.0, batch_first=True
        )
        self.encoder = nn.TransformerEncoder(block, config.layers, enable_nested_tensor=False)
        self.held_embedding = nn.Embedding(TYPE_SLOTS, width)
        self.next_embedding = nn.Embedding(TYPE_SLOTS, width)
        self.bag = nn.Linear(layout.bag_types, width)
        self.trunk = nn.Sequential(
            nn.Linear(5 * width, config.hidden),
            nn.ReLU(),
            nn.Linear(config.hidden, config.hidden),
            nn.ReLU(),
        )
        self.policy = nn.Linear(config.hidden, layout.columns)
        self.value = nn.Linear(config.hidden, 1)

    def forward(self, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """rows [B, observation_size] -> column logits [B, columns], value [B]."""
        observation = split_observation(rows, self.layout)
        empty = observation.types == 0
        fruit = self.type_embedding(observation.types) + self.position(observation.positions)
        tokens = torch.cat([self.board_token.expand(len(rows), -1, -1), fruit], dim=1)
        padding = torch.cat([torch.zeros_like(empty[:, :1]), empty], dim=1)
        encoded = self.encoder(tokens, src_key_padding_mask=padding)
        present = (~empty).unsqueeze(-1).float()
        fruit_mean = (encoded[:, 1:] * present).sum(1) / present.sum(1).clamp(min=1)
        joined = torch.cat(
            [
                encoded[:, 0],
                fruit_mean,
                self.held_embedding(observation.held),
                self.next_embedding(observation.next),
                self.bag(observation.bag),
            ],
            dim=-1,
        )
        features = self.trunk(joined)
        return self.policy(features), self.value(features).squeeze(-1)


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


def load_network(path: Path, device: torch.device) -> PolicyValueNet:
    saved = torch.load(path, map_location=device, weights_only=True)
    network = PolicyValueNet(ObservationLayout(**saved["layout"]), NetworkConfig(**saved["config"]))
    network.load_state_dict(saved["state"])
    return network.to(device).eval()
