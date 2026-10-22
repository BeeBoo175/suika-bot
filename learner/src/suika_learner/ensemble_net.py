"""Several trained networks used as one: their values and policies are averaged.

The search only needs `layout`, `eval`, `forward_value` and a call that returns the policy logits
and the value, so the average stands in for a single network. Policies are averaged as
log-probabilities, values as numbers.
"""

from __future__ import annotations

import torch

from suika_learner.model import PolicyValueNet


class EnsembleNet:
    def __init__(self, networks: list[PolicyValueNet]):
        self.networks = networks
        self.layout = networks[0].layout

    def eval(self) -> EnsembleNet:
        for network in self.networks:
            network.eval()
        return self

    def forward_value(self, rows: torch.Tensor) -> torch.Tensor:
        return torch.stack([n.forward_value(rows) for n in self.networks]).mean(dim=0)

    def __call__(self, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = [n(rows) for n in self.networks]
        logits = torch.stack([torch.log_softmax(o[0].float(), dim=-1) for o in outputs]).mean(dim=0)
        return logits, torch.stack([o[1] for o in outputs]).mean(dim=0)
