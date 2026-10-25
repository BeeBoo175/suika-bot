"""Several trained networks used as one: their values and policies are averaged.

The search only needs `layout`, `eval`, `forward_value` and a call that returns the policy logits
and the value, so the average stands in for a single network. Policies are averaged as
log-probabilities, values as numbers.
"""

from __future__ import annotations

import torch

from suika_learner.model import WATERMELON_TYPE, PolicyValueNet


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


class LateEnsembleNet(EnsembleNet):
    """The first network alone until a watermelon is on the board, the average of all after.

    The ensemble's gain comes from the stage after the first watermelon, so the other networks
    only run for the boards that hold one; the rest cost a single network.
    """

    def _holds_watermelon(self, rows: torch.Tensor) -> torch.Tensor:
        layout = self.layout
        tail = layout.max_fruits * layout.fruit_fields
        types = rows[:, :tail].reshape(len(rows), layout.max_fruits, layout.fruit_fields)[:, :, 0]
        return (types == WATERMELON_TYPE).any(dim=1)

    def forward_value(self, rows: torch.Tensor) -> torch.Tensor:
        values = self.networks[0].forward_value(rows)
        late = self._holds_watermelon(rows)
        if late.any():
            others = [n.forward_value(rows[late]) for n in self.networks[1:]]
            values = values.clone()
            mean = (values[late] + torch.stack(others).sum(dim=0)) / len(self.networks)
            values[late] = mean.to(values.dtype)
        return values

    def __call__(self, rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, values = self.networks[0](rows)
        logits = torch.log_softmax(logits.float(), dim=-1)
        late = self._holds_watermelon(rows)
        if not late.any():
            return logits, values
        outputs = [n(rows[late]) for n in self.networks[1:]]
        late_logits = [torch.log_softmax(o[0].float(), dim=-1) for o in outputs]
        count = len(self.networks)
        logits = logits.clone()
        values = values.clone()
        mean_logits = (logits[late] + torch.stack(late_logits).sum(dim=0)) / count
        mean_values = (values[late] + torch.stack([o[1] for o in outputs]).sum(dim=0)) / count
        logits[late] = mean_logits.to(logits.dtype)
        values[late] = mean_values.to(values.dtype)
        return logits, values
