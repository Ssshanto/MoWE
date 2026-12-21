from __future__ import annotations

import torch
import torch.nn as nn


class DetailAdapter(nn.Module):
    def __init__(self, channels: int, init_logit: float = 2.2):
        super().__init__()
        self.weight = nn.Parameter(torch.full((1, channels, 1, 1), init_logit))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(self.weight)


class DetailAdapterBank(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.lh = DetailAdapter(channels)
        self.hl = DetailAdapter(channels)
        self.hh = DetailAdapter(channels)

    def forward(
        self, lh: torch.Tensor, hl: torch.Tensor, hh: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.lh(lh), self.hl(hl), self.hh(hh)
