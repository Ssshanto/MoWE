from __future__ import annotations

from typing import NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from wavelet_moe.layers.wavelet import FixedDWT, FixedIDWT


class RoutingCache(NamedTuple):
    details: tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], ...]
    weights: torch.Tensor


class MoWEDown(nn.Module):
    def __init__(
        self,
        channels: int,
        experts: tuple[str, ...],
        context_reduction: int = 8,
        context_scale: float = 0.5,
        temperature: float = 1.0,
    ):
        super().__init__()
        if not experts:
            raise ValueError("At least one wavelet expert is required.")
        self.channels = int(channels)
        self.experts = tuple(experts)
        self.context_scale = float(context_scale)
        self.temperature = float(temperature)
        self.transforms = nn.ModuleList(
            [FixedDWT(self.channels, name) for name in self.experts]
        )

        if len(self.experts) == 1:
            self.gate = None
            self.context = None
        else:
            hidden = max(1, self.channels // int(context_reduction))
            self.gate = nn.Conv2d(self.channels, len(self.experts), 3, padding=1)
            self.context = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(1),
                nn.Linear(self.channels, hidden),
                nn.SiLU(inplace=True),
                nn.Linear(hidden, len(self.experts)),
            )

    def reset_router_output(self) -> None:
        if self.gate is not None and self.gate.bias is not None:
            nn.init.zeros_(self.gate.bias)
        if self.context is not None:
            nn.init.zeros_(self.context[-1].weight)
            nn.init.zeros_(self.context[-1].bias)

    def _routing_weights(self, x: torch.Tensor) -> torch.Tensor:
        output_size = (x.shape[-2] // 2, x.shape[-1] // 2)
        if self.gate is None:
            return x.new_ones((x.shape[0], 1, *output_size))

        logits = F.avg_pool2d(self.gate(x), kernel_size=2, stride=2)
        context = self.context(x).unsqueeze(-1).unsqueeze(-1)
        logits = logits + self.context_scale * context
        if self.training:
            weights = F.gumbel_softmax(
                logits.float(), tau=self.temperature, hard=True, dim=1
            )
        else:
            index = logits.argmax(dim=1, keepdim=True)
            weights = torch.zeros_like(logits).scatter_(1, index, 1.0)
        return weights.to(dtype=x.dtype)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, RoutingCache]:
        weights = self._routing_weights(x)
        mixed_ll = None
        details = []
        for index, transform in enumerate(self.transforms):
            ll, lh, hl, hh = transform(x)
            details.append((lh, hl, hh))
            weighted = ll * weights[:, index : index + 1]
            mixed_ll = weighted if mixed_ll is None else mixed_ll + weighted
        return mixed_ll, RoutingCache(tuple(details), weights)


class MoWEUp(nn.Module):
    def __init__(self, channels: int, experts: tuple[str, ...]):
        super().__init__()
        self.channels = int(channels)
        self.experts = tuple(experts)
        self.transforms = nn.ModuleList(
            [FixedIDWT(self.channels, name) for name in self.experts]
        )

    def forward(self, ll: torch.Tensor, cache: RoutingCache) -> torch.Tensor:
        if len(cache.details) != len(self.transforms):
            raise ValueError("Routing cache does not match the configured experts.")
        weights = F.interpolate(cache.weights, scale_factor=2, mode="nearest")
        output = None
        for index, transform in enumerate(self.transforms):
            reconstructed = transform(ll, *cache.details[index])
            weighted = reconstructed * weights[:, index : index + 1]
            output = weighted if output is None else output + weighted
        return output
