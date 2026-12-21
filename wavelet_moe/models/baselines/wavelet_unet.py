from __future__ import annotations

import torch
import torch.nn as nn

from wavelet_moe.layers.wavelet import FixedDWT, FixedIDWT
from wavelet_moe.models.detail_adapter import DetailAdapterBank
from wavelet_moe.models.experts import (
    FixedInverseWaveletExpertBlock,
    FixedWaveletExpertBlock,
)
from .blocks import DoubleConv, OutConv


class WaveletUNet(nn.Module):
    """U-Net backbone whose subclasses set the wavelet down/up transitions."""

    def __init__(
        self,
        n_channels,
        n_classes,
        n_layers=3,
        base_filters=64,
        use_detail_adapter: bool = False,
    ):
        super().__init__()
        if n_layers < 1:
            raise ValueError("WaveletUNet requires at least one encoder level.")
        self.n_layers = n_layers
        self.level_channels = [base_filters * 2**i for i in range(n_layers + 1)]
        self.use_detail_adapter = bool(use_detail_adapter)

        self.inc = DoubleConv(n_channels, self.level_channels[0])
        self.down_convs = nn.ModuleList(
            [
                DoubleConv(self.level_channels[i], self.level_channels[i + 1])
                for i in range(n_layers)
            ]
        )
        # Keep wavelet variants parameter-comparable to UNet (no extra deep bottleneck block).
        self.bottleneck = nn.Identity()
        self.outc = OutConv(self.level_channels[0], n_classes)

        self.dwt_layers = None
        self.idwt_layers = None
        self.norm_ll = None
        self.norm_details = None

        decoder_levels = list(reversed(range(n_layers)))
        self.reducers = nn.ModuleList(
            [
                nn.Conv2d(
                    self.level_channels[level + 1],
                    self.level_channels[level],
                    kernel_size=1,
                    bias=False,
                )
                for level in decoder_levels
            ]
        )
        self.up_convs = nn.ModuleList(
            [
                DoubleConv(self.level_channels[level] * 2, self.level_channels[level])
                for level in decoder_levels
            ]
        )
        if self.use_detail_adapter:
            self.detail_adapters = nn.ModuleList(
                [DetailAdapterBank(self.level_channels[i]) for i in range(n_layers)]
            )
        else:
            self.detail_adapters = None

    def forward(self, x):
        skips = []
        details = []

        x = self.inc(x)

        for level in range(self.n_layers):
            skips.append(x)
            ll, lh, hl, hh = self.dwt_layers[level](x)
            if self.norm_ll is not None:
                ll = self.norm_ll[level](ll)
            if self.norm_details is not None:
                lh = self.norm_details[level][0](lh)
                hl = self.norm_details[level][1](hl)
                hh = self.norm_details[level][2](hh)
            details.append((lh, hl, hh))
            x = self.down_convs[level](ll)

        x = self.bottleneck(x)

        decoder_levels = list(reversed(range(self.n_layers)))
        for idx, level in enumerate(decoder_levels):
            ll = self.reducers[idx](x)
            lh, hl, hh = details[level]
            if self.detail_adapters is not None:
                lh, hl, hh = self.detail_adapters[level](lh, hl, hh)
            x = self.idwt_layers[level](ll, lh, hl, hh)
            skip = skips[level]
            x = torch.cat([x, skip], dim=1)
            x = self.up_convs[idx](x)

        return self.outc(x)


class FixedDWTUNet(WaveletUNet):
    """Single-family control retaining MoWE's subband normalization and detail path."""

    def __init__(
        self,
        n_channels,
        n_classes,
        n_layers=3,
        base_filters=64,
        wavelet="haar",
        use_detail_adapter=True,
    ):
        super().__init__(
            n_channels=n_channels,
            n_classes=n_classes,
            n_layers=n_layers,
            base_filters=base_filters,
            use_detail_adapter=use_detail_adapter,
        )
        self.wavelet = wavelet
        self.dwt_layers = nn.ModuleList(
            [FixedDWT(self.level_channels[i], wavelet) for i in range(n_layers)]
        )
        self.idwt_layers = nn.ModuleList(
            [FixedIDWT(self.level_channels[i], wavelet) for i in range(n_layers)]
        )
        self.norm_ll = nn.ModuleList(
            [nn.BatchNorm2d(self.level_channels[i]) for i in range(n_layers)]
        )
        self.norm_details = nn.ModuleList(
            [
                nn.ModuleList(
                    [nn.BatchNorm2d(self.level_channels[i]) for _ in range(3)]
                )
                for i in range(n_layers)
            ]
        )


class MoWEUNet(WaveletUNet):
    """MoE U-Net with fixed wavelet experts and spatial gating."""

    def __init__(
        self,
        n_channels,
        n_classes,
        n_layers=3,
        base_filters=64,
        experts: list[str] | None = None,
        use_detail_adapter: bool = True,
        use_router_context: bool = True,
        router_context_reduction: int = 8,
        router_context_scale: float = 0.5,
        gate_balance_weight: float = 0.005,
    ):
        super().__init__(
            n_channels=n_channels,
            n_classes=n_classes,
            n_layers=n_layers,
            base_filters=base_filters,
        )
        self.experts = experts or ["haar", "db2", "db4"]
        self.use_detail_adapter = use_detail_adapter
        self.use_router_context = bool(use_router_context)
        self.router_context_reduction = int(router_context_reduction)
        self.router_context_scale = float(router_context_scale)
        self.gate_balance_weight = float(gate_balance_weight)
        self._track_gate_balance = self.gate_balance_weight > 0.0
        num_experts = len(self.experts)
        self.dwt_layers = nn.ModuleList(
            [
                FixedWaveletExpertBlock(
                    self.level_channels[i],
                    experts=self.experts,
                    use_router_context=self.use_router_context,
                    router_context_reduction=self.router_context_reduction,
                    router_context_scale=self.router_context_scale,
                )
                for i in range(n_layers)
            ]
        )
        self.idwt_layers = nn.ModuleList(
            [
                FixedInverseWaveletExpertBlock(
                    self.level_channels[i],
                    experts=self.experts,
                    use_detail_adapter=use_detail_adapter,
                )
                for i in range(n_layers)
            ]
        )
        # Expert usage tracking buffers
        self.register_buffer("_expert_usage_sum", torch.zeros(n_layers, num_experts))
        self.register_buffer("_expert_usage_count", torch.tensor(0.0))

    def _update_usage(self, level: int, gate_pooled: torch.Tensor) -> None:
        """Accumulate hard routing counts for post-run expert usage reporting."""
        with torch.no_grad():
            usage = gate_pooled.sum(dim=(0, 2, 3))
            self._expert_usage_sum[level] += usage.to(self._expert_usage_sum.device)
            self._expert_usage_count += gate_pooled[:, 0].numel()

    def _balance_loss(
        self, gate_pooled: torch.Tensor, router_probs: torch.Tensor
    ) -> torch.Tensor:
        """Switch-Transformer load-balancing term for one level."""
        num_experts = gate_pooled.shape[1]
        assignment_fraction = gate_pooled.sum(dim=(0, 2, 3)) / gate_pooled[:, 0].numel()
        mean_router_probability = router_probs.mean(dim=(0, 2, 3))
        return num_experts * (assignment_fraction * mean_router_probability).sum()

    def forward(self, x, return_gate_maps: bool = False):
        skips = []
        details = []
        gate_maps = [] if return_gate_maps else None
        gate_stack = []

        track_balance = bool(getattr(self, "_track_gate_balance", False))
        gate_balance = torch.tensor(0.0, device=x.device) if track_balance else None
        self._last_gate_balance = None

        x = self.inc(x)
        for level in range(self.n_layers):
            skips.append(x)
            routing = self.dwt_layers[level](
                x,
                return_weights=True,
                return_gate_map=gate_maps is not None,
                return_router_probs=track_balance,
            )
            ll, detail_list, gate_full, gate_pooled = routing[:4]
            details.append(detail_list)
            x = self.down_convs[level](ll)
            # Decoder reuses the exact routing used at encoder sub-band resolution.
            gate_stack.append(gate_pooled)
            self._update_usage(level, gate_pooled)
            if track_balance:
                gate_balance = gate_balance + self._balance_loss(
                    gate_pooled, routing[4]
                )
            if gate_maps is not None:
                gate_maps.append(gate_full.detach().cpu())

        x = self.bottleneck(x)

        decoder_levels = list(reversed(range(self.n_layers)))
        for idx, level in enumerate(decoder_levels):
            ll = self.reducers[idx](x)
            x = self.idwt_layers[level](ll, details[level], gate_stack[level])
            x = torch.cat([x, skips[level]], dim=1)
            x = self.up_convs[idx](x)

        if track_balance:
            self._last_gate_balance = gate_balance

        logits = self.outc(x)
        if return_gate_maps:
            return logits, {"gate_maps": gate_maps}
        return logits

    def expert_usage_percent(self) -> torch.Tensor:
        """Returns overall expert usage as percentages [num_experts]."""
        total = self._expert_usage_sum.sum(dim=0)
        if total.sum() == 0:
            return torch.zeros_like(total)
        return total / total.sum()

    def expert_usage_percent_per_level(self) -> torch.Tensor:
        """Returns per-level expert usage as percentages [n_layers, num_experts]."""
        if self._expert_usage_sum.sum() == 0:
            return torch.zeros_like(self._expert_usage_sum)
        level_sums = self._expert_usage_sum.sum(dim=1, keepdim=True).clamp(min=1e-8)
        return self._expert_usage_sum / level_sums

    def reset_expert_usage(self):
        """Reset expert usage statistics."""
        self._expert_usage_sum.zero_()
        self._expert_usage_count.zero_()
