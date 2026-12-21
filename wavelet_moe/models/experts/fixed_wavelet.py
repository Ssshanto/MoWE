import torch
import torch.nn as nn
import torch.nn.functional as F

from wavelet_moe.layers.wavelet import FixedDWT, FixedIDWT
from wavelet_moe.models.detail_adapter import DetailAdapterBank


class FixedWaveletExpertBlock(nn.Module):
    """Encoder block with fixed wavelet experts and spatial gating."""

    def __init__(
        self,
        channels: int,
        experts: list[str],
        use_router_context: bool = True,
        router_context_reduction: int = 8,
        router_context_scale: float = 1.0,
    ):
        super().__init__()
        if len(experts) < 1:
            raise ValueError("experts must contain at least one wavelet name.")
        if int(router_context_reduction) < 1:
            raise ValueError(
                f"router_context_reduction must be >= 1, got {router_context_reduction}."
            )
        self.experts = experts
        self.dwt_layers = nn.ModuleList([FixedDWT(channels, name) for name in experts])
        self.gate = nn.Conv2d(channels, len(experts), kernel_size=3, padding=1)
        nn.init.kaiming_normal_(self.gate.weight, mode="fan_out", nonlinearity="relu")
        nn.init.constant_(self.gate.bias, 0.0)
        with torch.no_grad():
            self.gate.bias[0] = 0.5

        self.use_router_context = bool(use_router_context)
        self.router_context_reduction = int(router_context_reduction)
        self.router_context_scale = float(router_context_scale)
        if self.use_router_context:
            hidden_channels = max(1, channels // self.router_context_reduction)
            self.router_context_pool = nn.AdaptiveAvgPool2d(1)
            self.router_context_mlp = nn.Sequential(
                nn.Linear(channels, hidden_channels),
                nn.SiLU(inplace=True),
                nn.Linear(hidden_channels, len(experts)),
            )
            nn.init.zeros_(self.router_context_mlp[-1].weight)
            nn.init.zeros_(self.router_context_mlp[-1].bias)
        else:
            self.router_context_pool = None
            self.router_context_mlp = None

        self.norm_ll = nn.BatchNorm2d(channels)
        self.norm_lh = nn.ModuleList([nn.BatchNorm2d(channels) for _ in experts])
        self.norm_hl = nn.ModuleList([nn.BatchNorm2d(channels) for _ in experts])
        self.norm_hh = nn.ModuleList([nn.BatchNorm2d(channels) for _ in experts])

    def _compute_router_context_bias(self, x: torch.Tensor) -> torch.Tensor | None:
        if not self.use_router_context or self.router_context_mlp is None:
            return None
        pooled = self.router_context_pool(x).flatten(1)
        bias = self.router_context_mlp(pooled)
        return bias.unsqueeze(-1).unsqueeze(-1)

    def _compute_gate_pooled(
        self,
        pooled_logits: torch.Tensor,
        context_bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return one-hot sub-band routing weights (uniform during warmup)."""
        if getattr(self, "force_uniform", False):
            gate_pooled = torch.ones_like(pooled_logits)
            return gate_pooled / gate_pooled.sum(dim=1, keepdim=True)

        masked_logits = pooled_logits
        if context_bias is not None:
            masked_logits = masked_logits + self.router_context_scale * context_bias

        temperature = getattr(self, "gate_temperature", 1.0)
        if not self.training or bool(getattr(self, "deterministic_gate", False)):
            hard_idx = masked_logits.argmax(dim=1, keepdim=True)
            gate_pooled = torch.zeros_like(masked_logits)
            gate_pooled.scatter_(1, hard_idx, 1.0)
            return gate_pooled
        # Straight-through keeps hard routing in forward and stable gradients in training.
        # Force fp32 to avoid numerical instability under AMP at low temperatures.
        return F.gumbel_softmax(
            masked_logits.float(), tau=temperature, hard=True, dim=1
        )

    def forward(
        self,
        x,
        return_weights: bool = False,
        return_gate_map: bool = True,
        return_router_probs: bool = False,
    ):
        if len(self.experts) == 1:
            pooled_logits = x.new_zeros(
                (x.shape[0], 1, x.shape[-2] // 2, x.shape[-1] // 2)
            )
            gate_pooled = torch.ones_like(pooled_logits)
        else:
            gate_logits = self.gate(x)
            pooled_logits = F.avg_pool2d(gate_logits, kernel_size=2, stride=2)
            context_bias = self._compute_router_context_bias(x)
            gate_pooled = self._compute_gate_pooled(
                pooled_logits,
                context_bias=context_bias,
            )
        gate_full = (
            F.interpolate(gate_pooled, size=x.shape[-2:], mode="nearest")
            if return_gate_map
            else None
        )

        ll_mixed = None
        details = []
        # Straight-through routing needs every expert value for its training gradient.
        for idx, dwt in enumerate(self.dwt_layers):
            ll, lh, hl, hh = dwt(x)
            details.append(
                (self.norm_lh[idx](lh), self.norm_hl[idx](hl), self.norm_hh[idx](hh))
            )
            weight = gate_pooled[:, idx : idx + 1]
            ll_mixed = ll * weight if ll_mixed is None else ll_mixed + ll * weight
        ll_mixed = self.norm_ll(ll_mixed)

        if return_weights:
            outputs = [ll_mixed, details, gate_full, gate_pooled]
            if return_router_probs:
                outputs.append(torch.softmax(pooled_logits, dim=1))
            return tuple(outputs)
        return ll_mixed, details


class FixedInverseWaveletExpertBlock(nn.Module):
    """Decoder block with fixed wavelet experts and pixel-space mixing.

    Optionally includes DetailAdapters that learn per-channel gains for
    detail subbands, allowing suppression of noisy high-frequency content.
    """

    def __init__(
        self, channels: int, experts: list[str], use_detail_adapter: bool = True
    ):
        super().__init__()
        if len(experts) < 1:
            raise ValueError("experts must contain at least one wavelet name.")
        self.experts = experts
        self.use_detail_adapter = use_detail_adapter
        self.idwt_layers = nn.ModuleList(
            [FixedIDWT(channels, name) for name in experts]
        )

        if use_detail_adapter:
            # One adapter per expert for each detail subband type
            # Adapters learn to suppress noisy details (especially useful for db4)
            self.detail_adapters = nn.ModuleList(
                [DetailAdapterBank(channels) for _ in experts]
            )
        else:
            self.detail_adapters = None

    def forward(self, ll, details, gate_pooled: torch.Tensor):
        out = None
        # Upsample gates to full resolution for pixel mixing.
        # Use nearest upsampling to maintain hard gating selection boundaries.
        gate_full = F.interpolate(
            gate_pooled, size=(ll.shape[-2] * 2, ll.shape[-1] * 2), mode="nearest"
        )

        for idx, idwt in enumerate(self.idwt_layers):
            lh, hl, hh = details[idx]

            if self.use_detail_adapter and self.detail_adapters is not None:
                lh, hl, hh = self.detail_adapters[idx](lh, hl, hh)

            rec = idwt(ll, lh, hl, hh)
            weight = gate_full[:, idx : idx + 1]
            rec = rec * weight
            out = rec if out is None else out + rec
        return out
