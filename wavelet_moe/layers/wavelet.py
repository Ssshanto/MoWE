import torch
import torch.nn as nn
import torch.nn.functional as F
import pywt


def _wavelet_kernels(wavelet_name: str, channels: int, *, kind: str) -> torch.Tensor:
    wavelet = pywt.Wavelet(wavelet_name)
    if kind == "dec":
        lo = wavelet.dec_lo
        hi = wavelet.dec_hi
    elif kind == "rec":
        lo = wavelet.rec_lo
        hi = wavelet.rec_hi
    else:
        raise ValueError(f"Unknown kind {kind!r}, expected 'dec' or 'rec'.")

    if kind == "dec":
        lo = torch.tensor(lo[::-1], dtype=torch.float32)
        hi = torch.tensor(hi[::-1], dtype=torch.float32)
    else:
        lo = torch.tensor(list(lo), dtype=torch.float32)
        hi = torch.tensor(list(hi), dtype=torch.float32)

    ll = torch.outer(lo, lo)
    lh = torch.outer(lo, hi)
    hl = torch.outer(hi, lo)
    hh = torch.outer(hi, hi)

    kernels = torch.stack([ll, lh, hl, hh], dim=0).unsqueeze(1)
    weight = kernels.repeat(channels, 1, 1, 1)
    return weight.view(channels * 4, 1, kernels.shape[-2], kernels.shape[-1])


def _synthesis_filters(wavelet_name: str) -> tuple[torch.Tensor, torch.Tensor]:
    wavelet = pywt.Wavelet(wavelet_name)
    return (
        torch.tensor(wavelet.rec_lo, dtype=torch.float32),
        torch.tensor(wavelet.rec_hi, dtype=torch.float32),
    )


def _fold_periodic_axis(
    x: torch.Tensor,
    output_size: int,
    before: int,
    after: int,
    axis: int,
) -> torch.Tensor:
    start = [slice(None)] * x.ndim
    start[axis] = slice(before, before + output_size)
    folded = x[tuple(start)].clone()

    if before:
        target = [slice(None)] * folded.ndim
        source = [slice(None)] * x.ndim
        target[axis] = slice(-before, None)
        source[axis] = slice(0, before)
        folded[tuple(target)] += x[tuple(source)]
    if after:
        target = [slice(None)] * folded.ndim
        source = [slice(None)] * x.ndim
        target[axis] = slice(0, after)
        source[axis] = slice(before + output_size, None)
        folded[tuple(target)] += x[tuple(source)]
    return folded


class FixedDWT(nn.Module):
    """Depthwise 2D DWT with fixed wavelet filters (analysis)."""

    def __init__(self, channels: int, wavelet_name: str):
        super().__init__()
        self.channels = channels
        self.wavelet_name = wavelet_name
        weight = _wavelet_kernels(wavelet_name, channels, kind="dec")
        self.register_buffer("weight", weight)
        self.kernel_size = weight.shape[-1]
        self.total_pad = self.kernel_size - 2

    def forward(self, x):
        b, c, h, w = x.shape
        if c != self.channels:
            raise ValueError(
                f"Expected {self.channels} channels for FixedDWT, got {c}."
            )
        if h % 2 != 0 or w % 2 != 0:
            raise ValueError("Input spatial dimensions must be even for the fixed DWT.")
        if self.total_pad:
            left = self.total_pad // 2
            right = self.total_pad - left
            top = self.total_pad // 2
            bottom = self.total_pad - top
            x = F.pad(x, (left, right, top, bottom), mode="circular")
        out = F.conv2d(x, self.weight, stride=2, padding=0, groups=self.channels)
        b, _, h2, w2 = out.shape
        out = out.view(b, self.channels, 4, h2, w2).permute(0, 2, 1, 3, 4).contiguous()
        ll, lh, hl, hh = out[:, 0], out[:, 1], out[:, 2], out[:, 3]
        return ll, lh, hl, hh


class FixedIDWT(nn.Module):
    """Depthwise 2D IDWT with fixed wavelet filters (synthesis)."""

    def __init__(self, channels: int, wavelet_name: str):
        super().__init__()
        self.channels = channels
        self.wavelet_name = wavelet_name
        weight = _wavelet_kernels(wavelet_name, channels, kind="rec")
        self.register_buffer("weight", weight)
        self.kernel_size = weight.shape[-1]
        self.total_pad = self.kernel_size - 2
        lo, hi = _synthesis_filters(wavelet_name)
        self.register_buffer(
            "vertical_weight",
            torch.stack((lo, hi))
            .view(2, 1, self.kernel_size, 1)
            .repeat(self.channels * 2, 1, 1, 1),
            persistent=False,
        )
        self.register_buffer(
            "horizontal_weight",
            torch.stack((lo, hi))
            .view(2, 1, 1, self.kernel_size)
            .repeat(self.channels, 1, 1, 1),
            persistent=False,
        )

    def forward(self, ll, lh, hl, hh):
        if not (ll.shape == lh.shape == hl.shape == hh.shape):
            raise ValueError("All sub-bands must share the same shape for IDWT.")
        b, c, h, w = ll.shape
        if c != self.channels:
            raise ValueError(
                f"Expected {self.channels} channels for FixedIDWT, got {c}."
            )
        # Small maps do not amortize the second separable-convolution launch.
        if self.kernel_size < 6 or min(h, w) < 128:
            x = torch.stack((ll, lh, hl, hh), dim=1)
            x = x.permute(0, 2, 1, 3, 4).reshape(b, c * 4, h, w)
            out = F.conv_transpose2d(
                x, self.weight, stride=2, groups=self.channels
            )
            if not self.total_pad:
                return out
            before = self.total_pad // 2
            after = self.total_pad - before
            out = _fold_periodic_axis(out, h * 2, before, after, axis=-2)
            return _fold_periodic_axis(out, w * 2, before, after, axis=-1)

        x = torch.stack((ll, hl, lh, hh), dim=2).reshape(b, c * 4, h, w)
        out = F.conv_transpose2d(
            x,
            self.vertical_weight,
            stride=(2, 1),
            groups=self.channels * 2,
        )
        left = self.total_pad // 2
        right = self.total_pad - left
        top = self.total_pad // 2
        bottom = self.total_pad - top
        if self.total_pad:
            out = _fold_periodic_axis(out, h * 2, top, bottom, axis=-2)

        out = F.conv_transpose2d(
            out,
            self.horizontal_weight,
            stride=(1, 2),
            groups=self.channels,
        )
        if self.total_pad:
            out = _fold_periodic_axis(out, w * 2, left, right, axis=-1)
        return out
