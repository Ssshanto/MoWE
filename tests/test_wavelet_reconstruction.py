import pytest
import torch
import torch.nn.functional as F

from wavelet_moe.layers.wavelet import FixedDWT, FixedIDWT


@pytest.mark.parametrize("wavelet", ["haar", "db2", "db4"])
@pytest.mark.parametrize("shape", [(32, 48), (256, 256)])
def test_fixed_wavelet_round_trip(wavelet, shape):
    torch.manual_seed(0)
    x = torch.randn(2, 3, *shape)
    coeffs = FixedDWT(3, wavelet)(x)
    reconstructed = FixedIDWT(3, wavelet)(*coeffs)

    torch.testing.assert_close(reconstructed, x, rtol=1e-5, atol=2e-6)


@pytest.mark.parametrize("wavelet", ["haar", "db2", "db4"])
@pytest.mark.parametrize("shape", [(16, 24), (128, 128)])
def test_fixed_idwt_matches_dense_reference(wavelet, shape):
    torch.manual_seed(0)
    coefficients = tuple(torch.randn(2, 3, *shape) for _ in range(4))
    transform = FixedIDWT(3, wavelet)
    actual = transform(*coefficients)

    ll, lh, hl, hh = coefficients
    batch, channels, height, width = ll.shape
    stacked = torch.stack((ll, lh, hl, hh), dim=1)
    stacked = stacked.permute(0, 2, 1, 3, 4).reshape(
        batch, channels * 4, height, width
    )
    expected = F.conv_transpose2d(
        stacked, transform.weight, stride=2, groups=channels
    )
    pad = transform.total_pad
    if pad:
        before = pad // 2
        after = pad - before
        folded_height = expected[..., before : before + height * 2, :].clone()
        if before:
            folded_height[..., -before:, :] += expected[..., :before, :]
        if after:
            folded_height[..., :after, :] += expected[..., before + height * 2 :, :]
        expected = folded_height[..., before : before + width * 2].clone()
        if before:
            expected[..., -before:] += folded_height[..., :before]
        if after:
            expected[..., :after] += folded_height[..., before + width * 2 :]

    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=2e-6)
