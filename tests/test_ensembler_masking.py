"""
A masked or NaN forecast stays NaN in the torch Ensembler output, instead of being
filled from the other FCDs' pool, and training through it stays finite.

The loss wrapper zeroes masked positions with torch.where before the loss, so the
NaNs neither reach the loss value (NaN * 0 = NaN under a multiplicative mask) nor
the gradients.

Run directly or with pytest:
    python tests/test_ensembler_masking.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tsforge.common._base_model import _BaseLoss
from tsforge.ensemble_layers.ensembler_torch import Ensembler
from tsforge.metrics.torch_losses import LossFunction, _quantile_loss

B, C, T, H, Q = 2, 2, 7, 6, 3
METHODS = ["mean", "median", "ewm"]


def _ensembler(method, stride=1, window_size=None):
    cfg = SimpleNamespace(
        stride=stride, ensemble_method=method, h=H,
        ensemble_window_size=window_size, alpha=0.5,
    )
    return Ensembler(cfg)


def _mask(seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.rand(B, T, H, C, generator=g) > 0.2).int()  # [B, T, H, C]


def test_masked_forecast_stays_nan():
    torch.manual_seed(0)
    x = torch.randn(B, C, T, H, Q, dtype=torch.float64)
    mask = _mask()
    masked = (mask == 0).permute(0, 3, 1, 2)[..., None].expand(B, C, T, H, Q)
    for method in METHODS:
        out = _ensembler(method)(x, mask=mask)
        assert torch.isnan(out[masked]).all(), method
        assert torch.isfinite(out[~masked]).all(), method


def test_nan_forecast_stays_nan_without_mask():
    torch.manual_seed(0)
    x = torch.randn(B, C, T, H, Q, dtype=torch.float64)
    x[0, 1, 3, 2, :] = float("nan")
    for method in METHODS:
        out = _ensembler(method)(x)
        assert torch.isnan(out[0, 1, 3, 2]).all(), method
        assert int(torch.isnan(out).sum()) == Q, method


def test_masked_forecast_left_out_of_pools():
    # masking a forecast gives the same output as setting it to NaN
    torch.manual_seed(0)
    x = torch.randn(B, C, T, H, Q, dtype=torch.float64)
    mask = _mask()
    x_nan = torch.where(
        (mask == 0).permute(0, 3, 1, 2)[..., None], torch.full_like(x, float("nan")), x
    )
    for method in METHODS:
        out = _ensembler(method)(x, mask=mask)
        ref = _ensembler(method)(x_nan)
        assert torch.allclose(out, ref, equal_nan=True), method


def test_training_through_masked_ensembler_is_finite():
    torch.manual_seed(0)
    quantiles = [0.1, 0.5, 0.9]
    loss = _BaseLoss(LossFunction(_quantile_loss, quantiles), scaler=None)
    mask = _mask()
    y = torch.randn(B, T, H, C, dtype=torch.float64)
    for method in METHODS:
        for stride, window_size in [(1, None), (2, 2)]:
            x = torch.randn(B, C, T, H, Q, dtype=torch.float64, requires_grad=True)
            out = _ensembler(method, stride, window_size)(x, mask=mask)
            assert torch.isnan(out).any()  # the masked forecasts
            batch = {
                "outsample_y": y,
                "preds": out.permute(0, 2, 3, 1, 4),  # [B, T, H, C, Q]
                "outsample_mask": mask,
            }
            value = loss._compute(batch)
            value.backward()
            assert torch.isfinite(value), (method, stride, window_size)
            assert torch.isfinite(x.grad).all(), (method, stride, window_size)
            # a masked forecast gets no gradient
            masked = (mask == 0).permute(0, 3, 1, 2)[..., None].expand_as(x)
            assert (x.grad[masked] == 0).all(), (method, stride, window_size)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"{name}: passed")
