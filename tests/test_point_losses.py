"""
Point losses (mae, mse, huber) match a direct computation under both reductions.

Models emit a trailing output dim ([..., 1] for a point forecast). Without dropping
it, preds would broadcast against the targets and give a wrong loss with no error.

Run directly or with pytest:
    python tests/test_point_losses.py
"""
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tsforge.common._base_model import _BaseLoss
from tsforge.metrics.torch_losses import get_loss

B, T, H, C = 3, 4, 5, 2
ELEMENTWISE = {
    "mae": lambda e: e.abs(),
    "mse": lambda e: e**2,
    "huber": lambda e: torch.where(e.abs() < 1, 0.5 * e**2, e.abs() - 0.5),
}


@pytest.mark.parametrize("reduction", ["flat", "per_series"])
@pytest.mark.parametrize("name", list(ELEMENTWISE))
def test_point_loss_matches_direct(name, reduction):
    torch.manual_seed(0)
    y = torch.randn(B, T, H, C)
    preds = torch.randn(B, T, H, C, 1, requires_grad=True)
    mask = (torch.rand(B, T, H, C) > 0.3).float()

    loss_fn = get_loss(name)
    assert loss_fn.outputsize_multiplier == 1
    loss = _BaseLoss(loss_fn, scaler=None, reduction=reduction)._compute(
        {"outsample_y": y, "preds": preds, "outsample_mask": mask}
    )

    err = ELEMENTWISE[name](preds[..., 0] - y) * mask
    if reduction == "flat":
        expected = err.sum() / mask.sum()
    else:
        expected = (err.sum((1, 2, 3)) / mask.sum((1, 2, 3))).mean()
    assert torch.allclose(loss, expected)

    loss.backward()
    assert torch.isfinite(preds.grad).all()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
