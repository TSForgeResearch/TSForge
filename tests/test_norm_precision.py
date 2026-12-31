"""Normalization statistics stay accurate for series whose level is far above their variation."""
import numpy as np
import pytest
import torch

from tsforge.dataloaders._forking_sequences import ForkingSequences
from tsforge.scalers.torch_scalers import Scaler

W = 24
LEVELS = [(0.0, 1.0), (101_000.0, 150.0), (500_000.0, 200.0), (1e7, 1000.0)]      # level, variation


def _series(window):
    """[4, 200, 1, 1] float32 series and mask, and their exact trailing mean and std."""
    rng = np.random.default_rng(0)
    y = np.stack([level + spread * rng.standard_normal(200) for level, spread in LEVELS]).astype(np.float32)
    mask = np.ones_like(y)
    mask[:, 50:53] = 0.0
    mean, std = np.zeros(y.shape), np.zeros(y.shape)
    for i in range(len(y)):
        for t in range(200):
            start = 0 if window == -1 else max(0, t + 1 - window)
            seen = y[i, start:t + 1][mask[i, start:t + 1] == 1].astype(np.float64)
            mean[i, t], std[i, t] = seen.mean(), np.sqrt(seen.var() + 1e-5)
    return torch.from_numpy(y)[..., None, None], torch.from_numpy(mask)[..., None], mean, std


@pytest.mark.parametrize("window", [W, -1])
def test_dataloader_statistics_match_exact_ones(window):
    x, mask, mean, std = _series(window)
    fork = ForkingSequences(context_len=W, fcd_samples=1, norm_window_size=window)
    stats = fork._compute_norm_stats(x, mask.unsqueeze(-1))
    assert {v.dtype for v in stats.values()} == {torch.float32}
    np.testing.assert_allclose(stats["mean"][..., 0, 0].numpy(), mean, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(stats["stdev"][:, 1:, 0, 0].numpy(), std[:, 1:], rtol=1e-4)


def test_scaler_statistics_match_exact_ones():
    x, mask, mean, std = _series(-1)
    stats = Scaler("standard", stride=1)._get_statistics(x, mask.unsqueeze(-1))
    assert stats["stdev"].dtype == torch.float32
    np.testing.assert_allclose(stats["mean"][..., 0, 0].numpy(), mean, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(stats["stdev"][:, 1:, 0, 0].numpy(), std[:, 1:], rtol=1e-4)
