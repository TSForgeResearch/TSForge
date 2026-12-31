"""Window sampling: windows are drawn in proportion to their number of real prediction values."""
from types import SimpleNamespace

import pytest
import torch

from tsforge.dataloaders._forking_sequences import MIN_NORM_OBS, ForkingSequences
from tsforge.dataloaders.factory import DataLoaderFactory, _training_pad_floor

CTX, H = 16, 4


def _collate_only_factory(fcd_samples: int, stride: int = 1) -> DataLoaderFactory:
    """A factory whose only job is `_full_series_collate_fn` (no datasets built)."""
    factory = DataLoaderFactory.__new__(DataLoaderFactory)
    factory.mcfg = SimpleNamespace(
        context_len=CTX, patch_len=1, stride=stride, horizon_override=None,
        fcd_samples=fcd_samples,
    )
    return factory


def _train_item(n_real: int, seed: int, horizon: int = H) -> dict:
    """A PerSeriesDataset-style training item: n_real real rows + H - 1 masked extension rows."""
    g = torch.Generator().manual_seed(seed)
    T = n_real + horizon - 1
    y = torch.randn(T, 1, 1, generator=g)
    mask = torch.ones(T, 1)
    mask[n_real:] = 0.0
    return dict(
        x_enc=y, x_futr=torch.zeros(T, 1, 0), available_mask=mask, loss_mask=mask.clone(),
        series_len=torch.tensor(T), horizon=torch.tensor(horizon),
        dataset_name="toy", channel_ids=["0"], is_multivariate=False,
    )


def _collated(n_reals, fcd_samples: int, seed: int = 0, stride: int = 1) -> dict:
    factory = _collate_only_factory(fcd_samples, stride)
    items = [_train_item(n, seed + i) for i, n in enumerate(n_reals)]
    return factory._full_series_collate_fn(items, for_training=True)


def _train_forker(fcd_samples: int, **kw) -> ForkingSequences:
    return ForkingSequences(
        context_len=CTX, fcd_samples=fcd_samples, patch_len=1, stride=1,
        fcd_sampler="heterogeneous", norm_window_size=kw.pop("norm_window_size", CTX),
        fcd_seed=1, **kw,
    )


def _brute_force_weights(batch: dict, fcd_samples: int) -> torch.Tensor:
    """[B, max_start + 1] scored prediction values of the block's last date, counted one by one."""
    avail, loss = batch["available_mask"], batch["loss_mask"]
    B, S, C = avail.shape
    margin = fcd_samples - 1
    weights = torch.zeros(B, S - (CTX + margin + H) + 1)
    for b in range(B):
        for start in range(weights.shape[1]):
            for c in range(C):
                if avail[b, start:start + CTX, c].sum() >= MIN_NORM_OBS:
                    first = start + CTX + margin
                    weights[b, start] += loss[b, first:first + H, c].sum()
    return weights


@pytest.mark.parametrize("fcd_samples", [1, 3])
@pytest.mark.parametrize("n_reals", [[6, 9, 12], [CTX + 1, CTX + 2, 40], [40, 45, 60]])
def test_windows_are_drawn_in_proportion_to_their_real_targets(n_reals, fcd_samples):
    """Also for series longer than the context: early dates on padded context are used."""
    batch = _collated(n_reals, fcd_samples=fcd_samples)
    fs = _train_forker(fcd_samples=fcd_samples)
    expected = _brute_force_weights(batch, fcd_samples)
    assert (expected.sum(1) > 0).all()
    n_draws = 3000
    counts = torch.zeros_like(expected)
    rows = torch.arange(len(n_reals))
    for step in range(n_draws):
        fs._step = step
        starts, _ = fs.fcd_sampler(available_mask=batch["available_mask"], channel_mask=batch["channel_mask"],
                                   fcd_samples=fcd_samples, horizon=H, loss_mask=batch["loss_mask"])
        counts[rows, starts] += 1
    assert counts[expected == 0].sum() == 0
    share = expected / expected.sum(1, keepdim=True)
    assert (counts / n_draws - share).abs().max() < 0.04


def test_every_window_sampled_from_a_series_just_over_the_context_has_targets():
    """Most of its dates have a full horizon to predict, on a partly padded context."""
    batch = _collated([CTX + 2], fcd_samples=1)
    fs = _train_forker(fcd_samples=1)
    full = 0
    for step in range(200):
        live = fs(batch, horizon=H, fcd_samples=1, step=step)["outsample_mask"][0].sum()
        assert live > 0
        full += int(live == H)
    assert full > 100


def test_window_weights_ignore_channels_without_history():
    fs = _train_forker(fcd_samples=1)
    available = torch.ones(1, CTX + H + 5, 3)
    available[0, :CTX + 2, 1] = 0.0                            # no history before step CTX + 2
    available[0, :, 2] = 0.0                                   # a padded channel
    batch = dict(available_mask=available, loss_mask=available.clone())
    weights = fs._window_weights(available, batch["loss_mask"], max_start=5, margin=0, horizon=H)
    assert torch.equal(weights[:, :6], _brute_force_weights(batch, 1)) and weights[:, 6:].sum() == 0
    assert weights[0, 0] == H and weights[0, 4] == 2 * H


def test_short_series_reach_their_early_dates():
    assert _training_pad_floor([40, 50], CTX, 0, H) == CTX + H                    # no short series
    assert _training_pad_floor([10, 14], CTX, 0, H) == CTX - H + 14
    # short up to the first length with a window whose targets are all real
    n = CTX + H + H - 1
    assert _training_pad_floor([n - 1], CTX, 0, H) == CTX - H + n - 1
    assert _training_pad_floor([n], CTX, 0, H) == CTX + H
    batch = _collated([6, 12], fcd_samples=1)
    fs = _train_forker(fcd_samples=1)
    live = torch.stack([fs(batch, horizon=H, fcd_samples=1, step=i)["outsample_mask"].sum((1, 2, 3)) for i in range(100)])
    assert (live > 0).all() and (live == H).any(0).all()


@pytest.mark.parametrize("n_reals", [[8, 11], [8, 11, 200]])
def test_block_longer_than_the_series_covers_all_its_dates(n_reals):
    batch = _collated(n_reals, fcd_samples=60)
    fs = _train_forker(fcd_samples=60)
    for step in range(30):
        out = fs(batch, horizon=H, fcd_samples=60, step=step)
        for b in range(2):
            scored = int((out["outsample_mask"][b].sum(dim=(1, 2)) > 0).sum())
            assert scored == n_reals[b] - MIN_NORM_OBS
