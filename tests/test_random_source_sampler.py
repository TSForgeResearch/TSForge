"""`batch_mixing_strategy: random_source`: a random source, then a random series of it, for every item."""
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from tsforge.common._base_model import _InfiniteLoader
from tsforge.dataloaders._samplers import RandomSourceBatchSampler, SeededItems
from tsforge.dataloaders.factory import DataLoaderFactory

# (horizon, series): one horizon has a huge source, another only small ones
SOURCES = [(8, 3), (8, 40), (12, 1), (48, 20000), (48, 500), (48, 0)]


class _Rows(Dataset):
    """Returns the index and a random number, like a series and its random crop."""

    def __init__(self, first, n):
        self.first, self.n = first, n

    def __len__(self):
        return self.n

    def __getitem__(self, i):
        return self.first + i, int(torch.randint(0, 10**9, (1,)))


def _parts(one_group):
    datasets, offsets, flat = {}, {}, []
    first = 0
    for horizon, n in SOURCES:
        key = ("override", False) if one_group else (horizon, False)
        datasets.setdefault(key, []).append(_Rows(first, n))
        offsets.setdefault(key, []).append(first)
        flat.append(datasets[key][-1])
        first += n
    return datasets, offsets, flat


def _source_of(index):
    return int(np.searchsorted(np.cumsum([n for _, n in SOURCES]), index, side="right"))


@pytest.mark.parametrize("one_group", [False, True])
def test_every_source_has_the_same_share_with_or_without_horizon_groups(one_group):
    datasets, offsets, _ = _parts(one_group)
    sampler = RandomSourceBatchSampler(datasets, offsets, batch_size=16, seed=1)
    share, series = Counter(), Counter()
    for step in range(6000):
        sources = [_source_of(i) for i, _ in sampler.batch(step)]
        if not one_group:
            assert len({SOURCES[s][0] for s in sources}) == 1          # one horizon per batch
        share.update(sources)
        series.update(i for i, _ in sampler.batch(step) if _source_of(i) == 0)
    total = sum(share.values())
    assert set(share) == {0, 1, 2, 3, 4}                               # the empty source is skipped
    assert all(abs(n / total - 0.2) < 0.02 for n in share.values())
    assert all(abs(n / share[0] - 1 / 3) < 0.03 for n in series.values()) and len(series) == 3


@pytest.mark.parametrize("one_group", [False, True])
def test_shares_follow_the_weights(one_group):
    datasets, offsets, _ = _parts(one_group)
    by_source = [1.0, 3.0, 0.0, 2.0, 2.0, 5.0]                          # the last source is empty
    weights = {key: [by_source[_source_of(ds.first)] if ds.n else 5.0 for ds in group]
               for key, group in datasets.items()}
    sampler = RandomSourceBatchSampler(datasets, offsets, batch_size=16, group_weights=weights, seed=1)
    share = Counter(_source_of(i) for step in range(6000) for i, _ in sampler.batch(step))
    total = sum(share.values())
    assert set(share) == {0, 1, 3, 4}
    assert all(abs(share[s] / total - by_source[s] / 8) < 0.02 for s in share)


def _loader(seed=1, workers=0):
    datasets, offsets, flat = _parts(one_group=False)
    sampler = RandomSourceBatchSampler(datasets, offsets, batch_size=4, seed=seed)
    return DataLoader(SeededItems(ConcatDataset(flat)), batch_sampler=sampler, num_workers=workers,
                      persistent_workers=workers > 0)


def _draw(loader, n):
    it = _InfiniteLoader(loader)
    return [[part.tolist() for part in next(it)] for _ in range(n)]


@pytest.mark.parametrize("workers", [0, 3])
def test_series_and_crops_depend_only_on_seed_and_step(workers):
    order = _draw(_loader(), 30)
    torch.manual_seed(123)                                             # whatever else drew numbers
    assert _draw(_loader(workers=workers), 30) == order
    assert _draw(_loader(seed=2), 30) != order


def test_loading_leaves_the_global_generator_alone():
    torch.manual_seed(5)
    expected = torch.rand(3)
    torch.manual_seed(5)
    SeededItems(_Rows(0, 10))[(2, 77)]
    assert torch.equal(torch.rand(3), expected)


@pytest.mark.parametrize("weighted", [False, True])
@pytest.mark.parametrize("horizon_override", [None, 6])
def test_factory_uses_it(tmp_path, horizon_override, weighted):
    import pandas as pd
    entries = []
    for name, horizon, n in (("a", 2, 2), ("b", 3, 9)):
        path = tmp_path / f"{name}.csv"
        pd.concat([pd.DataFrame({"unique_id": f"{name}{i}", "ds": pd.date_range("2020-01-01", periods=60),
                                 "y": np.arange(60.0)}) for i in range(n)]).to_csv(path, index=False)
        entries.append(dict(path=str(path), name=name, horizon=horizon, context_len=8, val_size=3, test_size=5,
                            weight=3.0 if name == "a" else 1.0, hist_exog_cols=[], futr_exog_cols=[], stat_exog_cols=[], multivariate=False))
    mcfg = SimpleNamespace(
        context_len=8, context_len_override=8, batch_size=4, valid_batch_size=4, seed=0, num_workers=0,
        batch_mixing_strategy="random_source", drop_last=False, weighted_batches=weighted, fcd_samples=1, patch_len=2,
        stride=1, horizon_override=horizon_override, lazy_loading=False, max_cached_datasets=2,
        output_patch_len=2, val_strategy="exhaustive")
    loader = iter(DataLoaderFactory(mcfg, OmegaConf.create(dict(train=entries, validation=[], test=[]))).train_dataloader())
    names = Counter()
    for _ in range(200):
        batch = next(loader)
        names.update(batch["dataset_name"])
        assert len(batch["dataset_name"]) == 4
        if horizon_override is None:
            assert len(set(batch["horizon"].tolist())) == 1
    assert abs(names["a"] / 800 - (0.75 if weighted else 0.5)) < 0.1
