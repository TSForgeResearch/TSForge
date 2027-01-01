import itertools

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from ..common._utils import mix_seed


class HorizonBatchSampler(Sampler):
    """
    Samples batches grouped by (horizon, is_multivariate) with weighted dataset mixing.
    Batches never mix univariate and multivariate datasets.

    Distributed behaviour
    ─────────────────────
    When world_size > 1 each rank receives a non-overlapping CONTIGUOUS slice
    of every group's pool. Contiguous (not strided) slices are used for better
    cache locality.

    Padding ensures all ranks see the same number of batches — required by
    DDP's barrier synchronisation (unequal batch counts cause deadlock).
    Padding draws from the front of the pool so no rank sees another's data.
    """

    def __init__(
        self,
        group_datasets,
        group_weights,
        global_offsets,
        batch_size,
        batch_mixing_strategy="concat",
        shuffle=True,
        drop_last=False,
        seed=0,
        rank=0,
        world_size=1,
        weighted_batches=True,
    ):
        self.group_datasets  = group_datasets
        self.group_weights   = group_weights
        self.global_offsets  = global_offsets
        self.batch_size      = batch_size
        self.batch_mixing_strategy = batch_mixing_strategy
        self.shuffle         = shuffle
        self.drop_last       = drop_last
        self.weighted_batches = weighted_batches
        self.seed            = seed
        self.rank            = rank
        self.world_size      = world_size
        self._epoch          = 0
        self.groups          = sorted(group_datasets.keys())

    def set_epoch(self, epoch: int):
        self._epoch = epoch

    def _group_batches(self, group_key, rng):
        datasets = self.group_datasets[group_key]
        weights  = self.group_weights[group_key]
        offsets  = self.global_offsets[group_key]

        per_ds = []
        for ds, offset in zip(datasets, offsets):
            idxs = np.arange(len(ds)) + offset
            if self.shuffle:
                rng.shuffle(idxs)
            per_ds.append(idxs)

        if not self.shuffle and len(set(weights)) == 1:
            pool    = [idx for idxs in per_ds for idx in idxs.tolist()]
            bs      = self.batch_size
            batches = [pool[i : i + bs] for i in range(0, len(pool) - bs + 1, bs)]
            if not self.drop_last and len(pool) % bs:
                batches.append(pool[-(len(pool) % bs):])
            return batches

        total     = sum(len(a) for a in per_ds)
        # weighted_batches=False ignores the per-dataset weights when building
        # batches, so batch composition is identical no matter what a given
        # condition does with `weight` — which is what lets a loss-weighting
        # run be compared against a sampling-weighting one. The weights stay
        # readable in the config for loss-side use.
        #
        # Note "uniform" here means equal slots per dataset, not slots
        # proportional to dataset size. With every source at weight 1.0 this
        # reproduces exactly the batches the weighted path already produced.
        w_arr     = (np.ones(len(per_ds), dtype=np.float64)
                     if not self.weighted_batches
                     else np.array(weights, dtype=np.float64))
        w_arr     = w_arr / w_arr.sum()
        slots_per = (w_arr * total).round().astype(int)
        slots_per[np.argmax(slots_per)] += total - slots_per.sum()

        pool     = []
        ds_iters = [itertools.cycle(a.tolist()) for a in per_ds]
        for slots, it in zip(slots_per, ds_iters):
            pool.extend(itertools.islice(it, int(slots)))
        if self.shuffle:
            rng.shuffle(pool)

        if self.world_size > 1:
            total_slots = self.batch_size * self.world_size
            pad  = (-len(pool)) % total_slots
            pool = pool + pool[:pad]
            rank_size = len(pool) // self.world_size
            pool = pool[self.rank * rank_size : (self.rank + 1) * rank_size]

        if self.drop_last:
            pool = pool[: (len(pool) // self.batch_size) * self.batch_size]

        bs      = self.batch_size
        batches = [pool[i : i + bs] for i in range(0, len(pool) - bs + 1, bs)]
        if not self.drop_last and len(pool) % bs:
            batches.append(pool[-(len(pool) % bs):])
        return batches

    def __iter__(self):
        rng               = np.random.default_rng(mix_seed(self.seed, self._epoch))
        group_batch_lists = {g: self._group_batches(g, rng) for g in self.groups}

        if self.batch_mixing_strategy == "round_robin":
            iters  = {g: iter(b) for g, b in group_batch_lists.items()}
            active = list(self.groups)
            while active:
                exhausted = []
                for g in active:
                    b = next(iters[g], None)
                    if b is None:
                        exhausted.append(g)
                    else:
                        yield b
                for g in exhausted:
                    active.remove(g)
        else:
            all_batches = [b for bl in group_batch_lists.values() for b in bl]
            if self.shuffle:
                order       = rng.permutation(len(all_batches)).tolist()
                all_batches = [all_batches[i] for i in order]
            yield from all_batches

    def __len__(self):
        total = 0
        for g, datasets in self.group_datasets.items():
            n = sum(len(ds) for ds in datasets)
            if self.drop_last:
                n = (n // self.batch_size) * self.batch_size
            total += max(1, n // self.batch_size // max(1, self.world_size))
        return total


class RandomSourceBatchSampler(Sampler):
    """
    Endless IID batches: every item is a random source, then a uniformly random series of it,
    with replacement.

    Items of one batch must share a horizon, so each batch first draws its (horizon,
    is_multivariate) group with probability proportional to the group's total source weight.
    Every source then has a chance proportional to its weight whatever the grouping, so models
    trained with and without `horizon_override` see the same data mix.

    Batch number `step` is a function of (seed, rank, step) only. Yields (index, item seed)
    pairs for `SeededItems`.

    Parameters
    ----------
    group_datasets, global_offsets : dict
        Datasets of each group and their offsets in the concatenated dataset.
    batch_size : int
        Items per batch.
    group_weights : dict, optional
        Source weights of each group. None gives every source the same chance.
    seed, rank : int
        Random seed and process index.
    """

    def __init__(self, group_datasets, global_offsets, batch_size, group_weights=None, seed=0, rank=0):
        self.batch_size = int(batch_size)
        self.seed = int(seed)
        self.rank = int(rank)
        self.groups = []                       # (offset and n_series of each source, source probabilities)
        totals = []
        for key in sorted(group_datasets.keys()):
            weights = [1.0] * len(group_datasets[key]) if group_weights is None else group_weights[key]
            kept = [(offset, len(ds), float(w))
                    for ds, offset, w in zip(group_datasets[key], global_offsets[key], weights)
                    if len(ds) > 0 and w > 0]
            if kept:
                w = np.array([k[2] for k in kept])
                self.groups.append((np.array([k[:2] for k in kept], dtype=np.int64), w / w.sum()))
                totals.append(w.sum())
        if not self.groups:
            raise RuntimeError("no training source has a series and a positive weight")
        self.group_probs = np.array(totals) / np.sum(totals)

    def batch(self, step: int) -> list:
        rng = np.random.default_rng(mix_seed(self.seed, self.rank, step))
        sources, probs = self.groups[rng.choice(len(self.groups), p=self.group_probs)]
        drawn = sources[rng.choice(len(sources), size=self.batch_size, p=probs)]
        indices = drawn[:, 0] + rng.integers(drawn[:, 1])
        item_seeds = rng.integers(2**63 - 1, size=self.batch_size)
        return list(zip(indices.tolist(), item_seeds.tolist()))

    def __iter__(self):
        for step in itertools.count():
            yield self.batch(step)


class SeededItems(Dataset):
    """Reads item (index, seed) with torch's generator set to `seed`, so any random choice made
    while loading it does not depend on the worker or on what was loaded before."""

    def __init__(self, dataset):
        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, item):
        index, seed = item
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            return self.dataset[index]
