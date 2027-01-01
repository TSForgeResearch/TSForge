"""Batch orders of `HorizonBatchSampler` across seeds and epochs."""
from tsforge.dataloaders._samplers import HorizonBatchSampler


def _epochs(seed, n_epochs=20, rank=0, world_size=1):
    sampler = HorizonBatchSampler({8: [range(64)]}, {8: [1.0]}, {8: [0]}, batch_size=4, seed=seed,
                                  rank=rank, world_size=world_size)
    orders = []
    for epoch in range(n_epochs):
        sampler.set_epoch(epoch)
        orders.append(tuple(int(i) for batch in sampler for i in batch))
    return orders


def test_seeds_never_share_an_epoch_order():
    """With `seed + epoch`, epoch 1 of seed 1 was epoch 0 of seed 2."""
    orders = [order for seed in (1, 2, 3) for order in _epochs(seed)]
    assert len(set(orders)) == len(orders)


def test_order_is_repeatable_and_covers_every_item_once():
    assert _epochs(1) == _epochs(1)
    assert all(sorted(order) == list(range(64)) for order in _epochs(1))


def test_ranks_split_each_epoch():
    for a, b in zip(_epochs(1, rank=0, world_size=2), _epochs(1, rank=1, world_size=2)):
        assert sorted(a + b) == list(range(64))
